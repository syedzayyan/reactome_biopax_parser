"""
GNN DQN on a CascadeEnv (goal mode): double DQN, n-step returns, target
network, hindsight relabelling (HER: ``her_k`` reactions an episode fired
are replayed as if each were the target, so the +100 is seen at every
depth long before the real 36-fire target is reached by exploration), a
Monte Carlo lower bound on the target (``mc_bound``: the env is
deterministic, so a return an episode achieved from (s, a) is <= Q*(s, a);
y = max(bootstrap, achieved) lifts a whole successful trajectory at once
instead of one bootstrap round per target-network sync), optional
start-state curriculum (``prefix``), and affordance-guided exploration
(``afford_explore``: an auxiliary head learns from the agent's own outcomes
whether a reaction would fire; epsilon actions and ``explore_episodes`` of
whole-episode walks pick among predicted-valid reactions. It only steers
exploration: the greedy policy is never masked and invalid choices are
still penalised), epsilon-greedy over ``n_envs`` copies of the env stepped together.
Invalid actions are penalised, not masked (as in the tabular run).

    PYTHONPATH=. .venv/bin/python -m rl.dqn --task fixed   --arch towers --align 0.1
    PYTHONPATH=. .venv/bin/python -m rl.dqn --task heldout --arch flat

Writes a JSON summary (config, learning curve, train / test evaluation)
to --out.
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .gnn import GraphHeads
from .graph_obs import GraphObs
from .tasks import alignment_accuracy, as_pairs, reset_with_prefix, evaluate, load_cascade, make_task, optimum


class Replay:
    def __init__(self, cap: int, n: int):
        self.cap, self.i, self.size = cap, 0, 0
        self.si = np.zeros(cap, np.int64)
        self.ti = np.zeros(cap, np.int64)
        self.f = np.zeros((cap, n), np.bool_)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.f2 = np.zeros((cap, n), np.bool_)
        self.disc = np.zeros(cap, np.float32)          # gamma^k, 0 if terminal
        self.mc = np.full(cap, -np.inf, np.float32)    # achieved discounted return (lower bound on Q*)
        self.ok = np.zeros(cap, np.float32)            # the action fired (affordance label)

    def add(self, si, ti, f, a, r, f2, disc, mc=-np.inf, ok=0.0):
        j = self.i
        self.ok[j] = ok
        self.si[j], self.ti[j], self.f[j], self.a[j], self.r[j], self.f2[j], self.disc[j] = si, ti, f, a, r, f2, disc
        self.mc[j] = mc
        self.i = (j + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, B: int, rng: np.random.Generator):
        k = rng.integers(0, self.size, B)
        t = lambda x, dt=torch.float32: torch.as_tensor(x[k], dtype=dt)
        return (t(self.si, torch.long), t(self.ti, torch.long), t(self.f), t(self.a, torch.long), t(self.r),
                t(self.f2), t(self.disc), t(self.mc), t(self.ok))


def _fired(env) -> np.ndarray:
    v = np.zeros(env.n, np.bool_)
    v[list(env.fired)] = True
    return v


def train(env, train_pairs, steps: int = 60000, n_envs: int = 16, arch: str = "towers", align: float = 0.0,
          d: int = 32, lr: float = 5e-4, gamma: float = 0.99, n_step: int = 10, batch: int = 64,
          eps_start: float = 1.0, eps_end: float = 0.05, eps_frac: float = 0.5, target_every: int = 500,
          updates_per_step: int = 1, her_k: int = 4, mc_bound: bool = True, afford_explore: bool = True,
          explore_episodes: float = 0.3, reward_scale: float = 0.1, buffer: int = 100000, seed: int = 0, prefix: float = 0.0,
          eval_every: int = 0, eval_fn=None, log=print, protein_features=None, drug_features=None, soft: bool = False,
          link: float = 0.0, link_prior=None, prior_mode: str = "learned"):
    torch.manual_seed(seed)
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    go = GraphObs(env, protein_features=protein_features, drug_features=drug_features)
    if link_prior is not None:
        go.link_prior = link_prior(go)
    q = GraphHeads(go, d=d, arch=arch, soft=soft, prior_mode=prior_mode)
    qt = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    R = Replay(buffer, env.n)
    envs = []
    for k in range(n_envs):
        e = copy.copy(env)
        e.rng = random.Random(seed * 1000 + k)
        envs.append(e)
    explore_ep = [False] * n_envs                              # whole-episode affordance walks
    episodes = [[] for _ in envs]                              # per env: (si, f, a, outcome, f2)
    rets = [0.0] * n_envs
    train_pairs = as_pairs(train_pairs)
    for e in envs:
        reset_with_prefix(e, rng, *rng.choice(train_pairs), prefix)
    curve, ep_returns, t0, n_upd = [], collections.deque(maxlen=200), time.time(), 0
    align_hist = collections.deque(maxlen=200)
    link_hist = collections.deque(maxlen=200)
    RW = env.rewards

    def push(seq, goal, terminal):
        """n-step transitions of ``seq`` towards ``goal``; ``seq`` ends at
        the goal (or wherever the episode ended)."""
        rs = []
        for t, (_, _, a, o, _) in enumerate(seq):
            if o == "goal" or (a == goal and o == "fire"):
                rs.append(RW["fire"] + RW["goal"])
            else:
                rs.append(RW["fire" if o == "goal" else o])
        rs = [r * reward_scale for r in rs]
        T = len(seq)
        mc = [-np.inf] * T                             # only for episodes that really ended
        if terminal:
            acc = 0.0
            for t in reversed(range(T)):
                acc = rs[t] + gamma * acc
                mc[t] = acc
        for t in range(T):
            k = min(n_step, T - t)
            G = sum(gamma ** j * rs[t + j] for j in range(k))
            end_ = t + k == T
            disc = 0.0 if (end_ and terminal) else gamma ** k
            si, f, a, o, _ = seq[t]
            R.add(si, goal, f, a, G, seq[t + k - 1][4], disc, mc[t] if mc_bound else -np.inf,
                  float(o in ("fire", "goal")))

    def finish(k, e, terminal):
        seq = episodes[k]
        push(seq, e.target, terminal)
        # hindsight: reactions fired on the way, as if each had been the goal
        fired_at = [t for t, (_, _, a, o, _) in enumerate(seq) if o == "fire"]
        for t in rng.sample(fired_at, min(her_k, len(fired_at))):
            push(seq[:t + 1], seq[t][2], True)
        episodes[k] = []

    for step in range(steps):
        eps = eps_start + (eps_end - eps_start) * min(1.0, step / (eps_frac * steps))
        si = torch.tensor([e.si for e in envs])
        ti = torch.tensor([e.target for e in envs])
        F0 = np.stack([_fired(e) for e in envs])
        with torch.no_grad():
            o = q(si, ti, torch.as_tensor(F0, dtype=torch.float32), return_all=True)
        greedy = o["out"].argmax(-1).tolist()
        can = (o["afford"] > 0).numpy() & ~F0                    # predicted to fire, not yet fired
        for k, e in enumerate(envs):
            if explore_ep[k] or rng.random() < eps:
                opts = np.flatnonzero(can[k]).tolist()
                if not opts or not afford_explore:
                    a = rng.randrange(e.n_actions)
                elif explore_ep[k]:
                    a = rng.choice(opts)                             # walk: no STOP
                else:
                    a = rng.choice(opts + [e.STOP])
            else:
                a = greedy[k]
            _, r, term, trunc, info = e.step(a)
            rets[k] += r
            episodes[k].append((e.si, F0[k], a, info["outcome"], _fired(e)))
            if term or trunc:
                finish(k, e, term)
                ep_returns.append(rets[k])
                rets[k] = 0.0
                reset_with_prefix(e, rng, *rng.choice(train_pairs), prefix)
                explore_ep[k] = afford_explore and rng.random() < explore_episodes
        if R.size >= 2000:
            for _ in range(updates_per_step):
                s, t_, f, a, r, f2, disc, mc, ok = R.sample(batch, nrng)
                o = q(s, t_, f, return_all=True)
                Qs, T = o["out"], o["towers"]
                qa = Qs.gather(1, a[:, None]).squeeze(1)
                with torch.no_grad():
                    a2 = q(s, t_, f2)[0].argmax(-1, keepdim=True)
                    y = r + disc * qt(s, t_, f2)[0].gather(1, a2).squeeze(1)
                    y = torch.maximum(y, mc)                 # deterministic env: achieved return <= Q*
                loss = F.smooth_l1_loss(qa, y)
                if afford_explore:
                    isr = a < env.n
                    if isr.any():
                        la_ = o["afford"][isr].gather(1, a[isr, None]).squeeze(1)
                        loss = loss + F.binary_cross_entropy_with_logits(la_, ok[isr])
                if link > 0:
                    ll = q.link_loss(o)
                    if ll is not None:
                        loss = loss + link * ll
                        link_hist.append(ll.item())
                if align > 0:
                    la = q.alignment_loss(T[:16])
                    loss = loss + align * la
                    align_hist.append(la.item())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                opt.step()
                n_upd += 1
                if n_upd % target_every == 0:
                    qt.load_state_dict(q.state_dict())
        if eval_every and (step + 1) % eval_every == 0:
            row = {"step": step + 1, "transitions": (step + 1) * n_envs, "eps": round(eps, 3),
                   "train_return": float(np.mean(ep_returns)) if ep_returns else None,
                   "time": round(time.time() - t0, 1)}
            if align_hist:
                row["align_loss"] = float(np.mean(align_hist))
            if link_hist:
                row["link_loss"] = float(np.mean(link_hist))
            if eval_fn:
                row.update(eval_fn(q))
            curve.append(row)
            log("  " + "  ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    return q, curve


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--cascade", default="R-HSA-202403")
    ap.add_argument("--target", default="Released NF-kB complex")
    ap.add_argument("--repeat-penalty", type=float, default=None,
                    help="override REWARDS[goal]['repeat'] (default -10; see rl/env.py)")
    ap.add_argument("--task", default="fixed", choices=["fixed", "heldout", "mutation", "cellline", "newgene", "drug", "agonist", "reroute"])
    ap.add_argument("--no-fp", action="store_true", help="drug task: no fingerprint features (ablation)")
    ap.add_argument("--esm", default=None, help="protein features {accession: vector} (.pt), e.g. data/uniprot/esm2_35m.pt")
    ap.add_argument("--soft", action="store_true", help="soft links for detached (new) genes")
    ap.add_argument("--link", type=float, default=0.0, help="link-prediction loss weight (with --soft)")
    ap.add_argument("--chembl", default=None,
                    help="drug prior: also use these ChEMBL activities (reactome_graphs/chembl.py), e.g. data/chembl/activities.csv")
    ap.add_argument("--prior-mode", default="learned", choices=["learned", "prior", "both"],
                    help="soft-link scores: learned q/k, frozen pretrained prior (rl/link_prior.py), or their sum")
    ap.add_argument("--hpa", default="data/hpa/rna_celline_cascade_genes.tsv", help="cellline task: HPA table")
    ap.add_argument("--mhc-partner", action="store_true", help="cellline task: MHC comes from a partner cell (TCR)")
    ap.add_argument("--n-synth", type=int, default=120, help="mutation task: synthetic mutation scenarios")
    ap.add_argument("--all-sinks", action="store_true",
                    help="every wild-type-reachable terminal reaction is a goal (see tasks.make_task); "
                         "needed for perturbations off the single target's ancestry to be learnable")
    ap.add_argument("--n-goals", type=int, default=0,
                    help="evaluate on this many extra goals besides --target, spread over the depth tiers")
    ap.add_argument("--goals-per-scenario", type=int, default=None,
                    help="sample this many goals per scenario instead of pairing every scenario with every goal")
    ap.add_argument("--arch", default="towers", choices=["towers", "flat"])
    ap.add_argument("--align", type=float, default=0.0, help="alignment loss weight (towers only)")
    ap.add_argument("--steps", type=int, default=6000, help="vector steps (x n-envs transitions)")
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--n-step", type=int, default=10)
    ap.add_argument("--her", type=int, default=4, help="hindsight goals per episode")
    ap.add_argument("--no-mc-bound", action="store_true")
    ap.add_argument("--no-afford", action="store_true")
    ap.add_argument("--explore-episodes", type=float, default=0.3)
    ap.add_argument("--eps-frac", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--prefix", type=float, default=0.5,
                    help="share of training episodes that start from a random valid partial cascade")
    ap.add_argument("--goals", action="store_true",
                    help="goal curriculum: train on targets drawn from every reaction upstream of --target")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save", default=None, help="model state_dict path")
    args = ap.parse_args(argv)

    C = load_cascade(args.cascades, args.cascade)
    expr = None
    if args.task == "cellline":
        from reactome_graphs.context import MHC_PARTNER, hpa_table
        expr = hpa_table(args.hpa)
    mode = "goal"
    if args.repeat_penalty is not None:
        from .env import REWARDS
        mode = dict(REWARDS["goal"], repeat=args.repeat_penalty)
    task = make_task(C, args.target, args.task, mode=mode, seed=args.seed, goals=args.goals, n_synth=args.n_synth,
                     expression=expr, supplied=MHC_PARTNER if args.mhc_partner else (),
                     n_goals=args.n_goals, goals_per_scenario=args.goals_per_scenario,
                     all_sinks=args.all_sinks)
    env, names, tr, te = task.env, task.names, task.train, task.test
    df = None
    if args.task in ("drug", "agonist") and not args.no_fp:
        from reactome_graphs.drugs import fingerprints
        df = fingerprints(list(env.drugs.values()))
    optima = {p: optimum(env, *p) for p in set(tr) | set(te)}
    print(f"{C.graph['name']}: {env.n} reactions, target '{env.name(env.targets[0])}', task {args.task}: "
          f"{len(tr)} train / {len(te)} test pairs over {len(task.scenarios())} scenarios x "
          f"{len(task.eval_goals)} goals, arch {args.arch}, align {args.align}")

    def eval_fn(q):
        a = evaluate(env, q, tr, names, optima, task)
        out = {"train_optimal": a["optimal_rate"], "train_correct": a["correct_rate"], "train_regret": a["mean_regret"]}
        out["align_acc"] = alignment_accuracy(env, q)
        if args.task in ("newgene", "drug", "agonist") and args.soft:
            go = q.go
            with torch.no_grad():
                o = q(torch.tensor([0]), torch.tensor([env.targets[0]]), torch.zeros(1, env.n), return_all=True)
            for g, ids in env.unwired_groups.items():
                if ids:
                    out[f"link_acc_{g}"] = q.link_accuracy(o, [go.idx[x] for x in ids if x in go.idx])
        if args.task != "fixed":
            b = evaluate(env, q, te, names, optima, task)
            out.update(test_optimal=b["optimal_rate"], test_correct=b["correct_rate"], test_regret=b["mean_regret"])
            by = {(r["scenario"], r["goal_index"]): r for r in b["rows"]}
            for g, ps in task.groups.items():
                if not g.endswith("train") and len(task.groups) > 1:
                    hit = [by[(names[s], t)]["correct"] for s, t in ps if (names[s], t) in by]
                    if hit:
                        out[f"{g}_correct"] = float(np.mean(hit))
        return out

    pf = torch.load(args.esm) if args.esm else None
    link_prior = None
    if args.prior_mode != "learned":
        from . import link_prior as lp
        esm = pf if pf is not None else torch.load("data/uniprot/esm2_35m.pt")
        ug = env.unwired_groups
        if args.task == "newgene":
            ex = {lp._acc(env.C.nodes[x]) for x in ug["test"]} - {""}
            model = lp.train_gene_linker("data/cascades/cascades.pkl", esm, ex, epochs=16, seed=args.seed)
            link_prior = lambda go: lp.prior_matrix(go, esm, gene=model)
        elif args.task == "drug":
            from reactome_graphs.drugs import fingerprints
            ex = set(ug["test_new"]) | set(ug["test_new_seen"])
            model = lp.DrugKNN(ex, chembl=args.chembl, log=print,
                               exclude_smiles=[env.drugs[x]["smiles"] for x in ex if x in env.drugs])
            fp = fingerprints(list(env.drugs.values()))
            link_prior = lambda go: lp.prior_matrix(go, esm, drug=model, drug_fp=fp)
        else:
            raise SystemExit("--prior-mode needs --task newgene or drug")
    q, curve = train(env, tr, protein_features=pf, drug_features=df, soft=args.soft, link=args.link,
                     link_prior=link_prior, prior_mode=args.prior_mode, steps=args.steps, n_envs=args.n_envs, arch=args.arch, align=args.align, d=args.d,
                     lr=args.lr, n_step=args.n_step, her_k=args.her, mc_bound=not args.no_mc_bound, afford_explore=not args.no_afford, explore_episodes=args.explore_episodes, eps_frac=args.eps_frac, seed=args.seed, eval_every=args.eval_every, eval_fn=eval_fn)
    final = {"train": evaluate(env, q, tr, names, optima, task)}
    if args.task != "fixed":
        final["test"] = evaluate(env, q, te, names, optima, task)
        for g, ix in task.groups.items():
            if not g.endswith("train") and (g != "ko_test" or args.task == "mutation"):
                final[g] = evaluate(env, q, ix, names, optima, task)
    for split, ev in final.items():
        print(f"{split}: optimal {ev['optimal_rate']:.2f}, correct {ev['correct_rate']:.2f}, regret {ev['mean_regret']:.1f}")
        if args.task == "fixed" or split in ("variant", "ko+variant"):
            for r in ev["rows"]:
                print(f"  {r['scenario']:14s} return {r['return']:6.0f} / {r['optimum']:6.0f}  steps {r['steps']:3d}"
                      f"  mistakes {r['mistakes']}  ends {r['end']}")
    final["align_acc"] = alignment_accuracy(env, q)
    if args.save:
        torch.save(q.state_dict(), args.save)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"config": vars(args), "curve": curve, "final": final}, f, indent=1)


if __name__ == "__main__":
    _main()
