"""
PPO on a CascadeEnv with the same GNN encoder and heads as dqn.py (the
per-reaction + STOP outputs are policy logits; the value head is the
critic). On-policy, so no hindsight relabelling and no off-policy exploration
actions (they would break the PPO ratio). Instead, with ``afford_beta`` > 0,
the learnt affordance (auxiliary head, BCE on the agent's own outcomes)
enters the policy as a detached soft prior: pi(a) ~ exp(logit_a) *
p_fire(a)^beta. Invalid actions keep non-zero probability and are still
penalised, not masked. Evaluation reports the policy with and without the
prior.

    PYTHONPATH=. .venv/bin/python -m rl.ppo --task fixed --afford 1 --prefix 0.5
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


class AffordPolicy(torch.nn.Module):
    """The policy PPO actually runs: the net's logits plus a detached
    affordance prior, beta * log p(reaction would fire), on reactions only
    (STOP gets none). Soft: an invalid action keeps non-zero probability
    and is still penalised. ``forward`` matches GraphHeads (out, value)."""

    def __init__(self, net, beta: float = 1.0):
        super().__init__()
        self.net, self.beta, self.enc = net, beta, net.enc

    def forward(self, si, ti, fired, return_all: bool = False):
        o = self.net(si, ti, fired, return_all=True)
        prior = torch.zeros_like(o["out"])
        if self.beta:
            prior[:, :-1] = self.beta * F.logsigmoid(o["afford"].detach())
        o["logits"] = o["out"] + prior
        return o if return_all else (o["logits"], o["value"])


def train(env, train_pairs, iters: int = 300, n_envs: int = 16, horizon: int = 64, arch: str = "towers",
          align: float = 0.0, d: int = 32, lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95,
          clip: float = 0.2, epochs: int = 4, minibatch: int = 256, ent_coef: float = 0.01, vf_coef: float = 0.5,
          reward_scale: float = 0.1, seed: int = 0, prefix: float = 0.0, afford_beta: float = 0.0,
          walk_frac: float = 0.0, sil: float = 0.0, sil_updates: int = 4, sil_buffer: int = 50000, eval_every: int = 0, eval_fn=None, log=print):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    go = GraphObs(env)
    net = GraphHeads(go, d=d, arch=arch)
    pol = AffordPolicy(net, afford_beta)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    train_pairs = as_pairs(train_pairs)
    envs = []
    for k in range(n_envs):
        e = copy.copy(env)
        e.rng = random.Random(seed * 1000 + k)
        reset_with_prefix(e, rng, *rng.choice(train_pairs), prefix)
        envs.append(e)
    n_walk = round(walk_frac * n_envs)                 # envs 0..n_walk-1 run affordance walks (off-policy)
    is_ppo = torch.tensor([k >= n_walk for k in range(n_envs)], dtype=torch.float32)
    episode = [[] for _ in envs]                       # (si, ti, f, a, scaled r) for SIL
    sil_buf = collections.deque(maxlen=sil_buffer)     # (si, ti, f, a, discounted achieved return)
    rets, ep_returns = [0.0] * n_envs, collections.deque(maxlen=200)
    curve, t0 = [], time.time()
    align_hist = collections.deque(maxlen=50)

    def obs():
        f = torch.zeros(n_envs, env.n)
        for k, e in enumerate(envs):
            f[k, list(e.fired)] = 1.0
        return torch.tensor([e.si for e in envs]), torch.tensor([e.target for e in envs]), f

    for it in range(iters):
        S, T, Fd, A, LP, V, Rw, D, OK = [], [], [], [], [], [], [], [], []
        for _ in range(horizon):
            si, ti, f = obs()
            with torch.no_grad():
                o_ = pol(si, ti, f, return_all=True)
                logits, v = o_["logits"], o_["value"]
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            if n_walk:
                can = (o_["afford"][:n_walk] > 0) & (f[:n_walk] == 0)
                for k in range(n_walk):                 # walk: a predicted-valid reaction, never STOP
                    opts = torch.nonzero(can[k]).flatten().tolist()
                    a[k] = rng.choice(opts) if opts else env.STOP
            r, done, ok = torch.zeros(n_envs), torch.zeros(n_envs), torch.zeros(n_envs)
            for k, e in enumerate(envs):
                _, rk, term, trunc, info = e.step(int(a[k]))
                ok[k] = float(info["outcome"] in ("fire", "goal"))
                rets[k] += rk
                r[k] = rk * reward_scale
                if sil:
                    episode[k].append((int(si[k]), int(ti[k]), f[k], int(a[k]), rk * reward_scale))
                if term or trunc:
                    if sil and term:
                        G = 0.0
                        for (s_, t_, f_, a_, r_) in reversed(episode[k]):
                            G = r_ + gamma * G
                            sil_buf.append((s_, t_, f_, a_, G))
                    episode[k] = []
                    # truncation is rare (3 x reactions); treat as terminal
                    done[k] = 1.0
                    if k >= n_walk:
                        ep_returns.append(rets[k])
                    rets[k] = 0.0
                    reset_with_prefix(e, rng, *rng.choice(train_pairs), prefix)
            S.append(si); T.append(ti); Fd.append(f); A.append(a); LP.append(dist.log_prob(a)); V.append(v)
            Rw.append(r); D.append(done); OK.append(ok)
        with torch.no_grad():
            _, v_last = pol(*obs())
        # GAE
        adv = torch.zeros(horizon, n_envs)
        last = torch.zeros(n_envs)
        for t in reversed(range(horizon)):
            nv = v_last if t == horizon - 1 else V[t + 1]
            delta = Rw[t] + gamma * nv * (1 - D[t]) - V[t]
            last = delta + gamma * lam * (1 - D[t]) * last
            adv[t] = last
        ret = adv + torch.stack(V)
        S, T, Fd, A, LP, OK = (torch.cat(x) for x in (S, T, Fd, A, LP, OK))
        adv, ret = adv.reshape(-1), ret.reshape(-1)
        M = is_ppo.repeat(horizon)                     # 1 = on-policy (PPO) sample, 0 = walk
        mu = adv[M > 0].mean()
        sd = adv[M > 0].std() + 1e-8
        adv = (adv - mu) / sd
        N = len(A)
        for _ in range(epochs):
            perm = torch.randperm(N)
            for i in range(0, N, minibatch):
                j = perm[i:i + minibatch]
                o = pol(S[j], T[j], Fd[j], return_all=True)
                logits, v, Tw = o["logits"], o["value"], o["towers"]
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(A[j]) - LP[j]).exp()
                m = M[j]
                nm = m.sum().clamp(min=1)
                pg = -(torch.min(ratio * adv[j], ratio.clamp(1 - clip, 1 + clip) * adv[j]) * m).sum() / nm
                vl = (((v - ret[j]) ** 2) * m).sum() / nm
                loss = pg + vf_coef * vl - ent_coef * (dist.entropy() * m).sum() / nm
                if afford_beta:
                    # affordance: did the chosen reaction fire? (all samples, walks included)
                    isr = A[j] < env.n
                    if isr.any():
                        la_ = o["afford"][isr].gather(1, A[j][isr, None]).squeeze(1)
                        loss = loss + F.binary_cross_entropy_with_logits(la_, OK[j][isr])
                if align > 0:
                    la = net.alignment_loss(Tw[:16])
                    loss = loss + align * la
                    align_hist.append(la.item())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        # self-imitation (Oh et al. 2018): imitate actions whose achieved
        # return beat the value estimate; off-policy safe, so walk episodes count
        sil_hist = []
        if sil and len(sil_buf) >= minibatch:
            for _ in range(sil_updates):
                bt = rng.sample(range(len(sil_buf)), minibatch)
                s_, t_, f_, a_, G_ = zip(*(sil_buf[b] for b in bt))
                s_, t_, a_ = torch.tensor(s_), torch.tensor(t_), torch.tensor(a_)
                f_, G_ = torch.stack(f_), torch.tensor(G_, dtype=torch.float32)
                o = pol(s_, t_, f_, return_all=True)
                lp = torch.distributions.Categorical(logits=o["logits"]).log_prob(a_)
                gap = (G_ - o["value"]).clamp(min=0)
                loss = sil * (-(lp * gap.detach()).mean() + 0.5 * vf_coef * (gap ** 2).mean())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                sil_hist.append(float((gap > 0).float().mean()))
        if eval_every and (it + 1) % eval_every == 0:
            row = {"iter": it + 1, "transitions": (it + 1) * horizon * n_envs,
                   "train_return": float(np.mean(ep_returns)) if ep_returns else None,
                   "time": round(time.time() - t0, 1)}
            if align_hist:
                row["align_loss"] = float(np.mean(align_hist))
            if sil_hist:
                row["sil_pos"] = float(np.mean(sil_hist))
            if eval_fn:
                row.update(eval_fn(pol))
            curve.append(row)
            log("  " + "  ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    return pol, curve


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--cascade", default="R-HSA-202403")
    ap.add_argument("--target", default="Released NF-kB complex")
    ap.add_argument("--task", default="fixed", choices=["fixed", "heldout"])
    ap.add_argument("--arch", default="towers", choices=["towers", "flat"])
    ap.add_argument("--align", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--afford", type=float, default=0.0,
                    help="beta of the learnt affordance prior on the policy (0 = off)")
    ap.add_argument("--walk", type=float, default=0.0, help="share of envs running affordance walks (SIL data only)")
    ap.add_argument("--sil", type=float, default=0.0, help="self-imitation loss weight (0 = off)")
    ap.add_argument("--prefix", type=float, default=0.0,
                    help="share of training episodes that start from a random valid partial cascade")
    ap.add_argument("--goals", action="store_true",
                    help="goal curriculum: train on targets drawn from every reaction upstream of --target")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    C = load_cascade(args.cascades, args.cascade)
    task = make_task(C, args.target, args.task, seed=args.seed, goals=args.goals)
    env, names, tr, te = task.env, task.names, task.train, task.test
    optima = {p: optimum(env, *p) for p in set(tr) | set(te)}
    print(f"{C.graph['name']}: PPO, task {args.task}, {len(tr)} train / {len(te)} test, arch {args.arch}, align {args.align}")

    def eval_fn(net):
        a = evaluate(env, net, tr, names, optima)
        out = {"train_optimal": a["optimal_rate"], "train_correct": a["correct_rate"], "train_regret": a["mean_regret"]}
        out["align_acc"] = alignment_accuracy(env, net)
        if args.task == "heldout":
            b = evaluate(env, net, te, names, optima)
            out.update(test_optimal=b["optimal_rate"], test_correct=b["correct_rate"], test_regret=b["mean_regret"])
        return out

    net, curve = train(env, tr, iters=args.iters, n_envs=args.n_envs, horizon=args.horizon, arch=args.arch,
                       align=args.align, d=args.d, lr=args.lr, ent_coef=args.ent, seed=args.seed, prefix=args.prefix, afford_beta=args.afford, walk_frac=args.walk, sil=args.sil,
                       eval_every=args.eval_every, eval_fn=eval_fn)
    final = {"train": evaluate(env, net, tr, names, optima)}
    if args.task == "heldout":
        final["test"] = evaluate(env, net, te, names, optima)
    if args.afford:
        # does the policy stand on its own? same net, prior removed
        final["train_no_prior"] = evaluate(env, AffordPolicy(net.net, 0.0), tr, names, optima)
        if args.task == "heldout":
            final["test_no_prior"] = evaluate(env, AffordPolicy(net.net, 0.0), te, names, optima)
    for split, ev in final.items():
        print(f"{split}: optimal {ev['optimal_rate']:.2f}, correct {ev['correct_rate']:.2f}, regret {ev['mean_regret']:.1f}")
        if args.task == "fixed":
            for r in ev["rows"]:
                print(f"  {r['scenario']:6s} return {r['return']:6.0f} / {r['optimum']:6.0f}  steps {r['steps']:3d}"
                      f"  mistakes {r['mistakes']}  ends {r['end']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"config": vars(args), "curve": curve, "final": final}, f, indent=1)


if __name__ == "__main__":
    _main()
