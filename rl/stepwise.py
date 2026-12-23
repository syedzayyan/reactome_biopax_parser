"""
The step-by-step baseline: a GNN trained to predict the next action of the
*optimal* trajectory, supervised at every step.

This is the hint-supervised rung of the ladder. It is the same encoder and
action head the RL agent uses (rl/gnn.py), so the comparison isolates how the
policy is learnt, not what it is made of:

    this module   a label at every step -- the optimal action in this state
                  (CLRS-style "hints": the algorithm's own trajectory).
    rl/dqn.py     one delayed signal at the end of the episode.

The algorithm being imitated is the environment's firing rule run to the goal,
and ``shortest_fire_path`` (rl/q_learning.py) is its trace. So the labels cost
nothing -- but they are the simulator. A model that needs them is distilling
``propagate``; the RL agent is given only the terminal reward and has to
discover the rule. That is the comparison, and either outcome is a result.

Known weakness, reported rather than patched: training states come from the
optimal path, so at evaluation one wrong step lands the model in a state it
never saw and errors compound (the standard behaviour-cloning drift; DAgger
would be the fix). ``--explore`` mixes in states reached by the model's own
greedy rollouts, a cheap half-measure, off by default.

Where several shortest paths exist, one canonical path is taken as the label,
so a model that picks a different optimal action is marked wrong during
training although it is right. Accuracy on the hints therefore reads low;
the rollout metrics in ``evaluate`` are what matter.

    PYTHONPATH=. python -m rl.stepwise --task heldout --n-goals 8 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .env import CascadeEnv
from .gnn import GraphHeads
from .graph_obs import GraphObs
from .q_learning import shortest_fire_path
from .tasks import Task, as_pairs, evaluate, load_cascade, make_task, optimum


def hints(env: CascadeEnv, pairs, log=print) -> list[tuple[int, int, frozenset, int]]:
    """(scenario, goal reaction, state, optimal action) for every step of the
    optimal trajectory of every pair. An unreachable pair contributes the one
    example that matters for it: STOP, from the empty state."""
    out, t0 = [], time.time()
    for si, ti in as_pairs(pairs):
        goal = env.targets[ti]
        path = shortest_fire_path(env, si, goal)
        if path is None:
            out.append((si, goal, frozenset(), env.STOP))
            continue
        fired: frozenset = frozenset()
        for a in path:
            out.append((si, goal, fired, a))
            fired = fired | {a}
    log(f"  {len(out)} hints from {len(pairs)} pairs in {time.time() - t0:.1f}s")
    return out


def _batch(env: CascadeEnv, rows) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    si = torch.tensor([r[0] for r in rows])
    ti = torch.tensor([r[1] for r in rows])
    fired = torch.zeros(len(rows), env.n)
    for k, r in enumerate(rows):
        if r[2]:
            fired[k, list(r[2])] = 1.0
    return si, ti, fired, torch.tensor([r[3] for r in rows])


@torch.no_grad()
def _greedy_states(env: CascadeEnv, model, pairs, rng, cap: int = 2) -> list[tuple[int, int, frozenset, int]]:
    """States the model's own greedy rollout reaches, labelled with the
    optimal action there (a cheap stand-in for DAgger)."""
    extra = []
    for si, ti in pairs:
        goal = env.targets[ti]
        env.reset(scenario=si, target=ti)
        for _ in range(cap):
            s, t_ = torch.tensor([si]), torch.tensor([goal])
            fired = torch.zeros(1, env.n)
            fired[0, list(env.fired)] = 1.0
            a = int(model(s, t_, fired)[0][0].argmax())
            _, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
            p = shortest_fire_path(env, si, goal, env.fired)
            extra.append((si, goal, frozenset(env.fired), p[0] if p else env.STOP))
    return extra


def train(env: CascadeEnv, pairs, epochs: int = 30, batch: int = 128, d: int = 32, arch: str = "towers",
          lr: float = 1e-3, seed: int = 0, explore: float = 0.0, protein_features=None, drug_features=None,
          eval_every: int = 0, eval_fn=None, log=print):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    go = GraphObs(env, protein_features=protein_features, drug_features=drug_features)
    model = GraphHeads(go, d=d, arch=arch)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    data = hints(env, pairs, log=log)
    pairs = as_pairs(pairs)
    curve = []
    for ep in range(1, epochs + 1):
        rows = list(data)
        if explore > 0 and ep > 1:
            model.eval()
            rows += _greedy_states(env, model, rng.sample(pairs, max(1, round(explore * len(pairs)))), rng)
            model.train()
        rng.shuffle(rows)
        tot, hit, n = 0.0, 0, 0
        for k in range(0, len(rows), batch):
            si, ti, fired, y = _batch(env, rows[k:k + batch])
            out, _ = model(si, ti, fired)
            loss = F.cross_entropy(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); hit += int((out.argmax(1) == y).sum()); n += len(y)
        rec = {"epoch": ep, "loss": tot / n, "hint_acc": hit / n, "n_hints": n}
        if eval_every and (ep % eval_every == 0 or ep == epochs) and eval_fn is not None:
            model.eval(); rec.update(eval_fn(model)); model.train()
        curve.append(rec)
        log("  " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))
    model.eval()
    return model, curve


def train_reachability(env: CascadeEnv, pairs, epochs: int = 30, batch: int = 128, d: int = 32,
                       arch: str = "towers", lr: float = 1e-3, seed: int = 0, protein_features=None,
                       drug_features=None, log=print):
    """The one-shot rung: from the initial state (nothing fired) and the goal,
    predict whether the goal is still reachable -- no trajectory, one label per
    pair. Answers 'does anything sequential help at all?'; paired with
    ``baselines.ReachabilityProbe`` it is scored on the same rollout as the
    rest of the ladder, with the search handed to an oracle so the only thing
    measured is this decision.

    Trains the value head (GraphHeads returns one scalar per graph) with BCE."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    go = GraphObs(env, protein_features=protein_features, drug_features=drug_features)
    model = GraphHeads(go, d=d, arch=arch)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rows = [(si, env.targets[ti], float(env.targets[ti] in env.scenarios[si].can_fire))
            for si, ti in as_pairs(pairs)]
    curve = []
    for ep in range(1, epochs + 1):
        rng.shuffle(rows)
        tot, hit, n = 0.0, 0, 0
        for k in range(0, len(rows), batch):
            chunk = rows[k:k + batch]
            si = torch.tensor([r[0] for r in chunk])
            ti = torch.tensor([r[1] for r in chunk])
            y = torch.tensor([r[2] for r in chunk])
            _, v = model(si, ti, torch.zeros(len(chunk), env.n))
            loss = F.binary_cross_entropy_with_logits(v.squeeze(-1), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y); hit += int(((v.squeeze(-1) > 0).float() == y).sum()); n += len(y)
        curve.append({"epoch": ep, "loss": tot / n, "acc": hit / n})
        log(f"  epoch {ep}  loss {tot / n:.3f}  reach_acc {hit / n:.3f}")
    model.eval()

    @torch.no_grad()
    def predict(scenario: int, goal_reaction: int) -> bool:
        _, v = model(torch.tensor([scenario]), torch.tensor([goal_reaction]), torch.zeros(1, env.n))
        return bool(v.squeeze() > 0)

    return model, predict, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--cascade", default="R-HSA-202403")
    ap.add_argument("--target", default="Released NF-kB complex")
    ap.add_argument("--task", default="heldout",
                    choices=["fixed", "heldout", "mutation", "cellline", "newgene", "drug", "reroute"])
    ap.add_argument("--n-goals", type=int, default=0)
    ap.add_argument("--goals-per-scenario", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--arch", default="towers", choices=["towers", "flat"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--explore", type=float, default=0.0,
                    help="fraction of pairs to also collect own-rollout states for (DAgger-lite)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hpa", default="data/hpa/rna_celline_cascade_genes.tsv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    C = load_cascade(args.cascades, args.cascade)
    expr = None
    if args.task == "cellline":
        from reactome_graphs.context import hpa_table
        expr = hpa_table(args.hpa)
    task: Task = make_task(C, args.target, args.task, seed=args.seed, expression=expr,
                           n_goals=args.n_goals, goals_per_scenario=args.goals_per_scenario)
    env, names, tr, te = task.env, task.names, task.train, task.test
    optima = {p: optimum(env, *p) for p in set(tr) | set(te)}
    print(f"{C.graph['name']}: step-by-step baseline, task {args.task}, "
          f"{len(tr)} train / {len(te)} test pairs over {len(task.eval_goals)} goals")

    def eval_fn(model):
        a = evaluate(env, model, tr, names, optima, task)
        out = {"train_correct": a["correct_rate"], "train_optimal": a["optimal_rate"]}
        if te:
            b = evaluate(env, model, te, names, optima, task)
            out.update(test_correct=b["correct_rate"], test_optimal=b["optimal_rate"],
                       test_regret=b["mean_regret"], test_stop_base=b["stop_rate"])
        return out

    model, curve = train(env, tr, epochs=args.epochs, batch=args.batch, d=args.d, arch=args.arch,
                         lr=args.lr, seed=args.seed, explore=args.explore,
                         eval_every=args.eval_every, eval_fn=eval_fn)
    final = {"train": evaluate(env, model, tr, names, optima, task)}
    if te:
        final["test"] = evaluate(env, model, te, names, optima, task)
        for g, ps in task.groups.items():
            if not g.endswith("train"):
                final[g] = evaluate(env, model, ps, names, optima, task)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"config": vars(args), "curve": curve, "final": final}, f, indent=1)
        print(f"  -> {args.out}")
    for k, v in final.items():
        print(f"{k:16s} correct {v['correct_rate']:.3f}  optimal {v['optimal_rate']:.3f}  "
              f"regret {v['mean_regret']:7.1f}  (always-STOP {v['stop_rate']:.3f}, n={len(v['rows'])})")


if __name__ == "__main__":
    main()
