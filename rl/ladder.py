"""
The baseline ladder: every rung scored on exactly the same (scenario, goal)
pairs, with the same rollout and the same metrics.

    0  always_stop      STOP at step 1
       wild_type_path   replay the wild-type route, never STOP
       random_action    uniform over all actions
       best trivial     max(always_stop, wild_type_path) -- the bar to beat.
                        Which of the two is stronger flips with the task, so
                        reporting only one understates it.
    1  reachability     one-shot: is the goal still reachable? Scored as
       (probe)          classification, and as a policy that decides STOP and
                        otherwise walks an oracle path -- so any gap to the
                        oracle is the classifier's error alone.
    2  stepwise         rl/stepwise.py: a label at every step (hint
                        supervision); the same encoder as the agent.
    3  rl               rl/dqn.py: one delayed signal per episode.
       oracle           the optimum (ORACLE): the ceiling.

Rungs 0 and the oracle are free. Rung 2 trains here. Rung 3 takes a
checkpoint (``--dqn``), because training it is a long run of its own.

    PYTHONPATH=. python -m rl.ladder --task heldout --n-goals 8 --epochs 25
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .baselines import Oracle, ReachabilityProbe, reachable_labels, trivial_policies
from .tasks import Task, evaluate, load_cascade, make_task, optimum

ORACLE_NOTE = "uses ground truth the agent never sees: a reference line, not a competitor"


def run(task: Task, policies: dict, optima: dict) -> dict:
    env, out = task.env, {}
    for name, p in policies.items():
        r = evaluate(env, p, task.test, task.names, optima, task)
        out[name] = {"correct": r["correct_rate"], "optimal": r["optimal_rate"],
                     "regret": r["mean_regret"], "stop_base": r["stop_rate"],
                     "by_tier": {k: v["correct_rate"] for k, v in r.get("by_tier", {}).items()},
                     "by_kind": {k: v["correct_rate"] for k, v in r.get("by_kind", {}).items()},
                     "oracle": bool(getattr(p, "oracle", False))}
    return out


def table(rows: dict, tiers: list[str]) -> str:
    w = max(len(k) for k in rows) + 2
    head = f"{'rung':{w}s} {'correct':>8s} {'optimal':>8s} {'regret':>9s}"
    head += "".join(f" {t:>9s}" for t in tiers)
    lines = [head, "-" * len(head)]
    for k, v in rows.items():
        line = f"{k:{w}s} {v['correct']:8.3f} {v['optimal']:8.3f} {v['regret']:9.1f}"
        line += "".join(f" {v['by_tier'].get(t, float('nan')):9.3f}" for t in tiers)
        lines.append(line + ("   *" if v["oracle"] else ""))
    if any(v["oracle"] for v in rows.values()):
        lines.append(f"\n* {ORACLE_NOTE}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--cascade", default="R-HSA-202403")
    ap.add_argument("--target", default="Released NF-kB complex")
    ap.add_argument("--task", default="heldout",
                    choices=["fixed", "heldout", "mutation", "cellline", "newgene", "drug", "reroute"])
    ap.add_argument("--n-goals", type=int, default=8)
    ap.add_argument("--goals-per-scenario", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=25, help="stepwise baseline epochs (0 to skip it)")
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--arch", default="towers", choices=["towers", "flat"])
    ap.add_argument("--explore", type=float, default=0.0)
    ap.add_argument("--dqn", default=None, help="a trained rl/dqn.py --save checkpoint (state_dict) to score as rung 3")
    ap.add_argument("--dqn-d", type=int, default=None, help="--d of the run that produced --dqn (default: --d)")
    ap.add_argument("--dqn-arch", default=None, choices=[None, "towers", "flat"],
                    help="--arch of the run that produced --dqn (default: --arch)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hpa", default="data/hpa/rna_celline_cascade_genes.tsv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    C = load_cascade(args.cascades, args.cascade)
    expr = None
    if args.task == "cellline":
        from reactome_graphs.context import hpa_table
        expr = hpa_table(args.hpa)
    task = make_task(C, args.target, args.task, seed=args.seed, expression=expr,
                     n_goals=args.n_goals, goals_per_scenario=args.goals_per_scenario)
    env = task.env
    optima = {p: optimum(env, *p) for p in set(task.train) | set(task.test)}
    reach = reachable_labels(env, task.test)
    print(f"{C.graph['name']}: task {args.task}, {len(task.train)} train / {len(task.test)} test pairs "
          f"over {len(task.scenarios())} scenarios x {len(task.eval_goals)} goals; "
          f"{reach.mean():.3f} of test pairs reachable")

    policies = trivial_policies(env, seed=args.seed)
    rows = run(task, policies, optima)

    if args.epochs:
        from .stepwise import train_reachability
        print("\none-shot reachability:")
        _, predict, rcurve = train_reachability(env, task.train, epochs=args.epochs, d=args.d,
                                                arch=args.arch, seed=args.seed, log=print)
        rows["reachability (learnt)"] = run(task, {"x": ReachabilityProbe(env, predict)}, optima)["x"]
        held = reachable_labels(env, task.test)
        pred = np.array([predict(s, env.targets[g]) for s, g in task.test])
        rows["reachability (learnt)"]["probe_acc"] = float((pred == held).mean())
        rows["reachability (learnt)"]["train_acc"] = rcurve[-1]["acc"]

    if args.epochs:
        from .stepwise import train as train_stepwise
        print("\nstepwise (hint-supervised):")
        model, curve = train_stepwise(env, task.train, epochs=args.epochs, d=args.d, arch=args.arch,
                                      seed=args.seed, explore=args.explore, log=print)
        rows["stepwise"] = run(task, {"x": model}, optima)["x"]
        rows["stepwise"]["hint_acc"] = curve[-1]["hint_acc"]

    if args.dqn:
        # rl/dqn.py --save writes a state_dict, so rebuild the model around the
        # same env. --dqn-d / --dqn-arch must match the run that produced it.
        from .gnn import GraphHeads
        from .graph_obs import GraphObs
        q = GraphHeads(GraphObs(env), d=args.dqn_d or args.d, arch=args.dqn_arch or args.arch)
        q.load_state_dict(torch.load(args.dqn, map_location="cpu"))
        q.eval()
        rows["rl (dqn)"] = run(task, {"x": q}, optima)["x"]

    best = max(rows["always_stop"]["correct"], rows["wild_type_path"]["correct"])
    order = ["always_stop", "wild_type_path", "random_action", "random_legal (oracle)",
             "stop_or_wild_type (oracle)", "reachability (learnt)", "stepwise", "rl (dqn)", "oracle"]
    rows = {k: rows[k] for k in order if k in rows}
    tiers = sorted({t for v in rows.values() for t in v["by_tier"]})
    print("\n" + table(rows, tiers))
    kinds = sorted({k for v in rows.values() for k in v["by_kind"]})
    if kinds:
        print("\ncorrect by what the perturbation did to the route:")
        print("\n" + table({k: {**v, "by_tier": v["by_kind"]} for k, v in rows.items()}, kinds))
    print(f"\nbest trivial (the bar): {best:.3f}")
    if "stop_or_wild_type (oracle)" in rows:
        print(f"no-search ceiling (perfect reachability + wild-type route): "
              f"{rows['stop_or_wild_type (oracle)']['correct']:.3f} -- beating this needs real routing")
    if "reachability (learnt)" in rows:
        r = rows["reachability (learnt)"]
        print(f"one-shot reachability: {r['probe_acc']:.3f} held-out accuracy "
              f"(train {r['train_acc']:.3f}); its rollout score is that decision alone, "
              f"since the search is handed to an oracle")
    if "stepwise" in rows:
        print(f"stepwise hint accuracy {rows['stepwise']['hint_acc']:.3f} vs rollout correct "
              f"{rows['stepwise']['correct']:.3f}  -- the gap is behaviour-cloning drift")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"config": vars(args), "best_trivial": best,
                       "n_test_pairs": len(task.test), "reachable_frac": float(reach.mean()),
                       "goal_depth": {str(g): task.depth[g] for g in task.eval_goals},
                       "rows": rows}, f, indent=1)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
