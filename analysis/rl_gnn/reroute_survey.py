"""
Which cascades can support a routing task?

TCR is very nearly a tree: blocking a reaction on the route to a goal makes
that goal unreachable 96% of the time, so there is no alternative route to
find and the lesion-only generator yields almost nothing (rl/reroute.py adds
a forced-rescue generator precisely to get around that). This script asks
which of the 593 cascades have genuine route redundancy -- where a lesion on
the route leaves a second way round -- and so could carry the task without
the gain-of-function trick.

Two numbers per cascade:

    multi       reactions with a need more than one reaction can satisfy.
                Cheap, structural, and a necessary condition for redundancy.
    survive     the fraction of on-route lesions the goal survives, from the
                real probe. This is the number that matters.

Searching is itself the obstacle: the oracle, the optimum and the hint labels
all come from ``shortest_fire_path``, a breadth-first search over *sets* of
fired reactions. Its frontier grows with the number of mutually independent
enabled reactions, which is exactly what redundancy means -- so the cascades
worth moving to are the ones where the supervision is hardest to compute. The
probe is therefore run under a ``max_states`` budget and cascades that blow
past it are reported as ``too wide`` rather than silently skipped: that count
is a result, not a failure of the script.

    PYTHONPATH=. python analysis/rl_gnn/reroute_survey.py --out results/rl_gnn/reroute_survey.json
"""

from __future__ import annotations

import argparse
import collections
import json
import pickle
import random
import time

import networkx as nx

from rl.env import CascadeEnv
from rl.q_learning import SearchTooWide, fires_to, shortest_fire_path
from rl.reroute import route_kind


def multi_producer_needs(env: CascadeEnv) -> int:
    return sum(1 for needs in env._needs for ps, _ in needs if len(ps) > 1)


def probe_cascade(C, max_goals: int, max_states: int, seed: int = 0) -> dict:
    env = CascadeEnv(C, scenarios=[{}], targets=None, mode="goal", seed=seed)
    out = {"id": C.graph.get("id"), "name": str(C.graph.get("name", ""))[:46],
           "n": env.n, "multi": multi_producer_needs(env)}
    t0 = time.time()
    try:
        wt = {r: fires_to(env, 0, r, max_states=max_states) for r in range(env.n)}
        goals = [r for r in range(env.n) if wt[r]]
        if len(goals) > max_goals:
            goals = random.Random(seed).sample(goals, max_goals)
        kinds: collections.Counter = collections.Counter()
        for g in goals:
            path = shortest_fire_path(env, 0, g, max_states=max_states)
            for x in path[:-1]:
                env.scenarios.append(env._make({"blocked": [env.reactions[x]]}))
                try:
                    kinds[route_kind(env, len(env.scenarios) - 1, g, wt[g], path)] += 1
                finally:
                    env.scenarios.pop()
    except SearchTooWide as e:
        return out | {"status": "too wide", "detail": str(e)[:80], "secs": round(time.time() - t0, 1)}
    tot = sum(kinds.values())
    # a lesion is on the goal's own route here, so "intact" cannot arise
    survived = tot - kinds["dead"]
    return out | {"status": "ok", "goals": len(goals), "probes": tot,
                  "rewire": kinds["rewire"], "detour": kinds["detour"],
                  "dead": kinds["dead"], "survive": survived / tot if tot else 0.0,
                  "secs": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--max-goals", type=int, default=25, help="goals sampled per cascade")
    ap.add_argument("--max-states", type=int, default=200_000, help="search budget before 'too wide'")
    ap.add_argument("--min-multi", type=int, default=1,
                    help="only probe cascades with at least this many multi-producer needs "
                         "(0 probes everything; redundancy is impossible below 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.cascades, "rb") as f:
        cascades = pickle.load(f)
    rows, t0 = [], time.time()
    for k, C in enumerate(cascades):
        env = CascadeEnv(C, scenarios=[{}], targets=None, mode="goal", seed=args.seed)
        if multi_producer_needs(env) < args.min_multi:
            rows.append({"id": C.graph.get("id"), "name": str(C.graph.get("name", ""))[:46],
                         "n": env.n, "multi": multi_producer_needs(env), "status": "no redundancy",
                         "survive": 0.0})
            continue
        del env
        rows.append(probe_cascade(C, args.max_goals, args.max_states, args.seed))
        r = rows[-1]
        print(f"[{k+1}/{len(cascades)}] {r['id']:16s} {r['name']:46s} n={r['n']:4d} "
              f"multi={r['multi']:3d} {r['status']:12s} "
              f"survive={r.get('survive', float('nan')):6.1%} ({r.get('secs', 0)}s)", flush=True)

    ok = [r for r in rows if r["status"] == "ok"]
    wide = [r for r in rows if r["status"] == "too wide"]
    print(f"\n{len(rows)} cascades in {time.time()-t0:.0f}s: {len(ok)} probed, {len(wide)} too wide, "
          f"{len(rows)-len(ok)-len(wide)} with no multi-producer need at all")
    good = sorted((r for r in ok if r["survive"] > 0), key=lambda r: -r["survive"])
    print(f"{len(good)} cascades where any on-route lesion is survivable\n")
    print(f"{'survive':>8s} {'rewire':>7s} {'detour':>7s} {'n':>5s}  id / name")
    for r in good[:30]:
        print(f"{r['survive']:8.1%} {r['rewire']:7d} {r['detour']:7d} {r['n']:5d}  {r['id']}  {r['name']}")
    if wide:
        print(f"\ntoo wide to search (the supervision cannot be computed on these):")
        for r in wide[:15]:
            print(f"  n={r['n']:4d} multi={r['multi']:3d}  {r['id']:16s} {r['name']}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
