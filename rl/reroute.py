"""
Rerouting: perturbations that change the *route* to a goal rather than
destroying it.

The knockout tasks turned out to be mostly a reachability question. Blocking
a reaction on the route to a goal makes that goal unreachable 96% of the time
in TCR (``python -m rl.reroute`` prints the census for any cascade), because
the cascade is very nearly a tree. Where the answer is almost always "the
goal is reachable, by the one route it always had", a one-shot classifier
with an oracle search scores 0.907 and a learnt policy 0.953 -- the search is
not what is being measured.

This module builds pairs where the search *is* what is measured, by
classifying what a perturbation does to a (scenario, goal) pair:

    dead      the goal cannot fire. STOP is right -- what ``always_stop`` gets.
    intact    the goal is reachable and the wild-type route still runs, step
              for step. What ``wild_type_path`` gets.
    rewire    reachable, the wild-type route is cut, another route of the
              same length exists.
    detour    reachable, the wild-type route is cut, the shortest route is
              now longer.
    bypass    reachable, the wild-type route is cut, and the shortest route
              is *shorter* -- a forced (gain-of-function) reaction fires
              without its upstream, so the route starts partway down.

The three middle kinds are the ones that matter: on them ``always_stop`` is
wrong because the goal is reachable, and ``wild_type_path`` is wrong because
the route it replays is cut. Both trivial rungs fail, so a score there cannot
come from guessing the reachability question.

Two generators, because the first one alone is not enough on a tree:

    lesion      block one reaction on the goal's wild-type route. Gives
                ``dead`` when the cascade has no redundancy there, and
                ``rewire`` / ``detour`` when it has.
    lesion+GoF  block one reaction on the route and force one downstream of
                it. ``propagate`` lets a forced reaction fire whatever
                happens upstream, so the goal is reachable again from a new
                entry point: ``bypass``. Works on a tree, which is why it is
                here. Biologically it is the resistance case -- an inhibitor
                upstream, a constitutively active enzyme below it.

Both perturbations are visible to the agent: ``blocked`` and ``forced`` are
per-reaction features (``v_blocked`` / ``v_forced`` in rl/graph_obs.py). So
the task is not inference about what the perturbation destroyed -- that is
the knockout task -- it is routing given a lesion the agent can see. Held-out
lesion sites are unseen positions in the graph, so generalising over them is
the GNN's job and not memorisation of a scenario index.

    PYTHONPATH=. python -m rl.reroute --cascade R-HSA-202403
"""

from __future__ import annotations

import argparse
import collections
import random
import typing

from .env import CascadeEnv
from .q_learning import fires_to, shortest_fire_path

KINDS = ("dead", "intact", "rewire", "detour", "bypass")
REROUTED = ("rewire", "detour", "bypass")   # both trivial rungs are wrong on these


class Lesion(typing.NamedTuple):
    """A perturbation spec plus where it came from, so a split can hold out
    the *site* rather than the scenario."""

    spec: dict
    name: str
    site: int                     # the blocked reaction (index), -1 for wild type
    rescue: int | None            # the forced reaction, if any


def route_valid(env: CascadeEnv, scenario: int, path: typing.Sequence[int]) -> bool:
    """Would firing ``path`` in order actually work in this scenario? Exactly
    what ``baselines.WildTypePath`` experiences, so ``intact`` means that rung
    is right and the other kinds mean it is wrong."""
    sc = env.scenarios[scenario]
    fired: frozenset = frozenset()
    for a in path:
        if a not in env.enabled(fired, sc):
            return False
        fired = fired | {a}
    return True


def route_kind(env: CascadeEnv, scenario: int, goal: int, wt_depth: int | None = None,
               wt_path: typing.Sequence[int] | None = None, wt_scenario: int = 0) -> str:
    """One of ``KINDS`` for this (scenario, goal reaction) pair. ``wt_depth``
    and ``wt_path`` are the wild-type answers, passed in when they are already
    known (they are the same for every scenario, and recomputing them per pair
    dominated the cost)."""
    if wt_path is None:
        wt_path = shortest_fire_path(env, wt_scenario, goal) or []
    if wt_depth is None:
        wt_depth = len(wt_path) or None
    d = fires_to(env, scenario, goal)
    if d is None:
        return "dead"
    if wt_path and route_valid(env, scenario, wt_path):
        return "intact"
    if wt_depth is None or d == wt_depth:
        return "rewire"
    return "detour" if d > wt_depth else "bypass"


def lesions_for_goal(env: CascadeEnv, goal: int, rescues: int = 1, wt_scenario: int = 0,
                     rng: random.Random | None = None) -> list[Lesion]:
    """Lesion specs built from this goal's wild-type route: one per on-route
    reaction, plus a lesion+rescue pair wherever the lesion kills the goal and
    forcing something downstream brings it back.

    ``rescues``: how many rescue sites to keep per lesion (they are tried from
    just below the lesion downwards, which is the shortest bypass first)."""
    path = shortest_fire_path(env, wt_scenario, goal)
    if not path:
        return []
    out: list[Lesion] = []
    for i, x in enumerate(path[:-1]):                       # never the goal itself
        node = env.reactions[x]
        out.append(Lesion({"blocked": [node]}, f"block:{env.index[node]}", x, None))
        if probe(env, {"blocked": [node]}, goal) is not None:
            continue                                        # redundancy already handles it
        kept = 0
        for r in path[i + 1:]:
            spec = {"blocked": [node], "forced": [env.reactions[r]]}
            if probe(env, spec, goal) is None:
                continue
            out.append(Lesion(spec, f"block:{x}+force:{r}", x, r))
            kept += 1
            if kept >= rescues:
                break
    return out


def _temp(env: CascadeEnv, spec: dict) -> int:
    """Append ``spec`` as a scenario and return its index.

    The caller **must** pop it again (``probe`` and ``census`` do, in a
    ``finally``). Leaving it on shifts every later scenario index relative to
    whatever list the caller keeps alongside ``env.scenarios``, which is a
    silent corruption rather than an error -- use ``probe`` unless the
    scenario is meant to stay."""
    env.scenarios.append(env._make(spec))
    return len(env.scenarios) - 1


def probe(env: CascadeEnv, spec: dict, goal: int) -> int | None:
    """Depth of ``goal`` under ``spec`` without keeping the scenario."""
    si = _temp(env, spec)
    try:
        return fires_to(env, si, goal)
    finally:
        env.scenarios.pop()


def census(env: CascadeEnv, goals: typing.Sequence[int] | None = None,
           wt_scenario: int = 0) -> collections.Counter:
    """What the lesion generators yield on this cascade, by kind: the
    feasibility check to run before building a task on a new cascade."""
    goals = list(range(env.n)) if goals is None else list(goals)
    wt = {g: fires_to(env, wt_scenario, g) for g in goals}
    out: collections.Counter = collections.Counter()
    for g in goals:
        if not wt[g]:
            continue
        path = shortest_fire_path(env, wt_scenario, g)
        for les in lesions_for_goal(env, g, wt_scenario=wt_scenario):
            si = _temp(env, les.spec)
            try:
                out[route_kind(env, si, g, wt[g], path, wt_scenario)] += 1
            finally:
                env.scenarios.pop()
    return out


def _main(argv=None):
    from .tasks import load_cascade
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--cascade", default="R-HSA-202403")
    ap.add_argument("--max-goals", type=int, default=0, help="sample this many goals (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    C = load_cascade(args.cascades, args.cascade)
    env = CascadeEnv(C, scenarios=[{}], targets=None, mode="goal", seed=args.seed)
    goals = [r for r in range(env.n) if fires_to(env, 0, r)]
    if args.max_goals and len(goals) > args.max_goals:
        goals = random.Random(args.seed).sample(goals, args.max_goals)
    print(f"{C.graph['name']}: {env.n} reactions, {len(goals)} goals probed")
    c = census(env, goals)
    tot = sum(c.values()) or 1
    for k in KINDS:
        print(f"  {k:8s} {c[k]:6d}  {c[k] / tot:6.1%}")
    r = sum(c[k] for k in REROUTED)
    print(f"  {'rerouted':8s} {r:6d}  {r / tot:6.1%}  (both trivial rungs wrong)")


if __name__ == "__main__":
    _main()
