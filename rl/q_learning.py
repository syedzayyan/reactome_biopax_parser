"""
Tabular Q-learning on a CascadeEnv: the sanity check before any GNN.

Deterministic and small, so Q-learning should reach the exact optimum,
which ``optimal_return`` computes by breadth-first search over fired sets
(only reactions upstream of the target can help, so the search stays
small). If the learnt greedy policy doesn't match it, the environment or
the reward is wrong, not the learner.

    PYTHONPATH=. .venv/bin/python -m rl.q_learning                 # TCR, WT + knockouts
"""

from __future__ import annotations

import argparse
import collections
import pickle
import random
import time

import networkx as nx
import numpy as np

from .env import CascadeEnv, find_reaction


def train(env: CascadeEnv, episodes: int = 20000, alpha: float = 0.5, gamma: float = 0.99,
          eps_start: float = 1.0, eps_end: float = 0.02, q_init: float = 0.0, seed: int = 0,
          log_every: int = 0) -> dict:
    """Q-learning with linearly decaying epsilon-greedy. ``q_init`` > 0 is
    optimistic initialisation: untried actions look good, so a deterministic
    environment gets explored systematically (36 correct fires in a row
    never happen by random exploration). Returns {state_key: action values}."""
    rng = random.Random(seed)
    Q: dict = collections.defaultdict(lambda: np.full(env.n_actions, q_init))
    for ep in range(episodes):
        eps = eps_start + (eps_end - eps_start) * min(1.0, ep / (0.8 * episodes))
        env.reset()
        s, done, ret = env.state_key(), False, 0.0
        while not done:
            q = Q[s]
            a = rng.randrange(env.n_actions) if rng.random() < eps else int(rng.choice(np.flatnonzero(q == q.max())))
            _, r, term, trunc, _ = env.step(a)
            s2 = env.state_key()
            target = r if term else r + gamma * Q[s2].max()
            q[a] += alpha * (target - q[a])
            s, done, ret = s2, term or trunc, ret + r
        if log_every and (ep + 1) % log_every == 0:
            print(f"  episode {ep + 1}: eps {eps:.2f}, states {len(Q)}, last return {ret:.0f}")
    return dict(Q)


def rollout(env: CascadeEnv, Q: dict, scenario: int, target: int = 0) -> tuple[float, list]:
    """Greedy episode; returns (undiscounted return, [(action, outcome)])."""
    env.reset(scenario=scenario, target=target)
    done, ret, trace = False, 0.0, []
    while not done:
        q = Q.get(env.state_key())
        a = env.STOP if q is None else int(np.argmax(q))
        _, r, term, trunc, info = env.step(a)
        ret += r
        trace.append((a, info["outcome"]))
        done = term or trunc
    return ret, trace


def need_graph(env: CascadeEnv) -> nx.DiGraph:
    """producer -> consumer over reaction indices, cached on the env. Built
    once: goal-conditioned evaluation asks for depths scenario x goal times,
    and rebuilding it per call dominated the cost."""
    S = getattr(env, "_need_graph", None)
    if S is None:
        S = nx.DiGraph()
        S.add_nodes_from(range(env.n))
        for i, needs in enumerate(env._needs):
            for ps, _ in needs:
                S.add_edges_from((p, i) for p in ps)
        env._need_graph = S
    return S


class SearchTooWide(Exception):
    """``shortest_fire_path`` passed its ``max_states`` budget.

    The frontier is a set of *fired sets*, so it grows with the number of
    mutually independent enabled reactions, not with the number of reactions.
    On a near-tree cascade (TCR) it stays tiny; on a redundant one -- the kind
    worth moving to for a routing task -- it can blow up, and with it the
    oracle, the optimum and the hint labels, which all come from here. Raised
    rather than returning None so a caller cannot mistake "too wide to search"
    for "unreachable"."""


def shortest_fire_path(env: CascadeEnv, scenario: int, reaction: int,
                       fired: frozenset = frozenset(),
                       max_states: int | None = None) -> list[int] | None:
    """The fewest valid fires that reach ``reaction`` from ``fired``, as the
    list of actions to take (ending with ``reaction``); None if unreachable.

    Breadth-first over sets of fired reactions, restricted to the target's
    ancestors so detours are never explored. This is the optimal trajectory,
    so it is also the per-step supervision a step-by-step (hint-supervised)
    model trains on -- see rl/stepwise.py.

    ``max_states`` caps the states visited, raising ``SearchTooWide``; None
    (the default) is unbounded, so every existing caller is unchanged."""
    sc = env.scenarios[scenario]
    t = reaction
    if t not in sc.can_fire:
        return None
    up = {t} | nx.ancestors(need_graph(env), t)
    start = frozenset(fired)
    parent: dict = {start: None}
    frontier = [start]
    while frontier:
        nxt = []
        for f in frontier:
            for a in env.enabled(f, sc) & up:
                if a == t:
                    path, node = [t], f
                    while parent[node] is not None:
                        node, act = parent[node]
                        path.append(act)
                    return path[::-1]
                g = f | {a}
                if g not in parent:
                    parent[g] = (f, a)
                    nxt.append(g)
                    if max_states is not None and len(parent) > max_states:
                        raise SearchTooWide(f"{len(parent)} fired-sets visited reaching "
                                            f"{env.name(reaction)} in scenario {scenario}")
        frontier = nxt
    return None


def fires_to(env: CascadeEnv, scenario: int, reaction: int, fired: frozenset = frozenset(),
             max_states: int | None = None) -> int | None:
    """Fewest valid fires that reach ``reaction`` (a reaction index, not a
    position in ``env.targets``); None if it cannot fire in this scenario.
    Lets a goal's depth be measured before it is registered as a target."""
    path = shortest_fire_path(env, scenario, reaction, fired, max_states=max_states)
    return None if path is None else len(path)


def min_fires(env: CascadeEnv, scenario: int, target: int = 0) -> int | None:
    """Fewest valid fires that reach ``env.targets[target]`` (None if
    unreachable)."""
    return fires_to(env, scenario, env.targets[target])


def optimal_return(env: CascadeEnv, scenario: int, target: int = 0) -> float:
    """Best undiscounted return in goal mode (or dense mode: fire all)."""
    R = env.rewards
    if env.mode == "dense":
        return R["fire"] * len(env.scenarios[scenario].can_fire)
    k = min_fires(env, scenario, target)
    return R["stop_right"] if k is None else k * R["fire"] + R["goal"]


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cascades", default="data/cascades/cascades.pkl")
    ap.add_argument("--cascade", default="R-HSA-202403")
    ap.add_argument("--target", default="Released NF-kB complex")
    ap.add_argument("--genes", nargs="*", default=["", "ZAP70", "BCL10", "CSK", "LAT"],
                    help="one knockout scenario per gene; '' is wild type")
    ap.add_argument("--mode", default="goal", choices=["goal", "dense"])
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--alpha", type=float, default=1.0, help="1 is exact for a deterministic env")
    ap.add_argument("--q-init", type=float, default=100.0, help="optimistic initial Q")
    ap.add_argument("--eps", type=float, default=0.1, help="starting epsilon")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    with open(args.cascades, "rb") as f:
        C = next(c for c in pickle.load(f) if c.graph["id"] == args.cascade)
    scenarios = [{"genes": [g]} if g else {} for g in args.genes]
    env = CascadeEnv(C, scenarios=scenarios, targets=[find_reaction(C, args.target)], mode=args.mode, seed=args.seed)
    print(f"{C.graph['name']}: {env.n} reactions, target '{env.name(env.targets[0])}', mode {args.mode}")
    t0 = time.time()
    Q = train(env, episodes=args.episodes, alpha=args.alpha, eps_start=args.eps, q_init=args.q_init, seed=args.seed, log_every=args.episodes // 5)
    print(f"trained in {time.time() - t0:.1f} s, {len(Q)} states")
    for i, g in enumerate(args.genes):
        ret, trace = rollout(env, Q, i)
        best = optimal_return(env, i)
        bad = sum(o in ("invalid", "repeat", "stop_wrong") for _, o in trace)
        print(f"  {g or 'WT':6s} return {ret:6.0f} / optimum {best:6.0f}  steps {len(trace):3d}  mistakes {bad}"
              f"  ends with {trace[-1][1]}")


if __name__ == "__main__":
    _main()
