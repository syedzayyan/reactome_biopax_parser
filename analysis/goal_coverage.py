"""How many goals does it take to stop a perturbation being invisible?

With one target, a reaction that is not an ancestor of it cannot change
the reward, so no perturbation there is learnable: 37.3% of the corpus
(results/goal_coverage figures below, and the branch-blindness sweep).
``CascadeEnv`` already takes a list of targets and ``reset`` samples one
per episode, and ``tasks._select_goals`` already spreads extra goals over
the depth tiers -- but ``--n-goals`` defaults to 0, so every run so far
has been single-target.

This measures coverage as a function of ``n_goals``: the share of
reactions that are an ancestor of (or are) at least one goal. It matters
most for the cascades where the agonist data lives, which are also the
most branch-blind ones -- SUMOylation is 95.6% blind with one target and
carries 143 activating ligands.

    PYTHONPATH=. uv run --no-sync python -m analysis.goal_coverage
"""

from __future__ import annotations

import pickle
import random

import networkx as nx

from reactome_graphs.cascades import step_graph
from reactome_graphs.propagate import _ANY, _healthy

CASCADES = "data/cascades/cascades.pkl"
# the cascades that carry activating ligands, with their ligand counts, plus
# TCR as the reference task
INTEREST = {
    "SUMOylation": 143, "Regulation of lipid metabolism by PPARalpha": 65,
    "Transcriptional regulation by RUNX2": 53, "Circadian clock": 45,
    "Signaling by ERBB4": 32, "G alpha (q) signalling events": 460,
    "G alpha (i) signalling events": 889, "G alpha (s) signalling events": 308,
    "Transcriptional Regulation by TP53": 0, "TCR signaling": 0,
    "Signaling by EGFR": 0,
}
N_GOALS = (1, 2, 4, 8, 16, 32)
SEEDS = (0, 1, 2)


def coverage(S: nx.DiGraph, goals) -> float:
    """Share of reactions that can affect whether some goal is reached."""
    on = set(goals)
    for g in goals:
        on |= nx.ancestors(S, g)
    return len(on) / S.number_of_nodes()


def tiers(S: nx.DiGraph, deepest) -> dict:
    """Reactions by depth from the sources, for tier-spread sampling."""
    order = {r: len(nx.ancestors(S, r)) for r in S}
    return order


def pick(S, order, n, rng) -> list:
    """Mimic ``tasks._select_goals``: spread over depth tiers, random within."""
    buckets: dict = {}
    for r, d in order.items():
        key = 0 if d < 3 else 1 if d < 10 else 2 if d < 30 else 3
        buckets.setdefault(key, []).append(r)
    for v in buckets.values():
        rng.shuffle(v)
    out, keys = [], [k for k in sorted(buckets) if buckets[k]]
    while len(out) < n and keys:
        for k in list(keys):
            if not buckets[k]:
                keys.remove(k)
                continue
            out.append(buckets[k].pop())
            if len(out) == n:
                break
    return out


def main() -> None:
    cascades = {str(C.graph.get("name")): C for C in pickle.load(open(CASCADES, "rb"))}
    header = "  ".join(f"n={n:<2}" for n in N_GOALS)
    print(f"{'cascade':42s} {'rx':>4} {'lig':>5}  {header}")
    corpus = []
    for name, ligands in INTEREST.items():
        C = cascades.get(name)
        if C is None:
            print(f"{name[:42]:42s}  not found")
            continue
        S = step_graph(_healthy(C), keep=_ANY)
        if S.number_of_nodes() < 2:
            continue
        order = tiers(S, None)
        cells = []
        for n in N_GOALS:
            got = []
            for seed in SEEDS:
                rng = random.Random(seed)
                got.append(coverage(S, pick(S, order, min(n, S.number_of_nodes()), rng)))
            cells.append(sum(got) / len(got))
        row = "  ".join(f"{c:5.1%}" for c in cells)
        print(f"{name[:42]:42s} {S.number_of_nodes():4d} {ligands:5d}  {row}")
        corpus.append(cells)

    print("\ncorpus-wide (all 593 cascades, seed 0)")
    allc = []
    for C in pickle.load(open(CASCADES, "rb")):
        S = step_graph(_healthy(C), keep=_ANY)
        if S.number_of_nodes() < 2:
            continue
        order = tiers(S, None)
        allc.append([coverage(S, pick(S, order, min(n, S.number_of_nodes()),
                                      random.Random(0))) for n in N_GOALS])
    import numpy as np
    arr = np.array(allc)
    print("  " + "  ".join(f"n={n}: {arr[:, i].mean():5.1%}"
                           for i, n in enumerate(N_GOALS)))
    print("  " + "  ".join(f"n={n}: {(arr[:, i] < 0.5).mean():5.1%} <50%"
                           for i, n in enumerate(N_GOALS)))


if __name__ == "__main__":
    main()
