"""Are the ligand-rich cascades actually small, or does the cut make them small?

`paper_files/database.md` §10.7 recorded that the cascades carrying agonist data are
tiny -- G alpha (s) is 8 reactions, G alpha (q) 9 -- and concluded drug work
has to choose between a big graph and a strong signal.

That conclusion was about the *cascade boundary*, not the biology. A cascade
is cut to one coherent Reactome pathway, so a GPCR is severed from everything
it activates downstream. In the merged corpus flow graph those same reactions
have hundreds of descendants.

This builds an alternative: a **reachability cascade**, rooted at chosen
reactions and extended along flow edges through the whole corpus, ignoring
pathway boundaries. It is a different object from a coherence-cut cascade --
it has no single Reactome pathway, so `coherence` is meaningless for it and
its steps come from the merged graph -- and it is the right shape for a task
where the perturbation acts at the top and the readout is far downstream.

    PYTHONPATH=. uv run --no-sync python -m analysis.reachability_cascades
"""

from __future__ import annotations

import collections
import csv
import pickle
from pathlib import Path

import networkx as nx

from reactome_graphs.cascades import FLOW

CASCADES = "data/cascades/cascades.pkl"
REACTION_GRAPH = "data/cascades/reaction_graph.pkl"
# the ligand-rich cascades from the agonist survey, plus two controls
ROOTS = ["G alpha (s) signalling events", "G alpha (q) signalling events",
         "G alpha (i) signalling events", "Signaling by GPCR",
         "PPARalpha activates gene expression", "Signaling by EGFR"]


def flow_graph(path: str = REACTION_GRAPH) -> nx.DiGraph:
    """Reaction -> reaction over flow-carrying `next_step` edges only."""
    G = pickle.load(open(path, "rb"))
    F = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if d.get("type") == "next_step" and d.get("flow") in FLOW:
            F.add_edge(u, v)
    return F, G


def reachable(F: nx.DiGraph, roots, depth: int | None = None) -> set:
    """Roots plus everything downstream of them, optionally depth-capped."""
    out = set(roots)
    for r in roots:
        if r not in F:
            continue
        if depth is None:
            out |= nx.descendants(F, r)
        else:
            out |= set(nx.single_source_shortest_path_length(F, r, cutoff=depth))
    return out


def report(write: str = "results/reachability_cascades.csv") -> list[dict]:
    F, G = flow_graph()
    cascades = {C.graph.get("name"): C for C in pickle.load(open(CASCADES, "rb"))}
    print(f"corpus flow graph: {F.number_of_nodes():,} reactions, "
          f"{F.number_of_edges():,} edges\n")

    rows = []
    for name in ROOTS:
        C = cascades.get(name)
        if C is None:
            print(f"  (no cascade named {name!r})")
            continue
        roots = [n for n, d in C.nodes(data=True) if d["kind"] == "reaction"]
        sizes = {d: len(reachable(F, roots, d)) for d in (1, 2, 3, 5, 10)}
        full = reachable(F, roots)
        # how many Reactome pathways does the expansion pull in? a
        # reachability cascade that spans 40 pathways is a different kind of
        # object from one that stays inside two.
        paths = collections.Counter(G.nodes[n].get("pathway") for n in full
                                    if n in G)
        rows.append({"cascade": name, "cascade_reactions": len(roots),
                     "full": len(full), "pathways": len(paths),
                     **{f"depth_{d}": v for d, v in sizes.items()},
                     "top_pathways": [p for p, _ in paths.most_common(4) if p]})
        print(f"{name[:36]:38s} cascade {len(roots):3d} rx")
        print(f"  {'depth:':>8s} " + "  ".join(f"+{d}:{v}" for d, v in sizes.items())
              + f"   full: {len(full)} rx over {len(paths)} pathways")

    print("\nThe cut, not the biology, is what makes these small: a GPCR cascade")
    print("of 8-11 reactions sits upstream of several hundred.")

    if write:
        out = Path(write)
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            cols = ["cascade", "cascade_reactions", "depth_1", "depth_2", "depth_3",
                    "depth_5", "depth_10", "full", "pathways", "top_pathways"]
            w.writerow(cols)
            for r in rows:
                w.writerow([r[c] if c != "top_pathways" else "|".join(r[c])
                            for c in cols])
        print(f"\nwrote {out}")
    return rows


if __name__ == "__main__":
    report()
