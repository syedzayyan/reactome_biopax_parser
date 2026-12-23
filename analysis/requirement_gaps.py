"""How wide is the gap between the flow graph and the requirement graph?

``requirements_by_need`` drops a need that it judges to be starting
material, and a dropped need is unblockable: no upstream perturbation can
ever reach the reaction through it. Two rule arms can drop one (see
``propagate.requirements_by_need``):

    unfed    nothing upstream of the reaction makes it
    basal    the reaction sits in a feedback loop, only the loop makes the
             need, and the need is unmodified (no PTM, no small molecule)

The second arm is the one to watch. It was added so the insulin receptor's
recycling loop would not cut itself off, but it fires on any plain complex
produced inside a strongly connected component -- and a strongly connected
component here is often just curation, not a real cycle.

This sweep counts, over every cascade:

  * flow edges A -> B where A supplies a need of B that was dropped, so
    blocking A cannot affect B through that need (split by rule arm, and
    by whether A survives as a producer of some *other* need of B)
  * reactions with no blockable need at all -- propagation dead zones

    PYTHONPATH=. uv run --no-sync python -m analysis.requirement_gaps
"""

from __future__ import annotations

import collections
import csv
import pickle
from pathlib import Path

import networkx as nx

from reactome_graphs.cascades import step_graph
from reactome_graphs.propagate import (_ANY, CURRENCY, _Flow, _basal, _healthy,
                                       requirements_by_need)

CASCADES = "data/cascades/cascades.pkl"


def dropped_needs(C, S=None, external=("extracellular region",)) -> tuple[dict, dict]:
    """``{reaction: {need: arm}}`` for needs dropped as starting material,
    and ``{reaction: {need: {producers}}}`` for the raw groups before the
    drop. Mirrors ``requirements_by_need`` so the arms can be told apart."""
    H = _healthy(C)
    S = step_graph(H, keep=_ANY) if S is None else S
    flow = _Flow(H, CURRENCY)

    raw: dict = {}
    for r in S:
        groups: dict = collections.defaultdict(set)
        needs = flow.needs(r)
        for p in S.predecessors(r):
            outs, made = flow.outputs(p), flow.made(p)
            oc = set().union(*(flow.closure(x) for x in outs)) if outs else set()
            hit = [n for n in needs if flow.supplies(outs, n)]
            if not hit:
                hit = [n for n in needs if made & flow.closure(n)]
            if not hit:
                hit = [n for n in needs if oc & flow.closure(n)]
            for n in hit or [("link", p)]:
                groups[n].add(p)
        raw[r] = dict(groups)

    ext = set(external)
    loop_of = {r: i for i, comp in enumerate(nx.strongly_connected_components(S))
               for r in comp}
    drop: dict = {}
    for r in S:
        up = nx.ancestors(S, r)
        outside = {p for p in up if loop_of[p] != loop_of[r]}
        out = {}
        for n in flow.needs(r):
            if H.nodes[n].get("location") in ext:
                out[n] = "external"
                continue

            def fed(ps):
                return any(flow.supplies(flow.outputs(p), n)
                           or flow.made(p) & flow.closure(n) for p in ps)

            if not fed(up):
                out[n] = "unfed"
            elif len(up) > len(outside) and not fed(outside) and _basal(H, flow, n):
                out[n] = "basal"
        drop[r] = out
    return drop, raw


def sweep(cascades) -> list[dict]:
    rows = []
    for C in cascades:
        H = _healthy(C)
        S = step_graph(H, keep=_ANY)
        kept = requirements_by_need(C, S)
        drop, raw = dropped_needs(C, S)

        edges = S.number_of_edges()
        lost = collections.Counter()
        lost_total = collections.Counter()
        for r in S:
            surviving = {p for ps in kept.get(r, {}).values() for p in ps}
            for need, arm in drop[r].items():
                for p in raw[r].get(need, ()):
                    if not S.has_edge(p, r):
                        continue
                    lost_total[arm] += 1
                    if p not in surviving:
                        lost[arm] += 1          # A->B now carries nothing
        deadzone = [r for r in S if not kept.get(r)]
        rows.append({
            "cascade": C.graph.get("name"), "id": C.graph.get("id"),
            "reactions": S.number_of_nodes(), "flow_edges": edges,
            "edges_lost_basal": lost["basal"],
            "edges_lost_unfed": lost["unfed"],
            "edges_lost_external": lost["external"],
            "needs_dropped_basal": lost_total["basal"],
            "needs_dropped_unfed": lost_total["unfed"],
            "deadzone_reactions": len(deadzone),
        })
    return rows


def report(rows: list[dict]) -> None:
    n = len(rows)
    tot_r = sum(r["reactions"] for r in rows)
    tot_e = sum(r["flow_edges"] for r in rows)
    lost_b = sum(r["edges_lost_basal"] for r in rows)
    lost_u = sum(r["edges_lost_unfed"] for r in rows)
    dead = sum(r["deadzone_reactions"] for r in rows)

    print(f"{n} cascades   {tot_r} reactions   {tot_e} flow edges\n")
    print("flow edges that carry no requirement (blocking the source "
          "cannot affect the target)")
    print(f"  dropped by the basal/loop rule   {lost_b:6d}  {lost_b / tot_e:6.2%}")
    print(f"  dropped as unfed                 {lost_u:6d}  {lost_u / tot_e:6.2%}")
    print(f"  total                            {lost_b + lost_u:6d}  "
          f"{(lost_b + lost_u) / tot_e:6.2%}")
    print(f"\npropagation dead zones (no blockable need at all)")
    print(f"  reactions                        {dead:6d}  {dead / tot_r:6.2%}")
    affected = sum(1 for r in rows if r["deadzone_reactions"])
    print(f"  cascades with >=1                {affected:6d}  {affected / n:6.2%}")
    allgone = sum(1 for r in rows if r["deadzone_reactions"] == r["reactions"])
    print(f"  cascades entirely dead           {allgone:6d}  {allgone / n:6.2%}")

    print("\nworst cascades by lost flow edges")
    for r in sorted(rows, key=lambda r: -(r["edges_lost_basal"] + r["edges_lost_unfed"]))[:12]:
        lost = r["edges_lost_basal"] + r["edges_lost_unfed"]
        print(f"  {lost:5d}/{r['flow_edges']:5d} edges  dead {r['deadzone_reactions']:4d}"
              f"/{r['reactions']:4d}  {str(r['cascade'])[:44]}")

    print("\nworst cascades by dead-zone share (>= 20 reactions)")
    big = [r for r in rows if r["reactions"] >= 20]
    for r in sorted(big, key=lambda r: -r["deadzone_reactions"] / r["reactions"])[:12]:
        share = r["deadzone_reactions"] / r["reactions"]
        print(f"  {share:6.1%}  {r['deadzone_reactions']:4d}/{r['reactions']:4d}  "
              f"{str(r['cascade'])[:50]}")


def save(rows, path="results/requirement_gaps.csv") -> Path:
    out = Path(path)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out


if __name__ == "__main__":
    rows = sweep(pickle.load(open(CASCADES, "rb")))
    report(rows)
    print(f"\nwrote {save(rows)}")
