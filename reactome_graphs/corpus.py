"""Loading the built corpus and its overlays.

The parse writes three pickles under ``data/cascades/``; everything
downstream reads them through here rather than opening paths of its own, so
there is one place where the layout is written down.

    cascades.pkl           593 cascades, no disease nodes
    cascades_disease.pkl   82 of those with ``overlay_disease`` applied
    reaction_graph.pkl     the merged, un-cascaded corpus

The two cascade files agree on their healthy reactions -- verified for all 82
overlaid cascades -- so a label measured on either lines up with the same
reaction order. That is what lets a gain-of-function scenario, which needs
``variant_of`` edges and so needs the overlay, be scored against the plain
graph's reactions.

    from reactome_graphs.corpus import load_cascades, load_disease, load_expression
    Cs = load_cascades()
    D = load_disease().get(Cs[0].graph["id"])        # None for most cascades
    expr = load_expression()                         # 1,206 HPA cell lines
"""

from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx

CASCADES = "data/cascades/cascades.pkl"
DISEASE = "data/cascades/cascades_disease.pkl"
REACTION_GRAPH = "data/cascades/reaction_graph.pkl"
HPA = "data/hpa/rna_celline_cascade_genes.tsv"


def _load(path: str | Path):
    p = Path(path)
    if not p.exists():
        raise SystemExit(
            f"{p} not found. data/ is not in git, so a fresh clone has none of it.\n"
            f"\n"
            f"  copy it from a machine that has it (28 MB, the usual case on a cluster):\n"
            f"    scripts/stage_data.sh user@host:/path/to/repo\n"
            f"\n"
            f"  or build it here, which needs data/biopax3 (2.1 GB):\n"
            f"    python -m reactome_graphs.cascades data/biopax3 --out data/cascades")
    with open(p, "rb") as fh:
        return pickle.load(fh)


def load_cascades(path: str = CASCADES) -> list[nx.MultiDiGraph]:
    """The cascades, in the order the parse wrote them."""
    return _load(path)


def load_disease(path: str = DISEASE) -> dict[str, nx.MultiDiGraph]:
    """``{pathway id: disease overlay}`` -- 82 of the 593 cascades carry one."""
    return {C.graph["id"]: C for C in _load(path)}


def load_expression(path: str = HPA, n_lines: int | None = None):
    """HPA cell lines as an ``Expression``.

    ``n_lines`` keeps only the first *n* by name, for smoke tests: the full
    table is 1,206 lines and a large cascade has nearly as many distinct
    absent-protein patterns, which is the expensive axis of any sweep over
    cell context.
    """
    from .context import hpa_table

    expr = hpa_table(path)
    if n_lines is not None and len(expr.contexts) > n_lines:
        keep = set(sorted(expr.contexts)[:n_lines])
        expr.values = {k: v for k, v in expr.values.items() if k in keep}
    return expr


__all__ = ["CASCADES", "DISEASE", "HPA", "REACTION_GRAPH",
           "load_cascades", "load_disease", "load_expression"]
