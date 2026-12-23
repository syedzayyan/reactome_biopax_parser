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


# What builds each file, for the message below. The disease overlay is a second
# pass and is NOT produced by the cascades parse, so pointing at that parse for a
# missing cascades_disease.pkl sends people in a circle; the HPA table is a
# subset keyed on the parsed genes, so it cannot be built before the parse.
_BUILDS = {
    DISEASE: "python -m reactome_graphs.disease_corpus",
    HPA: "scripts/download_data.sh hpa      # needs the parse first",
}
_PARSE = "python -m reactome_graphs.cascades data/biopax3 --out data/cascades"


def _exists(path: str | Path) -> Path:
    """The path, or a SystemExit naming the command that builds that file."""
    p = Path(path)
    if p.exists():
        return p
    build = next((c for f, c in _BUILDS.items() if Path(f).name == p.name), _PARSE)
    raise SystemExit(
        f"{p} not found. data/ is not in git, so a fresh clone has none of it.\n"
        f"\n"
        f"  copy it from a machine that has it:\n"
        f"    scripts/stage_data.sh user@host:/path/to/repo\n"
        f"\n"
        f"  or build it here:\n"
        f"    {build}")


def _load(path: str | Path):
    with open(_exists(path), "rb") as fh:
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

    # Go through the same missing-file message as the pickles. Without this the
    # table is opened straight by pandas, and an absent one surfaces as a bare
    # FileNotFoundError from inside read_csv with no indication of what builds it.
    _exists(path)
    expr = hpa_table(path)
    if n_lines is not None and len(expr.contexts) > n_lines:
        keep = set(sorted(expr.contexts)[:n_lines])
        expr.values = {k: v for k, v in expr.values.items() if k in keep}
    return expr


__all__ = ["CASCADES", "DISEASE", "HPA", "REACTION_GRAPH",
           "load_cascades", "load_disease", "load_expression"]
