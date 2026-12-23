"""
Cell context: which parts of a pathway a cell line or cell type can run,
from expression data, as an overlay on the reaction graph.

A protein whose gene is not expressed in a context is absent there. Absence
then follows the reaction graph's logic, with no simulation:

    leaf protein   absent if its gene is below the threshold (unmeasured
                   genes count as present and are flagged; extracellular
                   proteins count as supplied from outside by default)
    set (OR)       absent if every member is absent
    complex (AND)  absent if any component is absent
    reaction       not possible if any input or the catalyst is absent

This is composition only: it says what a cell *has*, not what it will make
(a reaction whose inputs are present can still never fire if they are
never produced upstream).

Expression sources share one interface (``Expression``):

    hpa_table(...)        Human Protein Atlas TSVs: cell lines
                          (rna_celline.tsv, "Cell line") or single cell
                          types (rna_single_cell_type.tsv, "Cell type");
                          present if nTPM >= threshold (default 1)
    tabula_sapiens(...)   Tabula Sapiens (or any) .h5ad: pseudobulk per
                          cell type (optionally per tissue); present if the
                          gene is detected in >= min_fraction of the cells.
                          Single-cell dropout makes zero counts weak
                          evidence of absence, so this threshold is the
                          sensitivity knob, especially for low-abundance
                          kinases and transcription factors.

    from reactome_graphs.context import CellContext, hpa_table
    R = ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_reaction_graph("R-HSA-162582.xml")
    expr = hpa_table("data/hpa/rna_celline.tsv", contexts=["K-562", "A-431"])
    CellContext(expr).apply(R)          # node attrs present / expression, per context
    k562 = context_subgraph(R, "K-562")  # what K-562 has

Genes are matched by symbol (``gene`` on protein nodes, from Reactome's
ProteinReference names).
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import networkx as nx

REQUIRED_EDGES = frozenset({"input", "catalyst", "component", "member"})


# what an antigen-presenting cell brings to a T cell: MHC class I / II
MHC_PARTNER = ("HLA-A", "HLA-B", "HLA-C", "HLA-D*", "B2M", "CD74")


@dataclass
class Expression:
    """{context: {gene symbol: value}} plus the rule for "expressed".

    ``extra`` holds other per-gene measures (e.g. mean expression next to
    the fraction of cells), keyed like ``values``."""

    values: dict[str, dict[str, float]]
    threshold: float
    measure: str
    source: str = ""
    extra: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)

    @property
    def contexts(self) -> list[str]:
        return sorted(self.values)

    def value(self, context: str, gene: str | None) -> float | None:
        return self.values[context].get(gene) if gene else None

    def expressed(self, context: str, gene: str | None) -> bool | None:
        """True / False, or None when the gene isn't measured."""
        v = self.value(context, gene)
        return None if v is None else v >= self.threshold


def hpa_table(path: str | Path, contexts: Iterable[str] | None = None, threshold: float = 1.0,
              context_column: str | None = None, value_column: str = "nTPM") -> Expression:
    """Human Protein Atlas RNA table (rna_celline.tsv, rna_single_cell_type.tsv,
    rna_tissue_consensus.tsv, ...): columns ``Gene name``, a context column
    (detected: ``Cell line`` / ``Cell type`` / ``Tissue``) and ``nTPM``."""
    import pandas as pd

    head = pd.read_csv(path, sep="\t", nrows=0).columns
    col = context_column or next(c for c in ("Cell line", "Cell type", "Tissue") if c in head)
    df = pd.read_csv(path, sep="\t", usecols=["Gene name", col, value_column])
    if contexts is not None:
        df = df[df[col].isin(set(contexts))]
    values: dict = collections.defaultdict(dict)
    for ctx, gene, v in zip(df[col], df["Gene name"], df[value_column]):
        # a symbol shared by two Ensembl genes: keep the higher value
        values[ctx][gene] = max(v, values[ctx].get(gene, v))
    return Expression(dict(values), threshold, value_column, source=f"HPA {Path(path).name}")


def pseudobulk(adata, groupby: str | list[str], symbol_column: str | None = "feature_name",
               genes: Iterable[str] | None = None, obs_filter: dict | None = None,
               layer: str | None = None, chunk: int = 20_000):
    """Per-group fraction of cells with nonzero counts and mean expression.

    ``adata`` is an AnnData (backed mode is fine; rows are read in chunks).
    ``groupby`` is one obs column or several (joined with " | ").
    ``symbol_column`` names the var column with gene symbols (CELLxGENE:
    ``feature_name``); None uses var names. ``genes`` limits the columns.
    ``obs_filter`` keeps cells whose obs columns match ({"tissue": "blood"}
    or {"tissue": ["blood", "spleen"]}).

    Returns (fraction, mean, n_cells): two {group: {gene: value}} dicts and
    {group: cell count}."""
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp

    cols = [groupby] if isinstance(groupby, str) else list(groupby)
    obs = adata.obs
    keep = np.ones(adata.n_obs, dtype=bool)
    for k, v in (obs_filter or {}).items():
        keep &= obs[k].isin([v] if isinstance(v, str) else list(v)).to_numpy()
    labels = obs[cols].astype(str).agg(" | ".join, axis=1).to_numpy()
    cats = pd.Categorical(labels[keep])
    codes = np.full(adata.n_obs, -1)
    codes[keep] = cats.codes
    symbols = (adata.var[symbol_column] if symbol_column else adata.var_names).astype(str).to_numpy()
    if genes is not None:
        want = set(genes)
        col_idx = np.flatnonzero([s in want for s in symbols])
    else:
        col_idx = np.arange(adata.n_vars)
    k = len(cats.categories)
    nonzero = np.zeros((k, len(col_idx)))
    total = np.zeros((k, len(col_idx)))
    n = np.zeros(k)
    for i in range(0, adata.n_obs, chunk):
        c = codes[i:i + chunk]
        rows = np.flatnonzero(c >= 0)
        if not len(rows):
            continue
        X = adata.layers[layer][i:i + chunk] if layer else adata.X[i:i + chunk]
        X = sp.csr_matrix(X)[rows][:, col_idx]
        onehot = sp.csr_matrix((np.ones(len(rows)), (c[rows], np.arange(len(rows)))), shape=(k, len(rows)))
        nonzero += (onehot @ (X > 0).astype(np.float64)).toarray()
        total += (onehot @ X).toarray()
        n += np.bincount(c[rows], minlength=k)
    frac, mean = {}, {}
    syms = symbols[col_idx]
    for g, name in enumerate(cats.categories):
        if n[g] == 0:
            continue
        f, m = nonzero[g] / n[g], total[g] / n[g]
        frac[name] = {s: float(v) for s, v in zip(syms, f)}
        mean[name] = {s: float(v) for s, v in zip(syms, m)}
    return frac, mean, {name: int(n[g]) for g, name in enumerate(cats.categories) if n[g]}


def tabula_sapiens(h5ad, groupby: str | list[str] = "cell_type", min_fraction: float = 0.1,
                   genes: Iterable[str] | None = None, obs_filter: dict | None = None,
                   symbol_column: str | None = "feature_name", layer: str | None = None,
                   min_cells: int = 20) -> Expression:
    """Expression per Tabula Sapiens cell type from an .h5ad (path or
    AnnData). Defaults follow the CELLxGENE release (obs ``cell_type`` /
    ``tissue``, var ``feature_name``); pass ``groupby=["tissue",
    "cell_type"]`` for tissue-specific cell types. Groups with fewer than
    ``min_cells`` cells are dropped. Present = detected in >=
    ``min_fraction`` of cells; the mean is kept in ``extra["mean"]``."""
    if isinstance(h5ad, (str, Path)):
        import anndata

        adata = anndata.read_h5ad(h5ad, backed="r")
        source = f"Tabula Sapiens {Path(h5ad).name}"
    else:
        adata, source = h5ad, "AnnData"
    frac, mean, n = pseudobulk(adata, groupby, symbol_column=symbol_column, genes=genes,
                               obs_filter=obs_filter, layer=layer)
    keep = {g for g, c in n.items() if c >= min_cells}
    return Expression({g: frac[g] for g in keep}, min_fraction, "fraction_expressing", source=source,
                      extra={"mean": {g: mean[g] for g in keep}, "n_cells": {g: {"": n[g]} for g in keep}})


# ── overlay ──────────────────────────────────────────────────────────────


class CellContext:
    """Annotate a reaction graph (``parse_biopax_into_reaction_graph``) with
    what each context has. Per node, for each context:

        present[context]      bool (reactions: possible)
        expression[context]   value, on measured protein nodes
        unmeasured            True on protein nodes whose gene isn't in the table

    Proteins in ``external`` compartments (default: extracellular region)
    always count as present: ligands and serum proteins are usually supplied
    by other cells or the medium, not made by the cell itself. Pass
    ``external=()`` to require them too.

    ``supplied``: genes another cell brings that sit on a membrane, so the
    compartment rule misses them; a name ending in ``*`` is a prefix. The
    TCR is curated bound to antigen-bearing MHC class II, which is on the
    antigen-presenting cell: for a T cell pass ``supplied=MHC_PARTNER``.
    """

    def __init__(self, expression: Expression, contexts: Iterable[str] | None = None,
                 external: Iterable[str] = ("extracellular region",), supplied: Iterable[str] = ()):
        self.expr = expression
        self.external = frozenset(external)
        supplied = list(supplied)
        self._supplied = frozenset(g for g in supplied if not g.endswith("*"))
        self._prefixes = tuple(g[:-1] for g in supplied if g.endswith("*"))
        self.contexts = list(contexts) if contexts is not None else expression.contexts
        missing = set(self.contexts) - set(expression.values)
        if missing:
            raise KeyError(f"contexts not in the expression table: {sorted(missing)[:5]}")

    def is_supplied(self, gene: str) -> bool:
        return gene in self._supplied or gene.startswith(self._prefixes) if self._prefixes else gene in self._supplied

    def apply(self, G: nx.MultiDiGraph) -> dict[str, dict]:
        """Annotate ``G`` in place; returns per-context counts."""
        need = required_parts(G)
        summary = {}
        for ctx in self.contexts:
            def leaf(n, d) -> bool:
                if (d.get("entity_type") == "protein" and d.get("gene") and d.get("location") not in self.external
                        and not self.is_supplied(d["gene"])):
                    return self.expr.expressed(ctx, d["gene"]) is not False
                return True

            pres = presence(G, leaf, need)
            for n, d in G.nodes(data=True):
                d.setdefault("present", {})[ctx] = pres[n]
                if d.get("entity_type") == "protein" and d.get("gene") and not need[n]:
                    value = self.expr.value(ctx, d["gene"])
                    if value is None:
                        d["unmeasured"] = True
                    else:
                        d.setdefault("expression", {})[ctx] = value
            leaves = [d for _, d in G.nodes(data=True)
                      if d.get("entity_type") == "protein" and d.get("gene") and "expression" in d]
            reactions = [d for _, d in G.nodes(data=True) if d["kind"] == "reaction"]
            summary[ctx] = {
                "proteins_measured": len(leaves),
                "proteins_absent": sum(not d["present"][ctx] for d in leaves),
                "sets_shrunk": sum(
                    1 for n, d in G.nodes(data=True)
                    if d.get("logic") == "OR" and d["present"][ctx]
                    and any(not G.nodes[u]["present"][ctx] for u in need[n])),
                "entities_absent": sum(not d["present"][ctx] for _, d in G.nodes(data=True) if d["kind"] == "entity"),
                "reactions_possible": sum(d["present"][ctx] for d in reactions),
                "reactions": len(reactions),
            }
        return summary


def required_parts(G: nx.MultiDiGraph) -> dict:
    """{node: [what it needs]}: inputs and catalyst of a reaction, components
    of a complex, members of a set."""
    need: dict = collections.defaultdict(list)
    for u, v, k in G.edges(keys=True):
        if k in REQUIRED_EDGES:
            need[v].append(u)
    return need


def presence(G: nx.MultiDiGraph, leaf, need: dict | None = None) -> dict:
    """{node: present} from ``leaf(node, attrs) -> bool`` on nodes that need
    nothing, through the graph's logic: a set (OR) needs one member, a
    complex or reaction (AND) all its parts."""
    need = required_parts(G) if need is None else need
    memo: dict = {}

    def present(n) -> bool:
        if n in memo:
            return memo[n]
        memo[n] = True                              # cycle guard
        d = G.nodes[n]
        if need.get(n):
            parts = [present(u) for u in need[n]]
            v = any(parts) if d.get("logic") == "OR" else all(parts)
        else:
            v = bool(leaf(n, d))
        memo[n] = v
        return v

    return {n: present(n) for n in G}


def context_subgraph(G: nx.MultiDiGraph, context: str) -> nx.MultiDiGraph:
    """View of ``G`` without the nodes absent (or reactions impossible) in
    ``context`` (run ``CellContext.apply`` first)."""
    return nx.subgraph_view(G, filter_node=lambda n: G.nodes[n].get("present", {}).get(context, True))


__all__ = ["Expression", "hpa_table", "pseudobulk", "tabula_sapiens", "CellContext", "context_subgraph", "required_parts", "presence", "MHC_PARTNER"]
