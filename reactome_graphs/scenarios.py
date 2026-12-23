"""The five perturbation classes, as keyword arguments to ``scenario``.

Two questions the simulator is for, expanded into five classes:

**A target is broken.**

``ko``       a gene knocked out: ``scenario(C, genes=[g])``. The broad,
             well-validated arm -- 261 of 261 curated loss-of-function
             checks pass and 80.5% change something downstream.
``gof``      a gain-of-function variant, which forces its normal reaction.
             Vacuous on its own: all 211 curated GoF reactions already fire
             in the wild type, so forcing changes nothing. It exists only as
             a *rescue* under a background knockout, which is why this class
             is **evaluation-only** and never trained on.

**A target interacts with something.**

``inhibit``  a drug, as a knockout of its whole target set (``drugs``,
             pAffinity >= 6, human). Deduplicated by target set, because two
             ligands hitting the same genes are one scenario to the
             propagator.
``agonise``  an activator at a target: the reactions it catalyses or
             regulates fire without upstream signal, and it fills the
             natural ligand's slot. Also vacuous alone (0 of 103 channel
             cases changed anything), so it too is paired with a background
             knockout.
``context``  a cell line, as the proteins absent in it. Deduplicated by
             absent-protein pattern -- 1,206 HPA lines collapse to far
             fewer distinct patterns per cascade.

``context`` is really a multiplier on the other four rather than a sibling:
417 of 593 cascades vary by line. It is kept as its own class so the
"given this cell line and this target" question can be asked with one
perturbation at a time first.

The rescue classes need *breakers* -- background knockouts that cost the
wild type something. ``breakers`` finds them from a knockout sweep, so
``ko`` is generated first and reused rather than recomputed.
"""

from __future__ import annotations

import collections
import dataclasses
import random
import typing

import networkx as nx

from .propagate import ABSENT, BLOCKED, CUT, FIRES, _healthy, context_absent, scenario, variant_genes

KINDS = ("ko", "gof", "inhibit", "agonise", "context")
STATES = (FIRES, ABSENT, BLOCKED, CUT)
#: evaluation-only classes -- too few instances, or curated labels we hold back
EVAL_ONLY = ("gof",)


@dataclasses.dataclass(frozen=True)
class Spec:
    """One perturbation: ``kind``, a name, and ``scenario`` keyword arguments.

    ``on_disease`` marks a spec that needs the disease overlay
    (``cascades_disease.pkl``) because it reads ``variant_of`` edges. The two
    graphs agree on their healthy reactions -- verified for all 82 overlaid
    cascades -- so labels from either line up with the same reaction order.
    """

    kind: str
    name: str
    kwargs: dict
    on_disease: bool = False

    def run(self, C: nx.MultiDiGraph, disease: nx.MultiDiGraph | None = None) -> dict:
        if self.on_disease:
            if disease is None:
                raise ValueError(f"{self.name} needs the disease overlay; none given")
            return scenario(disease, **self.kwargs)
        return scenario(C, **self.kwargs)


def cascade_genes(C: nx.MultiDiGraph) -> list[str]:
    """Gene symbols of the healthy protein nodes, sorted."""
    H = _healthy(C)
    return sorted({d["gene"] for _, d in H.nodes(data=True) if d.get("gene")})


def reactions(C: nx.MultiDiGraph) -> list:
    """Healthy reaction nodes in a stable order (step, then id)."""
    H = _healthy(C)
    rs = [n for n, d in H.nodes(data=True) if d.get("kind") == "reaction"]
    return sorted(rs, key=lambda r: (C.nodes[r].get("step", 0), str(r)))


def wild_type(C: nx.MultiDiGraph) -> dict[str, str]:
    """The unperturbed status map: the reference every label is scored against."""
    return scenario(C)["status"]


def ko_specs(C: nx.MultiDiGraph) -> list[Spec]:
    """One single-gene knockout per gene in the cascade."""
    return [Spec("ko", f"ko:{g}", {"genes": [g]}) for g in cascade_genes(C)]


def breakers(C: nx.MultiDiGraph, wt: dict | None = None,
             specs: typing.Iterable[Spec] | None = None) -> list[str]:
    """Genes whose knockout costs the wild type at least one firing reaction.

    A rescue is only informative against a background that broke something,
    so these are the backgrounds the ``gof`` and ``agonise`` classes use.
    """
    wt = wild_type(C) if wt is None else wt
    base = sum(v == FIRES for v in wt.values())
    out = []
    for sp in ko_specs(C) if specs is None else specs:
        if sp.kind != "ko":
            continue
        if sp.run(C)["counts"][FIRES] < base:
            out.append(sp.kwargs["genes"][0])
    return out


def gof_genes(C: nx.MultiDiGraph) -> list[str]:
    """Genes carrying a gain-of-function disease reaction (``overlay_disease``)."""
    out: set[str] = set()
    for d_r, _, k, e in C.edges(keys=True, data=True):
        if k == "variant_of" and e.get("effect") == "gain_of_function" and not e.get("failed"):
            out |= variant_genes(C, d_r)
    return sorted(out)


def gof_specs(D: nx.MultiDiGraph, backgrounds: typing.Sequence[str],
              n_background: int = 8, seed: int = 0) -> list[Spec]:
    """Gain-of-function rescues: a GoF variant under each background knockout.

    ``D`` is the disease overlay of the cascade. Evaluation-only. The variant
    alone is included first so its vacuity shows up in the output rather than
    being assumed -- all 211 curated GoF reactions already fire in the wild
    type, so only the rescues can carry signal.
    """
    genes = gof_genes(D)
    if not genes:
        return []
    rng = random.Random(seed)
    bg = sorted(backgrounds)
    bg = rng.sample(bg, n_background) if len(bg) > n_background else bg
    out = [Spec("gof", f"gof:{g}", {"variants": [g]}, True) for g in genes]
    for g in genes:
        for b in bg:
            if b == g:
                continue
            out.append(Spec("gof", f"gof:{g}|ko:{b}", {"genes": [b], "variants": [g]}, True))
    return out


def _target_sets(drugs: list[dict], genes: set[str]) -> dict[frozenset, str]:
    """{target set: a representative drug name}, restricted to cascade genes."""
    out: dict[frozenset, str] = {}
    for dr in drugs:
        ts = frozenset(t for t in dr["targets"] if t in genes)
        if ts:
            out.setdefault(ts, dr["name"])
    return out


def inhibit_specs(C: nx.MultiDiGraph, gtopdb: str = "data/gtopdb",
                  min_affinity: float = 6.0) -> list[Spec]:
    """One knockout per distinct inhibitor target set."""
    from .drugs import load_inhibitors

    genes = set(cascade_genes(C))
    sets = _target_sets(load_inhibitors(C, gtopdb, min_affinity), genes)
    return [Spec("inhibit", f"inhibit:{name}", {"genes": sorted(ts)})
            for ts, name in sorted(sets.items(), key=lambda kv: sorted(kv[0]))]


def agonise_specs(C: nx.MultiDiGraph, backgrounds: typing.Sequence[str],
                  gtopdb: str = "data/gtopdb", min_affinity: float = 6.0,
                  n_background: int = 8, seed: int = 0) -> list[Spec]:
    """Activator at each druggable target, alone and under background knockouts."""
    from .drugs import load_activators

    genes = set(cascade_genes(C))
    targets = sorted({t for dr in load_activators(C, gtopdb, min_affinity)
                      for t in dr["targets"] if t in genes})
    if not targets:
        return []
    rng = random.Random(seed + 1)
    bg = sorted(backgrounds)
    bg = rng.sample(bg, n_background) if len(bg) > n_background else bg
    out = [Spec("agonise", f"agonise:{t}", {"agonise": [t]}) for t in targets]
    for t in targets:
        for b in bg:
            if b == t:
                continue
            out.append(Spec("agonise", f"agonise:{t}|ko:{b}", {"genes": [b], "agonise": [t]}))
    return out


def context_specs(C: nx.MultiDiGraph, expression, supplied: typing.Iterable[str] | None = None,
                  applied: bool = False) -> tuple[list[Spec], dict[str, list[str]]]:
    """One scenario per distinct absent-protein pattern over the lines.

    Returns the specs and ``{representative line: every line with that
    pattern}``. ``CellContext.apply`` must have annotated ``C`` already --
    ``scenario(context=...)`` is a silent no-op otherwise, which is how an
    earlier validation run produced identical correlations across five
    cell lines. Pass ``applied=True`` if it has been; by default this
    function applies it.
    """
    from .context import CellContext

    if not applied:
        CellContext(expression, supplied=supplied or ()).apply(C)
    H = _healthy(C)
    leaf = {n for n, d in H.nodes(data=True) if d.get("entity_type") == "protein"}
    pattern: dict[frozenset, list[str]] = {}
    for ctx in expression.contexts:
        pattern.setdefault(frozenset(context_absent(C, ctx) & leaf), []).append(ctx)
    lines = {v[0]: v for v in pattern.values()}
    specs = [Spec("context", f"context:{ln}", {"context": ln}) for ln in sorted(lines)]
    return specs, lines


def build(C: nx.MultiDiGraph, kinds: typing.Collection[str] = KINDS, expression=None,
          supplied: typing.Iterable[str] | None = None, gtopdb: str = "data/gtopdb",
          min_affinity: float = 6.0, n_background: int = 8, seed: int = 0,
          max_per_kind: int | None = None, disease: nx.MultiDiGraph | None = None) -> list[Spec]:
    """Every requested class for one cascade, knockouts first.

    ``disease`` is this cascade's disease overlay, needed for the ``gof``
    class and ignored otherwise; without it ``gof`` yields nothing.
    ``max_per_kind`` subsamples deterministically -- for smoke tests, not for
    a reported run.
    """
    kos = ko_specs(C) if {"ko", "gof", "agonise"} & set(kinds) else []
    out: list[Spec] = []
    if "ko" in kinds:
        out += kos
    bg: list[str] = []
    if {"gof", "agonise"} & set(kinds):
        bg = breakers(C, specs=kos)
    if "gof" in kinds and disease is not None:
        out += gof_specs(disease, bg, n_background, seed)
    if "inhibit" in kinds:
        out += inhibit_specs(C, gtopdb, min_affinity)
    if "agonise" in kinds:
        out += agonise_specs(C, bg, gtopdb, min_affinity, n_background, seed)
    if "context" in kinds and expression is not None:
        out += context_specs(C, expression, supplied)[0]
    if max_per_kind is not None:
        rng = random.Random(seed + 2)
        by: dict[str, list[Spec]] = collections.defaultdict(list)
        for sp in out:
            by[sp.kind].append(sp)
        out = [sp for k in KINDS if k in by
               for sp in (by[k] if len(by[k]) <= max_per_kind else rng.sample(by[k], max_per_kind))]
    return out


__all__ = ["EVAL_ONLY", "KINDS", "STATES", "Spec", "agonise_specs", "breakers", "build",
           "cascade_genes", "context_specs", "gof_genes", "gof_specs", "inhibit_specs",
           "ko_specs", "reactions", "wild_type"]
