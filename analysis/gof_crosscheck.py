"""Is the inferred gain-of-function label right?

The disease overlay does not read a GoF annotation -- Reactome has none. It
infers one (`disease_reaction_graph.py`):

    effect = LOF if failed else GOF if involves_variant else None

so "gain of function" means *a disease reaction carrying a variant that still
produces output*. That is a plausible proxy and an unvalidated one, resting on
~17 genes. This checks it against the external direction labels collected by
`results.mechanism_sources` (G2P, UniProt, IntOGen, Badonyi), which know
nothing about Reactome.

Three outcomes per gene, and all three are informative:

    confirmed    an independent source also calls it GoF
    contradicted independent sources call it LoF or DN, and never GoF
    unlabelled   no external source has an opinion

A high contradiction rate would mean the inference is picking up something
other than activation -- most likely a disease reaction that is simply not a
FailedReaction for curation reasons rather than biological ones.

    PYTHONPATH=. uv run --no-sync python -m analysis.gof_crosscheck
"""

from __future__ import annotations

import collections
import csv
import pickle
from pathlib import Path

CASCADES = "data/cascades/cascades_disease.pkl"
LABELS = "results/mechanism_sources.csv"
GOF, LOF = "gain_of_function", "loss_of_function"


def variant_genes(C, reaction) -> set[str]:
    """Genes of the variant entities feeding ``reaction``, walking down
    through complexes and sets (a mutant is usually a subunit, not a direct
    input)."""
    seen, genes = set(), set()
    stack = [s for s, _, _ in C.in_edges(reaction, data=True)]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        d = C.nodes[n]
        if d.get("variants") and d.get("gene"):
            genes.add(d["gene"])
        stack += [s for s, _, ed in C.in_edges(n, data=True)
                  if ed["type"] in ("component", "member")]
    return genes


def inferred(path: str = CASCADES) -> dict[str, dict]:
    """``{gene: {"gof": n reactions, "lof": n, "cascades": {...}}}``."""
    out: dict[str, dict] = collections.defaultdict(
        lambda: {"gof": 0, "lof": 0, "cascades": set()})
    for C in pickle.load(open(path, "rb")):
        for n, d in C.nodes(data=True):
            if d.get("kind") != "reaction" or not d.get("effect"):
                continue
            key = "gof" if d["effect"] == GOF else "lof"
            for g in variant_genes(C, n):
                out[g][key] += 1
                out[g]["cascades"].add(C.graph.get("name", ""))
    return dict(out)


def external(path: str = LABELS) -> dict[str, set[str]]:
    """``{gene: {directions}}`` pooled over every external source."""
    out: dict[str, set[str]] = collections.defaultdict(set)
    for r in csv.DictReader(open(path)):
        for col in ("prior", "intogen", "badonyi"):
            out[r["gene"]] |= set(r[col].split("|")) if r[col] else set()
    return {g: d for g, d in out.items() if d}


def report(write: str = "results/gof_crosscheck.csv") -> dict:
    inf, ext = inferred(), external()
    gof_genes = {g: v for g, v in inf.items() if v["gof"]}
    lof_genes = {g: v for g, v in inf.items() if v["lof"] and not v["gof"]}

    print(f"genes with >=1 inferred-GoF reaction: {len(gof_genes)}")
    print(f"genes with only inferred-LoF reactions: {len(lof_genes)}\n")

    rows, tally = [], collections.Counter()
    for g, v in sorted(gof_genes.items(), key=lambda kv: -kv[1]["gof"]):
        d = ext.get(g, set())
        if not d:
            verdict = "unlabelled"
        elif "GoF" in d:
            verdict = "confirmed"
        else:
            verdict = "contradicted"
        tally[verdict] += 1
        rows.append({"gene": g, "gof_reactions": v["gof"], "lof_reactions": v["lof"],
                     "external": "|".join(sorted(d)), "verdict": verdict,
                     "cascades": sorted(v["cascades"])})
        print(f"  {g:8s} {v['gof']:3d} GoF rx  external "
              f"{('|'.join(sorted(d)) or '-'):12s} {verdict}")

    n = len(gof_genes)
    print(f"\nof {n} inferred-GoF genes: "
          + ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in tally.most_common()))
    labelled = n - tally["unlabelled"]
    if labelled:
        print(f"of the {labelled} with any external opinion, "
              f"{tally['confirmed']} ({tally['confirmed'] / labelled:.0%}) are confirmed")

    # "Confirmed" is weak where a source also calls the gene LoF: FGFR3 and
    # KIT genuinely have both GoF and LoF variants in different diseases, so
    # a gene-level label cannot settle whether THIS reaction's variant
    # activates. Count how many are unambiguous.
    strict = [r["gene"] for r in rows
              if r["verdict"] == "confirmed" and "LoF" not in r["external"]]
    print(f"  of those, unambiguous (no LoF label anywhere): {len(strict)} "
          f"-- {', '.join(strict)}")
    print("  the rest are genes with both directions in the literature, so the "
          "check\n  supports the gene-level call, not the per-reaction one")

    # The same test on the LoF side, as a control: if the external labels
    # agree with Reactome's curated LoF at a similar rate, the GoF number
    # means what it looks like. If they agree far better, the GoF inference
    # is the weak link rather than the label sources.
    ctrl = collections.Counter()
    for g, v in lof_genes.items():
        d = ext.get(g, set())
        ctrl["unlabelled" if not d else
             "confirmed" if "LoF" in d else "contradicted"] += 1
    m = len(lof_genes)
    print(f"\ncontrol -- curated LoF genes ({m}): "
          + ", ".join(f"{k} {v} ({v / m:.0%})" for k, v in ctrl.most_common()))
    lab = m - ctrl["unlabelled"]
    if lab:
        print(f"of the {lab} with any external opinion, "
              f"{ctrl['confirmed']} ({ctrl['confirmed'] / lab:.0%}) are confirmed")

    if write:
        out = Path(write)
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["gene", "gof_reactions", "lof_reactions", "external",
                        "verdict", "cascades"])
            for r in rows:
                w.writerow([r["gene"], r["gof_reactions"], r["lof_reactions"],
                            r["external"], r["verdict"], "|".join(r["cascades"])])
        print(f"\nwrote {out}")
    return {"rows": rows, "tally": tally, "control": ctrl}


if __name__ == "__main__":
    report()
