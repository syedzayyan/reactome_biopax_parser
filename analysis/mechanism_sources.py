"""Do IntOGen and Badonyi supply the GoF labels G2P could not?

`results.mechanism_coverage` measured the first two sources and found LoF
at 17.6% of cascade proteins but GoF at only 1.6%, because G2P's panels
are developmental-disorder weighted. This probe adds the two free sources
that should carry activating mechanisms:

  IntOGen   data/intogen/Compendium_Cancer_Genes.tsv   release 20240920, CC0
            `ROLE` is a consensus mode of action per (gene, cohort) from
            IntOGen's methods plus literature: Act / LoF / ambiguous. One
            row per cohort the gene was called a driver in, so rows must
            be collapsed to a gene; a gene called Act in one tumour type
            and LoF in another is a conflict, not a merge.

  Badonyi   data/badonyi/journal.pone.0307312.s003.csv.gz
            Literature-reported GENE-LEVEL mechanism annotations behind
            Badonyi & Marsh (PLOS ONE 2024, doi 10.1371/journal.pone.0307312),
            redistributed with their 2025 Nat Commun paper (OSF ah2uc).
            One row per (gene, mechanism, PMID) with the quoted sentence;
            classes lof / gof / dn. Curation, not prediction, and not
            cancer-restricted -- the complement to IntOGen.

Reported per source and pooled, since the decision this feeds is whether
direction can be a trained output or only an evaluation set.

    PYTHONPATH=. uv run --no-sync python -m analysis.mechanism_sources
"""

from __future__ import annotations

import collections
import csv
import gzip
import io
from pathlib import Path

from analysis.mechanism_coverage import cascade_genes, g2p_labels, uniprot_labels

INTOGEN = "data/intogen/Compendium_Cancer_Genes.tsv"
BADONYI = "data/badonyi/journal.pone.0307312.s003.csv.gz"

# Both vocabularies -> the direction vocabulary of results.mechanism_coverage,
# so every source can be compared and pooled on equal terms.
ROLE_DIRECTION = {"Act": "GoF", "LoF": "LoF", "ambiguous": None, "amb": None}
CLASS_DIRECTION = {"gof": "GoF", "lof": "LoF", "dn": "DN"}


def intogen_labels(path: str = INTOGEN) -> tuple[dict[str, set[str]], dict[str, dict]]:
    """``{gene: {directions}}`` plus per-gene evidence (cohorts, roles, types)."""
    directions: dict[str, set[str]] = collections.defaultdict(set)
    evidence: dict[str, dict] = collections.defaultdict(
        lambda: {"cohorts": set(), "roles": collections.Counter(),
                 "cancer_types": set()})
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            gene, role = row["SYMBOL"], row["ROLE"].strip()
            if not gene:
                continue
            ev = evidence[gene]
            ev["cohorts"].add(row["COHORT"])
            ev["cancer_types"].add(row["CANCER_TYPE"])
            ev["roles"][role] += 1
            if (d := ROLE_DIRECTION.get(role)):
                directions[gene].add(d)
    return dict(directions), dict(evidence)


def badonyi_labels(path: str = BADONYI) -> tuple[dict[str, set[str]], dict[str, dict]]:
    """``{gene: {directions}}`` plus the PMIDs backing each direction."""
    directions: dict[str, set[str]] = collections.defaultdict(set)
    evidence: dict[str, dict] = collections.defaultdict(
        lambda: {"pmids": set(), "classes": collections.Counter()})
    with gzip.open(path, "rb") as fh:
        # A few evidence sentences carry non-UTF-8 smart quotes; only the
        # gene and class columns are read, so replacing them is harmless.
        text = fh.read().decode("utf-8", errors="replace")
    for row in csv.DictReader(io.StringIO(text)):
        gene, cls = row["gene"].strip(), row["class"].strip().lower()
        if not gene:
            continue
        ev = evidence[gene]
        ev["classes"][cls] += 1
        if row.get("pmid"):
            ev["pmids"].add(row["pmid"])
        if (d := CLASS_DIRECTION.get(cls)):
            directions[gene].add(d)
    return dict(directions), dict(evidence)


def _pct(n: int, total: int) -> str:
    return f"{n:5d}  {n / total:6.1%}" if total else f"{n:5d}       -"


def _single(directions: dict[str, set[str]], keep: set[str]) -> dict[str, str]:
    """Genes with exactly one direction. A gene labelled both ways cannot
    serve as supervision, so the unconflicted count is the usable one."""
    return {g: next(iter(d)) for g, d in directions.items()
            if g in keep and len(d) == 1}


def report() -> dict:
    per_cascade, accession = cascade_genes()
    genes = set().union(*per_cascade.values())
    intogen, intogen_ev = intogen_labels()
    badonyi, badonyi_ev = badonyi_labels()
    g2p, up = g2p_labels(), uniprot_labels()

    prior: dict[str, set[str]] = collections.defaultdict(set)
    for src in (g2p, up):
        for gene in genes & src.keys():
            prior[gene] |= src[gene]
    prior = dict(prior)

    print(f"IntOGen  {len(intogen_ev)} genes, {len(intogen)} directional, "
          f"{sum(1 for d in intogen.values() if len(d) > 1)} conflicting across cohorts")
    print(f"Badonyi  {len(badonyi_ev)} genes, {len(badonyi)} directional, "
          f"{sum(1 for d in badonyi.values() if len(d) > 1)} with several mechanisms, "
          f"{len({p for e in badonyi_ev.values() for p in e['pmids']})} distinct PMIDs")
    print(f"\ncascades {len(per_cascade)}   distinct cascade proteins {len(genes)}\n")

    sources = {"G2P + UniProt (prior)": prior, "IntOGen": intogen,
               "Badonyi (curated)": badonyi}
    clean = {name: _single(src, genes) for name, src in sources.items()}

    print("coverage of the cascade gene set (genes with >=1 direction)")
    for name, src in sources.items():
        print(f"  {name:22s} {_pct(len(genes & src.keys()), len(genes))}")
        by = collections.Counter(d for g in genes & src.keys() for d in src[g])
        for direction in ("GoF", "LoF", "DN"):
            if by[direction]:
                print(f"    {direction:20s} {_pct(by[direction], len(genes))}")
        print(f"    {'one direction only':20s} {_pct(len(clean[name]), len(genes))}")

    # The question is whether a source ADDS GoF: a gene the prior already
    # calls GoF is no gain. Only unconflicted labels count as usable.
    gof = {name: {g for g, d in c.items() if d == "GoF"} for name, c in clean.items()}
    base = gof["G2P + UniProt (prior)"]
    print("\nunconflicted GoF, before and after each source")
    print(f"  {'prior':22s} {_pct(len(base), len(genes))}")
    running = set(base)
    for name in ("IntOGen", "Badonyi (curated)"):
        print(f"  {name:22s} {_pct(len(gof[name]), len(genes))}"
              f"   new {len(gof[name] - running):4d}")
        running |= gof[name]
    print(f"  {'pooled':22s} {_pct(len(running), len(genes))}")
    pooled_lof = set()
    for c in clean.values():
        pooled_lof |= {g for g, d in c.items() if d == "LoF"}
    print(f"  pooled LoF:GoF ratio   {len(pooled_lof) / max(len(running), 1):.1f}:1")

    print("\npairwise agreement on cascade genes both sources call one direction")
    names = list(clean)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = clean[a].keys() & clean[b].keys()
            same = sum(1 for g in both if clean[a][g] == clean[b][g])
            print(f"  {a.split(' (')[0]:14s} vs {b.split(' (')[0]:14s} "
                  f"n={len(both):4d}  same {_pct(same, len(both))}")

    print("\nunconflicted GoF proteins per cascade (pooled)")
    counts = {name: len(g & running) for name, g in per_cascade.items()}
    hist = collections.Counter(
        0 if n == 0 else 1 if n < 3 else 2 if n < 10 else 3 for n in counts.values())
    for key, label in enumerate(("none", "1-2", "3-9", "10+")):
        print(f"  {label:22s} {_pct(hist[key], len(counts))}")
    print("\nrichest cascades by pooled GoF")
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1])[:12]:
        new = len(per_cascade[name] & (running - base))
        print(f"  {n:4d} GoF ({new:3d} new)  {name[:62]}")

    return {"genes": genes, "per_cascade": per_cascade, "accession": accession,
            "sources": sources, "clean": clean, "pooled_gof": running,
            "intogen_ev": intogen_ev, "badonyi_ev": badonyi_ev,
            "prior": prior}


def save(result: dict, path: str = "results/mechanism_sources.csv") -> Path:
    """One row per cascade protein any source gives a direction for."""
    out = Path(path)
    labelled = set().union(*(c.keys() for c in result["clean"].values()))
    conflicted = {g for src in result["sources"].values()
                  for g, d in src.items() if len(d) > 1}
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gene", "uniprot", "prior", "intogen", "badonyi",
                    "pooled_gof", "conflicted", "intogen_cohorts",
                    "badonyi_pmids", "cascades"])
        for gene in sorted(labelled | (result["genes"] & conflicted)):
            def direction(name):
                return "|".join(sorted(result["sources"][name].get(gene, ())))
            iev = result["intogen_ev"].get(gene, {})
            bev = result["badonyi_ev"].get(gene, {})
            w.writerow([
                gene,
                result["accession"].get(gene, ""),
                direction("G2P + UniProt (prior)"),
                direction("IntOGen"),
                direction("Badonyi (curated)"),
                int(gene in result["pooled_gof"]),
                int(gene in conflicted),
                len(iev.get("cohorts", ())),
                "|".join(sorted(bev.get("pmids", ()))),
                sum(1 for g in result["per_cascade"].values() if gene in g),
            ])
    return out


if __name__ == "__main__":
    print(f"\nwrote {save(report())}")
