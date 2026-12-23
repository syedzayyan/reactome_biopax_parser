"""How many cascade proteins carry a GoF/LoF mechanism label?

Two sources, both free and structured enough to join on a gene symbol:

  G2P      data/g2p/*.csv        seven curated panels; `molecular mechanism`
                                 is an explicit controlled field
                                 (loss of function / gain of function /
                                 dominant negative / undetermined)
  UniProt  data/uniprot/human_disease.tsv
                                 `Involvement in disease` free text; the
                                 direction is stated in prose, so it is
                                 matched by phrase

The question this answers is whether direction is a trainable head or a
sparse evaluation set: how many of the ~7.4k cascade proteins get a label,
how the labels split by direction, and how many of the 593 cascades carry
enough labelled proteins to perturb.

    PYTHONPATH=. uv run --no-sync python -m analysis.mechanism_coverage
"""

from __future__ import annotations

import collections
import csv
import glob
import pickle
import re
from pathlib import Path

CASCADES = "data/cascades/cascades.pkl"
G2P_GLOB = "data/g2p/*.csv"
UNIPROT = "data/uniprot/human_disease.tsv"

# Direction vocabulary. G2P's field is controlled, so it maps exactly.
G2P_DIRECTION = {
    "loss of function": "LoF",
    "gain of function": "GoF",
    "dominant negative": "DN",
    "undetermined": None,
    "undetermined non-loss-of-function": None,
}

# UniProt states direction in prose. Each pattern is deliberately narrow:
# "constitutively active" and "haploinsufficiency" are mechanism claims, not
# just disease description, and they are the common way the direction is given
# when the phrase "gain of function" itself is absent.
UNIPROT_PATTERNS = {
    "GoF": [
        r"gain[- ]of[- ]function",
        r"constitutive(?:ly)? activ",
        r"activating mutation",
    ],
    "LoF": [
        r"loss[- ]of[- ]function",
        r"haploinsufficien",
        r"inactivating mutation",
        r"complete (?:deficiency|absence) of",
    ],
    "DN": [
        r"dominant[- ]negative",
    ],
}
UNIPROT_RE = {d: re.compile("|".join(p), re.I) for d, p in UNIPROT_PATTERNS.items()}


def cascade_genes(path: str = CASCADES) -> tuple[dict[str, set[str]], dict[str, str]]:
    """``{cascade name: {gene symbols}}`` and ``{gene: accession}``."""
    cascades = pickle.load(open(path, "rb"))
    per_cascade: dict[str, set[str]] = {}
    accession: dict[str, str] = {}
    for C in cascades:
        genes = set()
        for _, d in C.nodes(data=True):
            if d.get("entity_type") != "protein":
                continue
            gene = d.get("gene")
            if not gene:
                continue
            genes.add(gene)
            if d.get("uniprot"):
                accession.setdefault(gene, str(d["uniprot"]).split("-")[0])
        # Several cascades share a pathway name (a whole pathway and the
        # pieces carved out of it), so the id has to be part of the key.
        cid = C.graph.get("id")
        per_cascade[f"{C.graph.get('name') or cid} [{cid}]"] = genes
    return per_cascade, accession


def g2p_labels(pattern: str = G2P_GLOB) -> dict[str, set[str]]:
    """``{gene: {directions}}`` from the curated panels, deduped by G2P id."""
    seen: dict[str, tuple[str, str]] = {}
    for path in sorted(glob.glob(pattern)):
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                seen[row["g2p id"]] = (row["gene symbol"],
                                       row["molecular mechanism"].strip().lower())
    out: dict[str, set[str]] = collections.defaultdict(set)
    for gene, mechanism in seen.values():
        direction = G2P_DIRECTION.get(mechanism)
        if direction:
            out[gene].add(direction)
    return dict(out)


def uniprot_labels(path: str = UNIPROT) -> dict[str, set[str]]:
    """``{gene: {directions}}`` from phrases in the disease comments."""
    out: dict[str, set[str]] = collections.defaultdict(set)
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            gene, text = row["Gene Names (primary)"], row["Involvement in disease"]
            if not gene or not text:
                continue
            for direction, rx in UNIPROT_RE.items():
                if rx.search(text):
                    out[gene].add(direction)
    return {g: d for g, d in out.items() if d}


def _pct(n: int, total: int) -> str:
    return f"{n:5d}  {n / total:6.1%}" if total else f"{n:5d}       -"


def report() -> dict:
    per_cascade, accession = cascade_genes()
    genes = set().union(*per_cascade.values())
    g2p, up = g2p_labels(), uniprot_labels()

    combined: dict[str, set[str]] = collections.defaultdict(set)
    for src in (g2p, up):
        for gene in genes & src.keys():
            combined[gene] |= src[gene]

    print(f"cascades {len(per_cascade)}   distinct cascade proteins {len(genes)}\n")

    print("coverage of the cascade gene set")
    for name, src in (("G2P (curated field)", g2p), ("UniProt (prose)", up),
                      ("either", combined)):
        print(f"  {name:22s} {_pct(len(genes & src.keys()), len(genes))}")

    print("\nby direction (either source, genes may carry more than one)")
    by_direction = collections.Counter(
        d for dirs in combined.values() for d in dirs)
    for direction in ("LoF", "GoF", "DN"):
        print(f"  {direction:22s} {_pct(by_direction[direction], len(genes))}")
    unambiguous = {g: next(iter(d)) for g, d in combined.items() if len(d) == 1}
    print(f"  {'single direction only':22s} {_pct(len(unambiguous), len(genes))}")

    print("\nagreement where both sources label the same gene")
    both = g2p.keys() & up.keys() & genes
    agree = sum(1 for g in both if g2p[g] == up[g])
    overlap = sum(1 for g in both if g2p[g] & up[g])
    print(f"  labelled by both       {len(both):5d}")
    print(f"  identical direction    {_pct(agree, len(both))}")
    print(f"  overlapping direction  {_pct(overlap, len(both))}")

    print("\nlabelled proteins per cascade")
    counts = {name: len(g & combined.keys()) for name, g in per_cascade.items()}
    hist = collections.Counter(
        0 if n == 0 else 1 if n < 3 else 2 if n < 10 else 3
        for n in counts.values())
    for key, label in enumerate(("none", "1-2", "3-9", "10+")):
        print(f"  {label:22s} {_pct(hist[key], len(counts))}")

    print("\nrichest cascades")
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1])[:12]:
        gof = sum(1 for g in per_cascade[name]
                  if "GoF" in combined.get(g, ()))
        print(f"  {n:4d} labelled ({gof:3d} GoF)  {name[:62]}")

    return {"genes": genes, "combined": dict(combined), "g2p": g2p,
            "uniprot": up, "per_cascade": per_cascade,
            "accession": accession, "counts": counts}


def save(result: dict, path: str = "results/mechanism_labels.csv") -> Path:
    """One row per labelled cascade protein, for use as supervision."""
    out = Path(path)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gene", "uniprot", "direction", "g2p", "uniprot_prose",
                    "cascades"])
        for gene in sorted(result["combined"]):
            dirs = result["combined"][gene]
            w.writerow([
                gene,
                result["accession"].get(gene, ""),
                "|".join(sorted(dirs)),
                "|".join(sorted(result["g2p"].get(gene, ()))),
                "|".join(sorted(result["uniprot"].get(gene, ()))),
                sum(1 for g in result["per_cascade"].values() if gene in g),
            ])
    return out


if __name__ == "__main__":
    print(f"wrote {save(report())}")
