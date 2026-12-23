"""LoGoFunc variant-level GoF/LoF coverage over the cascade proteins.

LoGoFunc (Bayrak et al.) scores a missense variant with three
probabilities -- neutral / GOF / LOF -- over all disease areas, not just
cancer, which is what G2P and Reactome's own overlay could not give
(see analysis/mechanism_coverage.py: G2P reached 17.6% of cascade genes
but only 118 GoF, and Reactome's 211 GoF reactions came from ~17 genes).

These are *predictions*, not curation. The point of this sweep is to size
them: how many cascade proteins get a confident call, and how the GoF side
compares with the 18 usable GoF rescue scenarios we have from curation.

Source: https://osf.io/wmesg (an input file of Badonyi & Marsh 2025),
data/logofunc/logofunc_clinvar.tsv.gz.

    PYTHONPATH=. uv run --no-sync python -m analysis.logofunc_coverage
"""

from __future__ import annotations

import collections
import csv
import gzip
import pickle
from pathlib import Path

CASCADES = "data/cascades/cascades.pkl"
LOGOFUNC = "data/logofunc/logofunc_clinvar.tsv.gz"
CLASSES = ("LoGoFunc_neutral", "LoGoFunc_GOF", "LoGoFunc_LOF")
SHORT = {"LoGoFunc_neutral": "neutral", "LoGoFunc_GOF": "GoF", "LoGoFunc_LOF": "LoF"}


def cascade_proteins(path: str = CASCADES):
    """``{gene: {cascade ids}}`` and ``{accession: gene}``."""
    cascades = pickle.load(open(path, "rb"))
    genes: dict = collections.defaultdict(set)
    by_acc: dict = {}
    for C in cascades:
        cid = C.graph.get("id")
        for _, d in C.nodes(data=True):
            if d.get("entity_type") != "protein" or not d.get("gene"):
                continue
            genes[d["gene"]].add(cid)
            if d.get("uniprot"):
                by_acc[str(d["uniprot"]).split("-")[0]] = d["gene"]
    return dict(genes), by_acc


def load(path: str = LOGOFUNC):
    """Deduplicated variants: one row per (accession, variant)."""
    seen: dict = {}
    with gzip.open(path, "rt") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            key = (row["uniprot_id"], row["variant"])
            if key in seen:
                if row["phenotype"] not in ("", "-"):
                    seen[key]["phenotype"] = row["phenotype"]
                continue
            try:
                probs = {c: float(row[c]) for c in CLASSES}
            except ValueError:
                continue
            call = max(probs, key=probs.get)
            seen[key] = {"gene": row["gene"], "accession": row["uniprot_id"],
                         "variant": row["variant"], "phenotype": row["phenotype"],
                         "call": SHORT[call], "confidence": probs[call],
                         **{SHORT[c]: probs[c] for c in CLASSES}}
    return list(seen.values())


def report(rows, genes, by_acc, threshold: float = 0.5):
    print(f"LoGoFunc: {len(rows)} distinct (protein, variant) pairs, "
          f"{len({r['accession'] for r in rows})} proteins\n")

    on = [r for r in rows
          if r["gene"] in genes or by_acc.get(r["accession"]) in genes]
    on_genes = {r["gene"] if r["gene"] in genes else by_acc[r["accession"]]
                for r in on}
    print(f"on cascade proteins: {len(on)} variants over {len(on_genes)} "
          f"of {len(genes)} genes ({len(on_genes) / len(genes):.1%})\n")

    calls = collections.Counter(r["call"] for r in on)
    conf = [r for r in on if r["confidence"] >= threshold]
    cconf = collections.Counter(r["call"] for r in conf)
    print(f"{'call':10s} {'all':>8} {'>=' + str(threshold):>10}")
    for c in ("LoF", "GoF", "neutral"):
        print(f"{c:10s} {calls[c]:8d} {cconf[c]:10d}")

    print("\ngenes with >=1 confident call")
    for c in ("LoF", "GoF"):
        g = {r["gene"] if r["gene"] in genes else by_acc[r["accession"]]
             for r in conf if r["call"] == c}
        casc = set().union(*[genes[x] for x in g]) if g else set()
        print(f"  {c:8s} {len(g):5d} genes, {len(casc):4d} cascades touched")

    gof = [r for r in conf if r["call"] == "GoF"]
    print(f"\ntop GoF calls on cascade proteins (n={len(gof)})")
    for r in sorted(gof, key=lambda r: -r["GoF"])[:14]:
        ph = r["phenotype"] if r["phenotype"] not in ("", "-") else "-"
        print(f"  {r['GoF']:.3f}  {r['gene']:9s} {r['variant']:9s} {ph[:34]}")

    with_ph = [r for r in conf if r["phenotype"] not in ("", "-")]
    print(f"\nconfident calls carrying an OMIM phenotype: {len(with_ph)}")
    return conf


def save(conf, path="results/logofunc_cascade_variants.csv") -> Path:
    out = Path(path)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(conf[0]))
        w.writeheader()
        w.writerows(conf)
    return out


if __name__ == "__main__":
    genes, by_acc = cascade_proteins()
    conf = report(load(), genes, by_acc)
    print(f"\nwrote {save(conf)}")
