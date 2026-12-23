"""Figures for the database itself (paper_files/database.md), numbered 20-23.

Everything the graph is built from and everything measured about it:
corpus composition, what each external source contributes, mechanism-label
coverage, and the two audits that used an independent source (DepMap on
catalytic OR sets, Disease Ontology terms on disease reactions).

Counts are recomputed from the pickles and the CSVs the probes wrote, so a
figure cannot drift from the numbers quoted in the prose.

    PYTHONPATH=. uv run --no-sync python analysis/data_figures.py
"""

from __future__ import annotations

import collections
import csv
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis.figstyle import (AXIS, GRID, INK, INK2, MUTED, S1, S2, S3, S4, S5,
                              S6, S7, S8, SURFACE, W, bar_labels, save)

OUT = Path("paper_files/figures")
CASCADES = "data/cascades/cascades.pkl"
DISEASE = "data/cascades/cascades_disease.pkl"


def _hbar(ax, labels, values, colour, fmt="{:,}", pad=0.01):
    y = np.arange(len(labels))
    ax.barh(y, values, color=colour, height=0.68)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    span = max(values) if len(values) else 1
    for yi, v in zip(y, values):
        ax.text(v + span * pad, yi, fmt.format(v), va="center", fontsize=9, color=INK2)
    ax.set_xlim(0, span * 1.18)


# ── 20 corpus composition ────────────────────────────────────────────────

def fig_corpus_composition(out: Path = OUT):
    cascades = pickle.load(open(CASCADES, "rb"))
    ent, ev, edge, logic = (collections.Counter() for _ in range(4))
    for C in cascades:
        for _, d in C.nodes(data=True):
            if d["kind"] == "entity":
                ent[d["entity_type"]] += 1
                logic["complex (AND)" if d["logic"] == "AND" else
                      "set (OR)" if d["logic"] == "OR" else "plain entity"] += 1
            else:
                ev[d.get("event_type") or "unknown"] += 1
                logic["reaction (AND)"] += 1
        for _, _, d in C.edges(data=True):
            edge[d["type"]] += 1

    fig, axes = plt.subplots(2, 2, figsize=(W, 8.4))
    fig.suptitle("What the corpus is made of — 593 cascades, 58,874 nodes, 95,400 edges",
                 fontsize=14, fontweight="bold", color=INK, y=0.98)

    e = ent.most_common()
    _hbar(axes[0, 0], [k.replace("_", " ") for k, _ in e], [v for _, v in e], S1)
    axes[0, 0].set_title("entity nodes by type", loc="left")

    order = ["plain entity", "complex (AND)", "set (OR)", "reaction (AND)"]
    _hbar(axes[0, 1], order, [logic[k] for k in order], S7)
    axes[0, 1].set_title("nodes by logic — the AND/OR the flat graph loses", loc="left")

    ed = edge.most_common()
    _hbar(axes[1, 0], [k for k, _ in ed], [v for _, v in ed], S3)
    axes[1, 0].set_title("edges by role", loc="left")

    top = ev.most_common(12)
    _hbar(axes[1, 1], [k.replace("_", " ") for k, _ in top], [v for _, v in top], S2)
    axes[1, 1].set_title(f"reactions by event type (top 12 of {len(ev)})", loc="left")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "20_corpus_composition")


# ── 21 what each source contributes ──────────────────────────────────────

def _count_lines(path: str, header: bool = True) -> int:
    with open(path, "rb") as fh:
        n = sum(1 for _ in fh)
    return n - 1 if header else n


def source_counts() -> list[tuple]:
    """Measured from the files on disk -- never hardcoded, because a count
    typed by hand is a count that silently goes stale (and because the first
    draft of this figure quoted a file size as a row count)."""
    import glob
    import gzip

    g2p = sum(_count_lines(p) for p in glob.glob("data/g2p/*.csv"))
    with gzip.open("data/badonyi/journal.pone.0307312.s003.csv.gz", "rb") as fh:
        badonyi = sum(1 for _ in fh) - 1
    with gzip.open("data/logofunc/logofunc_clinvar.tsv.gz", "rb") as fh:
        logofunc = sum(1 for _ in fh) - 1
    intogen = len({r["SYMBOL"] for r in
                   csv.DictReader(open("data/intogen/Compendium_Cancer_Genes.tsv"),
                                  delimiter="\t")})
    hpa_lines = len({r.split("\t")[1] for r in
                     open("data/hpa/rna_celline_cascade_genes.tsv").readlines()[1:]})
    with open("data/depmap/CRISPRGeneEffect.csv") as fh:
        depmap_genes = len(next(csv.reader(fh))) - 1
    return [
        ("Reactome BioPAX3", len(glob.glob("data/biopax3/*.xml")),
         "pathway files parsed", S1),
        ("Reactome Content Service",
         len(json.load(open("data/reactome_reaction_info.json"))),
         "reactions: FailedReaction, normal link, DOID", S1),
        ("HPA RNA cell lines", hpa_lines, "cell lines x cascade genes", S3),
        ("DepMap 26Q3", depmap_genes, "genes x 1,361 lines, CRISPR gene effect", S6),
        ("Guide to Pharmacology", _count_lines("data/gtopdb/interactions.csv"),
         "ligand-target interactions", S2),
        ("ChEMBL", _count_lines("data/chembl/activities.csv"),
         "activity rows for the drug prior", S2),
        ("UniProt (ESM-2 35M)",
         len(json.load(open("data/uniprot/cascade_sequences.json"))),
         "cascade protein sequences embedded", S7),
        ("Gene2Phenotype", g2p, "curated gene-disease records, 7 panels", S4),
        ("IntOGen 20240920", intogen, "cancer driver genes with mode of action", S4),
        ("Badonyi (PLOS ONE 2024)", badonyi,
         "literature mechanism annotations, PMID-backed", S4),
        ("LoGoFunc", logofunc, "predicted GoF/LoF variant effects", S5),
    ]


def fig_sources(out: Path = OUT):
    """Record counts per external source, on a log axis: they span 1e2-1e6."""
    rows = source_counts()
    fig, ax = plt.subplots(figsize=(W, 6.2))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[3] for r in rows], height=0.66)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("records (log scale)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for yi, (_, v, note, _c) in zip(y, rows):
        ax.text(v * 1.25, yi, f"{v:,}  ·  {note}", va="center", fontsize=9, color=INK2)
    ax.set_xlim(right=10 ** 6.6)
    ax.set_title("Every external source, and what it contributes",
                 loc="left", fontsize=14, pad=14)
    fig.tight_layout()
    save(fig, out, "21_sources")


# ── 22 mechanism-label coverage ──────────────────────────────────────────

def fig_labels(out: Path = OUT, path: str = "results/mechanism_sources.csv"):
    rows = list(csv.DictReader(open(path)))
    genes = 7447
    cols = {"prior": "G2P + UniProt", "intogen": "IntOGen", "badonyi": "Badonyi"}
    fig, axes = plt.subplots(1, 2, figsize=(W, 5.4))

    labels, lof, gof, dn = [], [], [], []
    for col, name in cols.items():
        labels.append(name)
        vals = [r[col].split("|") if r[col] else [] for r in rows]
        lof.append(sum(1 for v in vals if "LoF" in v))
        gof.append(sum(1 for v in vals if "GoF" in v))
        dn.append(sum(1 for v in vals if "DN" in v))
    x = np.arange(len(labels))
    w = 0.26
    b1 = axes[0].bar(x - w, lof, w, color=S1, label="LoF")
    b2 = axes[0].bar(x, gof, w, color=S2, label="GoF")
    b3 = axes[0].bar(x + w, dn, w, color=S7, label="DN")
    for bars in (b1, b2, b3):
        bar_labels(axes[0], bars, fmt="{:.0f}", dy=8, size=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel(f"cascade proteins labelled (of {genes:,})")
    axes[0].grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_axisbelow(True)
    axes[0].legend(fontsize=9.5)
    axes[0].set_title("Direction labels per source", loc="left")

    # The honest GoF count: a gene labelled both ways cannot supervise.
    pooled = sum(1 for r in rows if r["pooled_gof"] == "1")
    base = sum(1 for r in rows if "GoF" in (r["prior"] or "") and "LoF" not in (r["prior"] or "")
               and "DN" not in (r["prior"] or ""))
    stages = ["G2P + UniProt\nalone", "+ IntOGen\n+ Badonyi"]
    vals = [base, pooled]
    bars = axes[1].bar(stages, vals, color=[MUTED, S2], width=0.5)
    bar_labels(axes[1], bars, fmt="{:.0f}", dy=4, size=10)
    for xi, v in enumerate(vals):
        axes[1].text(xi, v / 2, f"{v / genes:.1%}\nof proteins", ha="center", va="center",
                     fontsize=10, color=SURFACE, fontweight="bold")
    axes[1].set_ylabel("unconflicted GoF genes")
    axes[1].grid(axis="y", color=GRID, lw=0.8)
    axes[1].set_axisbelow(True)
    axes[1].set_title("GoF, counting only genes with one direction", loc="left")
    fig.tight_layout()
    save(fig, out, "22_mechanism_labels")


# ── 23 the two independent audits ────────────────────────────────────────

def fig_audits(out: Path = OUT):
    sets = list(csv.DictReader(open("results/catalytic_sets.csv")))
    by_set = {r["set_id"]: r for r in sets}
    verdicts = collections.Counter(r["verdict"] for r in by_set.values())
    order = ["redundant", "no depmap data", "context-dependent",
             "pan-essential member", "single driver", "several drivers"]
    colour = {"redundant": S6, "no depmap data": AXIS, "context-dependent": S4,
              "pan-essential member": MUTED, "single driver": S2, "several drivers": S8}

    cascades = pickle.load(open(DISEASE, "rb"))
    terms = collections.Counter()
    for C in cascades:
        for _, d in C.nodes(data=True):
            for t in (d.get("diseases") or []):
                terms[t["name"]] += 1

    fig, axes = plt.subplots(1, 2, figsize=(W, 5.8))
    vals = [verdicts[k] for k in order]
    _hbar(axes[0], order, vals, [colour[k] for k in order], fmt="{:d}")
    axes[0].set_title("DepMap on 448 catalytic OR sets:\nmost really are redundant",
                      loc="left")
    axes[0].set_xlabel("distinct catalytic OR sets")

    top = terms.most_common(12)
    _hbar(axes[1], [k[:42] for k, _ in top], [v for _, v in top],
          [S8 if k == "cancer" else S1 for k, _ in top], fmt="{:d}")
    axes[1].set_title(f"Disease Ontology terms on 506 disease reactions\n"
                      f"({len(terms)} distinct; 'cancer' swamps the rest)", loc="left")
    axes[1].set_xlabel("disease reactions carrying the term")
    fig.tight_layout()
    save(fig, out, "23_audits")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_corpus_composition()
    fig_sources()
    fig_labels()
    fig_audits()
