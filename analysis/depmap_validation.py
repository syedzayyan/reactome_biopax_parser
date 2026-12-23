"""Does ``scenario()``'s predicted disruption track DepMap's measured
knockout effect?

Every validation so far has been against Reactome's own curation, so it
cannot catch Reactome being wrong. DepMap is independent: CRISPR knockout
of ~18k genes across ~1,360 cell lines, Chronos gene effect, where more
negative means the knockout costs the cell more.

What to expect, stated before looking: pathway disruption is NOT
lethality. Plenty of genes shut down a signalling branch without killing a
cell line in culture, and plenty of essential genes (ribosome, spliceosome)
are essential for reasons no signalling cascade captures. A strong
correlation would be surprising and slightly suspicious. The useful
question is whether the *direction* is right and whether the propagator
separates genes DepMap calls dependencies from genes it does not.

Two tests:

  pan      over all cascade genes: does predicted disruption rank with
           mean gene effect across lines?
  by line  for the HPA lines that DepMap also has: does conditioning the
           prediction on the cell line track that line's own gene effect
           better than the line-agnostic prediction? This is the one that
           bears on the cell-context claim.

    PYTHONPATH=. uv run --no-sync python -m analysis.depmap_validation
"""

from __future__ import annotations

import collections
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from reactome_graphs.cascades import step_graph
from reactome_graphs.context import CellContext, hpa_table
from reactome_graphs.propagate import FIRES, _ANY, _healthy, scenario

CASCADES = "data/cascades/cascades.pkl"
GENE_EFFECT = "data/depmap/CRISPRGeneEffect.csv"
MODELS = "data/depmap/Model.csv"
# HPA line -> DepMap ModelID, resolved by stripped name (Jurkat E6.1 absent)
HPA_LINES = {"A-431": "ACH-001328", "A-549": "ACH-000681", "HEK293": "ACH-001085",
             "HeLa": "ACH-001086", "JURKAT": "ACH-000995", "K-562": "ACH-000551",
             "MCF-7": "ACH-000019", "MOLT-4": "ACH-001127"}
DEPENDENCY = -0.5          # conventional Chronos cutoff for "a dependency"


def load_gene_effect(path: str = GENE_EFFECT, lines: set | None = None):
    """``({gene: mean effect}, {gene: {ModelID: effect}})`` for ``lines``."""
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        genes = [h.split(" (")[0] for h in header[1:]]
        keep = {i for i, _ in enumerate(genes)}
        total = np.zeros(len(genes))
        count = np.zeros(len(genes))
        per_line: dict = {}
        for row in reader:
            model = row[0]
            vals = np.array([np.nan if v == "" else float(v) for v in row[1:]])
            ok = ~np.isnan(vals)
            total[ok] += vals[ok]
            count[ok] += 1
            if lines and model in lines:
                per_line[model] = vals
    mean = {g: total[i] / count[i] for i, g in enumerate(genes) if count[i]}
    by_line = {m: {g: v[i] for i, g in enumerate(genes) if not np.isnan(v[i])}
               for m, v in per_line.items()}
    return mean, by_line


HPA_TABLE = "data/hpa/rna_celline_subset.tsv"


def annotate(cascades, lines) -> None:
    """Attach HPA expression to every cascade, in place.

    ``scenario(context=...)`` reads annotations that ``CellContext.apply``
    writes; without this step ``context_absent`` finds nothing and
    conditioning on a line is a silent no-op."""
    expr = hpa_table(HPA_TABLE, contexts=lines)
    missing = set(lines) - set(expr.contexts)
    if missing:
        print(f"  WARNING: not in {HPA_TABLE}: {sorted(missing)}")
    ctx = CellContext(expr)
    for C in cascades:
        ctx.apply(C)
    return expr


def disruption(cascades, context: str | None = None) -> dict:
    """``{gene: (cut reactions, cascade size)}`` at the gene's worst cascade."""
    worst: dict = {}
    for C in cascades:
        S = step_graph(_healthy(C), keep=_ANY)
        n = S.number_of_nodes()
        if n < 5:
            continue
        base = scenario(C, context=context)["status"]
        live = {r for r in S if base.get(r) == FIRES}
        if not live:
            continue
        genes = {d["gene"] for _, d in C.nodes(data=True)
                 if d.get("entity_type") == "protein" and d.get("gene")}
        for g in genes:
            st = scenario(C, genes=[g], context=context)["status"]
            lost = sum(1 for r in live if st.get(r) != FIRES)
            frac = lost / len(live)
            if g not in worst or frac > worst[g][0]:
                worst[g] = (frac, lost, len(live), C.graph.get("name"))
    return worst


def _spearman(a, b):
    r, p = stats.spearmanr(a, b)
    return r, p


def report(cascades, mean, by_line):
    print("TEST 1  pan-cascade: predicted disruption vs mean gene effect\n")
    worst = disruption(cascades)
    pairs = [(v[0], mean[g], g) for g, v in worst.items() if g in mean]
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]
    r, p = _spearman(x, y)
    print(f"  genes compared            {len(pairs)}")
    print(f"  Spearman rho              {r:+.3f}   p = {p:.2e}")
    print(f"  (negative rho = more disruption predicted, more negative "
          f"gene effect measured -> agreement)")

    hi = [p[1] for p in pairs if p[0] >= 0.5]
    lo = [p[1] for p in pairs if p[0] == 0.0]
    print(f"\n  mean gene effect, genes predicted to cut >=50% of a cascade"
          f"   {np.mean(hi):+.3f}  (n={len(hi)})")
    print(f"  mean gene effect, genes predicted to cut nothing"
          f"                {np.mean(lo):+.3f}  (n={len(lo)})")
    t, tp = stats.mannwhitneyu(hi, lo, alternative="less")
    print(f"  Mann-Whitney U (hi more negative than lo)         p = {tp:.2e}")

    dep_hi = sum(1 for v in hi if v <= DEPENDENCY) / len(hi)
    dep_lo = sum(1 for v in lo if v <= DEPENDENCY) / len(lo)
    print(f"\n  share that DepMap calls a dependency (effect <= {DEPENDENCY})")
    print(f"    predicted to cut >=50%    {dep_hi:6.1%}")
    print(f"    predicted to cut nothing  {dep_lo:6.1%}")

    print("\n\nTEST 2  per cell line: does conditioning on the line help?\n")
    print(f"  {'line':10s} {'ModelID':14s} {'rho(line-agnostic)':>19s} "
          f"{'rho(line-conditioned)':>22s}")
    rows = []
    for name, model in HPA_LINES.items():
        if model not in by_line:
            print(f"  {name:10s} {model:14s} {'not in gene effect':>19s}")
            continue
        eff = by_line[model]
        cond = disruption(cascades, context=name)
        a = [(v[0], eff[g]) for g, v in worst.items() if g in eff]
        b = [(v[0], eff[g]) for g, v in cond.items() if g in eff]
        ra, _ = _spearman([p[0] for p in a], [p[1] for p in a])
        rb, _ = _spearman([p[0] for p in b], [p[1] for p in b])
        print(f"  {name:10s} {model:14s} {ra:19.3f} {rb:22.3f}")
        rows.append({"line": name, "model": model, "rho_agnostic": ra,
                     "rho_conditioned": rb, "n_agnostic": len(a), "n_cond": len(b)})
    return worst, pairs, rows


def save(worst, mean, rows):
    out = Path("results/depmap_validation.csv")
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gene", "cut_fraction", "cut", "cascade_live",
                    "cascade", "depmap_mean_effect"])
        for g, (frac, lost, live, nm) in sorted(worst.items(),
                                                key=lambda kv: -kv[1][0]):
            w.writerow([g, f"{frac:.4f}", lost, live, nm,
                        f"{mean[g]:.4f}" if g in mean else ""])
    out2 = Path("results/depmap_by_line.csv")
    if rows:
        with out2.open("w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return out, out2


if __name__ == "__main__":
    if not Path(GENE_EFFECT).exists():
        sys.exit(f"missing {GENE_EFFECT}")
    cascades = pickle.load(open(CASCADES, "rb"))
    mean, by_line = load_gene_effect(lines=set(HPA_LINES.values()))
    print(f"DepMap: {len(mean)} genes with a mean effect, "
          f"{len(by_line)} of {len(HPA_LINES)} HPA lines present")
    present = [n for n, m in HPA_LINES.items() if m in by_line]
    print(f"annotating cascades with HPA expression for {present}")
    annotate(cascades, present)
    print()
    worst, pairs, rows = report(cascades, mean, by_line)
    print(f"\nwrote {' and '.join(str(p) for p in save(worst, mean, rows))}")
