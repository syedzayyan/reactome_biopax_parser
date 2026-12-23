"""Does conditioning on a cell line track DepMap *within* a gene?

`results.depmap_validation` compared predictions across genes and found that
conditioning on a cell line made agreement slightly WORSE in 4 of 5 lines.
That test cannot answer the cell-context question, for two reasons:

  1. **Across genes, the variance is dominated by gene identity.** "TP53
     matters more than some glycosyltransferase" swamps "TP53 matters more
     in THIS line than that one", and only the second is what conditioning
     claims.
  2. **Five lines.** Only 5 of the 8 hand-mapped HPA lines are in
     CRISPRGeneEffect, which cannot support the claim either way.

So this measures the within-gene, across-line correlation instead: for each
gene, rank its predicted disruption over cell lines against its measured gene
effect over the same lines, then summarise the per-gene correlations. A gene
whose prediction is identical in every line is *excluded and counted* -- the
share of such genes is itself a result, because for them conditioning is a
no-op by construction and can only add noise to the across-gene test.

Matching HPA names to DepMap `StrippedCellLineName`/`CellLineName` on
alphanumerics gives **713 lines**, not 5.

Cost: a line costs ~90 s (one scenario per gene at its worst cascade, plus a
base scenario per cascade), so the full 713 lines is an HPC job -- see
`hpc_scripts/sbatch_depmap_within_gene.sh`. Use `--lines N` for a local
pilot.

    PYTHONPATH=. uv run --no-sync python -m analysis.depmap_within_gene --lines 12
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np
from scipy import stats

from reactome_graphs.cascades import step_graph
from reactome_graphs.context import CellContext, hpa_table
from reactome_graphs.propagate import FIRES, _ANY, _healthy, scenario

CASCADES = "data/cascades/cascades.pkl"
GENE_EFFECT = "data/depmap/CRISPRGeneEffect.csv"
MODELS = "data/depmap/Model.csv"
HPA = "data/hpa/rna_celline_cascade_genes.tsv"
MIN_LINES = 8          # a per-gene correlation below this is not worth having


def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def line_map(hpa: str = HPA, models: str = MODELS,
             gene_effect: str = GENE_EFFECT) -> dict[str, str]:
    """``{HPA line name: DepMap ModelID}`` for lines DepMap actually screened."""
    with open(hpa) as fh:
        next(fh)
        names = {_norm(r.split("\t")[1]): r.split("\t")[1] for r in fh}
    ids: dict[str, str] = {}
    for r in csv.DictReader(open(models)):
        for key in ("StrippedCellLineName", "CellLineName"):
            if r.get(key):
                ids.setdefault(_norm(r[key]), r["ModelID"])
    with open(gene_effect) as fh:
        reader = csv.reader(fh)
        next(reader)
        screened = {row[0] for row in reader}
    return {name: ids[k] for k, name in names.items()
            if k in ids and ids[k] in screened}


def gene_effect_table(models: set[str], path: str = GENE_EFFECT):
    """``({gene: {ModelID: effect}}, genes)`` for the wanted models only."""
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        genes = [h.split(" (")[0] for h in header[1:]]
        out: dict[str, dict[str, float]] = {g: {} for g in genes}
        for row in reader:
            if row[0] not in models:
                continue
            for i, g in enumerate(genes):
                v = row[i + 1]
                if v:
                    out[g][row[0]] = float(v)
    return out, genes


def worst_cascades(cascades) -> dict[str, str]:
    """``{gene: cascade id}`` where the gene cuts the most, line-agnostically.

    Fixing the cascade once is what makes the per-line pass affordable: the
    full search is 19,497 (cascade, gene) pairs a line, this is one scenario
    per gene. The approximation is that a gene's worst cascade could differ
    by line; it is recorded here so the cost of that assumption is explicit.
    """
    worst: dict[str, tuple[float, str]] = {}
    for C in cascades:
        S = step_graph(_healthy(C), keep=_ANY)
        if S.number_of_nodes() < 5:
            continue
        base = scenario(C)["status"]
        live = {r for r in S if base.get(r) == FIRES}
        if not live:
            continue
        genes = {d["gene"] for _, d in C.nodes(data=True)
                 if d.get("entity_type") == "protein" and d.get("gene")}
        for g in genes:
            st = scenario(C, genes=[g])["status"]
            frac = sum(1 for r in live if st.get(r) != FIRES) / len(live)
            if g not in worst or frac > worst[g][0]:
                worst[g] = (frac, C.graph.get("id"))
    return {g: cid for g, (_f, cid) in worst.items()}


def per_line(cascades, by_id, assign, context: str) -> dict[str, float]:
    """``{gene: cut fraction}`` in one cell line, at each gene's fixed cascade."""
    out, base_cache, live_cache = {}, {}, {}
    for gene, cid in assign.items():
        C = by_id.get(cid)
        if C is None:
            continue
        if cid not in base_cache:
            S = step_graph(_healthy(C), keep=_ANY)
            st = scenario(C, context=context)["status"]
            live_cache[cid] = {r for r in S if st.get(r) == FIRES}
            base_cache[cid] = st
        live = live_cache[cid]
        if not live:
            out[gene] = 0.0
            continue
        st = scenario(C, genes=[gene], context=context)["status"]
        out[gene] = sum(1 for r in live if st.get(r) != FIRES) / len(live)
    return out


def predict(cascades, chosen: list[str]) -> dict[str, dict[str, float]]:
    """``{line: {gene: cut fraction}}`` for the given lines."""
    by_id = {C.graph.get("id"): C for C in cascades}
    t = time.time()
    assign = worst_cascades(cascades)
    print(f"fixed each gene's worst cascade: {len(assign)} genes "
          f"({time.time() - t:.0f}s)", flush=True)

    ctx = CellContext(hpa_table(HPA, contexts=chosen))
    for C in cascades:
        ctx.apply(C)

    predicted: dict[str, dict[str, float]] = {}
    for i, line in enumerate(chosen, 1):
        t = time.time()
        predicted[line] = per_line(cascades, by_id, assign, line)
        print(f"  [{i}/{len(chosen)}] {line:22s} {time.time() - t:5.0f}s", flush=True)
    return predicted


def write_predictions(predicted: dict[str, dict[str, float]], path: str) -> None:
    """Long format, one row per (line, gene) -- what a shard emits."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["line", "gene", "cut_fraction"])
        for line, by_gene in predicted.items():
            for gene, frac in by_gene.items():
                w.writerow([line, gene, f"{frac:.5f}"])
    print(f"wrote {out} ({sum(len(v) for v in predicted.values())} rows)")


def read_predictions(directory: str) -> dict[str, dict[str, float]]:
    """Reassemble every shard's predictions from a directory."""
    predicted: dict[str, dict[str, float]] = {}
    files = sorted(Path(directory).glob("*.csv"))
    for path in files:
        for r in csv.DictReader(path.open()):
            predicted.setdefault(r["line"], {})[r["gene"]] = float(r["cut_fraction"])
    print(f"read {len(files)} shard file(s): {len(predicted)} lines")
    return predicted


def analyse(predicted, lines, chosen, out_path: str | None):
    effect, _ = gene_effect_table({lines[c] for c in chosen})
    genes = sorted({g for by_gene in predicted.values() for g in by_gene})

    rows, rhos = [], []
    flat = constant = short = 0
    for gene in genes:
        pairs = [(predicted.get(l, {}).get(gene), effect.get(gene, {}).get(lines[l]))
                 for l in chosen]
        pairs = [(p, m) for p, m in pairs if p is not None and m is not None]
        if len(pairs) < MIN_LINES:
            short += 1
            continue
        p = np.array([x for x, _ in pairs])
        m = np.array([y for _, y in pairs])
        if p.std() == 0:
            constant += 1
            continue
        if m.std() == 0:
            flat += 1
            continue
        rho = stats.spearmanr(p, m).statistic
        if rho == rho:
            rhos.append(rho)
            rows.append({"gene": gene, "n_lines": len(pairs), "rho": rho,
                         "pred_sd": p.std(), "effect_sd": m.std(),
                         "pred_mean": p.mean(), "effect_mean": m.mean()})

    print(f"\ngenes with a correlation: {len(rhos)}")
    print(f"  excluded -- prediction identical in every line: {constant}")
    print(f"  excluded -- fewer than {MIN_LINES} usable lines: {short}")
    print(f"  excluded -- measured effect constant: {flat}")
    if rhos:
        r = np.array(rhos)
        print(f"\nper-gene Spearman (predicted vs measured, across lines)")
        print(f"  mean {r.mean():+.3f}   median {np.median(r):+.3f}   "
              f"sd {r.std():.3f}")
        print(f"  negative (the predicted direction) {(r < 0).mean():.1%} of genes")
        t_stat = stats.wilcoxon(r) if len(r) > 10 else None
        if t_stat is not None:
            print(f"  Wilcoxon against 0: p = {t_stat.pvalue:.3g}")
        print("\n  strongest agreement (most negative rho)")
        for row in sorted(rows, key=lambda x: x["rho"])[:10]:
            print(f"    {row['gene']:10s} rho {row['rho']:+.2f}  "
                  f"over {row['n_lines']} lines")

    if out_path:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["gene", "n_lines", "rho", "pred_sd", "effect_sd",
                        "pred_mean", "effect_mean"])
            for row in rows:
                w.writerow([row["gene"], row["n_lines"], f"{row['rho']:.4f}",
                            f"{row['pred_sd']:.4f}", f"{row['effect_sd']:.4f}",
                            f"{row['pred_mean']:.4f}", f"{row['effect_mean']:.4f}"])
        Path(str(out).replace(".csv", "_lines.json")).write_text(
            json.dumps({"lines": chosen, "models": {c: lines[c] for c in chosen}},
                       indent=1))
        print(f"\nwrote {out}")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lines", type=int, default=0,
                    help="sample this many cell lines (0 = all 713)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/depmap_within_gene.csv")
    ap.add_argument("--cascades", default=CASCADES)
    ap.add_argument("--shard", type=int, help="compute one slice of the lines "
                    "and write predictions only (for the HPC array)")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--merge", help="directory of shard CSVs to analyse")
    a = ap.parse_args(argv)

    lines = line_map()

    if a.merge:
        predicted = read_predictions(a.merge)
        chosen = sorted(set(predicted) & set(lines))
        print(f"analysing {len(chosen)} lines")
        analyse(predicted, lines, chosen, a.out)
        return

    chosen = sorted(lines)
    if a.lines and a.lines < len(chosen):
        chosen = sorted(random.Random(a.seed).sample(chosen, a.lines))
    if a.shard is not None:
        chosen = chosen[a.shard::a.n_shards]
        print(f"shard {a.shard}/{a.n_shards}: {len(chosen)} lines")
    print(f"HPA x DepMap screened lines: {len(lines)}; using {len(chosen)}")

    import pickle
    cascades = pickle.load(open(a.cascades, "rb"))
    predicted = predict(cascades, chosen)

    if a.shard is not None:          # the array task stops here; merge analyses
        write_predictions(predicted, a.out)
        return
    analyse(predicted, lines, chosen, a.out)


if __name__ == "__main__":
    main()
