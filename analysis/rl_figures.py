"""
Result figures for the RL agent over cascades, from the run JSONs in
results/rl_gnn/ (one per run: config, learning curve, per-group evaluation).

    PYTHONPATH=. uv run --no-sync python analysis/rl_figures.py [--out paper_files/figures]

    10_arch            encoder ablation (flat / towers / towers+alignment)
    11_mutation        knockouts and mutations, 6 cascades
    12_cellline        held-out HPA cell lines, 3 cascades
    13_new_links       finding a new drug's target / a new gene's partners
    14_new_outcomes    and what that is worth in outcomes
    15_repeat          the repeat-penalty sweep
    16_curves          learning curves (what converges and what does not)

Rates are "correct" = the episode ends in the right terminal state (the
target fired, or STOP where the target is unreachable); "optimal" = it also
took the shortest route. The always-STOP base rate is read off each run's
own test rows (a scenario where STOP is right has optimum +10), so it is
the split's own baseline, not a global one.
"""

from __future__ import annotations

import argparse
import collections
import json
import glob
import os

import numpy as np

from analysis.figstyle import (CRIT, GOOD, GRID, H, INK, INK2, MUTED, S1, S2, S3, S4, S5, SURFACE, W, bar_labels,
                              plt, rate_axis, save, seed_dots)

RUNS = "results/rl_gnn"
STOP_RIGHT = 10.0                                        # optimum of a scenario where STOP is correct


def load(pattern: str) -> dict:
    """{run name without _s<seed>: {seed: json}} for results/rl_gnn/<pattern>."""
    out: dict = collections.defaultdict(dict)
    for f in sorted(glob.glob(f"{RUNS}/{pattern}")):
        name = os.path.basename(f)[:-5]
        base, _, seed = name.rpartition("_s")
        out[base][int(seed)] = json.load(open(f))
    return dict(out)


def group(d: dict, g: str, key: str = "correct_rate") -> float:
    ev = d["final"].get(g)
    return float("nan") if ev is None else ev[key]


def stop_rate(d: dict, g: str) -> float:
    """Share of that group's scenarios where always-STOP is the right answer."""
    ev = d["final"].get(g)
    if not ev or not ev["rows"]:
        return float("nan")
    return float(np.mean([r["optimum"] <= STOP_RIGHT for r in ev["rows"]]))


def mean_over_seeds(runs: dict, name: str, fn) -> tuple[float, list]:
    vals = [fn(d) for _, d in sorted(runs.get(name, {}).items())]
    vals = [v for v in vals if v == v]
    return (float(np.mean(vals)) if vals else float("nan")), vals


def grouped_bars(ax, labels, series, colours, width=None, gap=0.3, fmt="{:.2f}", hatches=None):
    """series: [(name, [mean per label], [[seed values] per label])]. Bars are
    separated by a surface gap; the value label clears the per-seed dots."""
    n = len(series)
    width = width or (1 - gap) / n
    x = np.arange(len(labels))
    for i, (name, means, seeds) in enumerate(series):
        off = (i - (n - 1) / 2) * width
        ax.bar(x + off, means, width * 0.84, label=name, color=colours[i], zorder=3,
               hatch=(hatches or [None] * len(series))[i], edgecolor=SURFACE, lw=0.8)
        for j, m in enumerate(means):
            vs = (seeds or [[]] * len(means))[j]
            if len(vs) > 1:
                seed_dots(ax, x[j] + off, vs)
            top = max([m] + list(vs)) if m == m else float("nan")
            if top == top:
                ax.text(x[j] + off, top + 0.03, fmt.format(m), ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    return x


def legend_below(fig, ax, ncol=4, y=-0.02, fontsize=9.5):
    """One legend for the whole figure, clear of the tick labels."""
    h, l = ax.get_legend_handles_labels()
    order = sorted(range(len(l)), key=lambda i: l[i] in ("always STOP", "best fixed guess"))
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=ncol,
               bbox_to_anchor=(0.5, y), fontsize=fontsize)


def baseline_marks(ax, x, values, label="always STOP", width=0.8):
    """A baseline is a reference line per column, not a fifth series."""
    for i, (xi, v) in enumerate(zip(x, values)):
        if v == v:
            ax.plot([xi - width / 2, xi + width / 2], [v, v], color=MUTED, lw=1.6, ls=(0, (4, 2)), zorder=4,
                    label=label if i == 0 else None)
            ax.text(xi + width / 2 + 0.03, v, f"{v:.2f}", va="center", ha="left", fontsize=8, color=MUTED)


# ──────────────────────────────────────────────────────────── figures

def fig_arch(out):
    """Encoder ablation on the TCR knockout split (3 seeds)."""
    runs = {**load("compare/dqn_heldout_*.json"), **load("compare2/dqn_heldout_*.json")}
    merged: dict = collections.defaultdict(dict)
    for name, by_seed in runs.items():
        merged[name].update(by_seed)
    archs = [("flat", "flat: one space"), ("towers", "towers: events / entities"),
             ("aligned", "towers + alignment loss")]
    fig, axes = plt.subplots(1, 2, figsize=(W, H * 0.62))
    for ax, (key, title) in zip(axes, [("correct_rate", "Ends in the right state"),
                                       ("optimal_rate", "...by the shortest route")]):
        series = []
        for i, (a, lab) in enumerate(archs):
            m, vs = mean_over_seeds(merged, f"dqn_heldout_{a}", lambda d: group(d, "test", key))
            series.append((lab, [m], [vs]))
        x = grouped_bars(ax, ["held-out knockouts"], series, [S1, S2, S3], width=0.22)
        base, _ = mean_over_seeds(merged, "dqn_heldout_towers", lambda d: stop_rate(d, "test"))
        baseline_marks(ax, x, [base], width=0.72)
        rate_axis(ax, "share of test scenarios")
        ax.set_title(title)
    fig.suptitle("Encoder ablation: separate event / entity towers and the alignment loss change little on knockouts",
                 fontsize=13, fontweight="bold", color=INK, y=1.0)
    legend_below(fig, axes[0], ncol=4, y=-0.06)
    fig.text(0.5, -0.14, "TCR signalling -> NF-kB, 3 seeds (dots). The alignment loss is the cross-modality term; "
                         "towers keep events and entities apart before the joint layers.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, out, "10_arch")


MUT = [("egfr", "EGFR"), ("erbb2", "ERBB2"), ("notch1", "NOTCH1"), ("flt3", "FLT3"), ("tgfb", "TGF-β"),
       ("bcat", "β-catenin")]


def fig_mutation(out):
    """Knockouts, synthetic mutations, and Reactome's real disease variants."""
    runs = load("mut/dqn_*.json")
    groups = [("ko_test", "held-out gene knockouts", S1), ("synth_test", "synthetic mutations", S2),
              ("variant", "real disease variants", S3), ("ko+variant", "knockout + variant", S4)]
    fig, ax = plt.subplots(figsize=(W, H * 0.62))
    labels = [lab for _, lab in MUT]
    series = []
    for g, lab, _ in groups:
        ms, vss = zip(*[mean_over_seeds(runs, f"dqn_{c}", lambda d, g=g: group(d, g)) for c, _ in MUT])
        series.append((lab, list(ms), list(vss)))
    x = grouped_bars(ax, labels, series, [c for *_, c in groups])
    base = [mean_over_seeds(runs, f"dqn_{c}", lambda d: stop_rate(d, "test"))[0] for c, _ in MUT]
    baseline_marks(ax, x, base)
    rate_axis(ax, "ends in the right state")
    ax.set_title("Mutations: the agent reasons from a reaction-level flag it has never seen on these genes")
    legend_below(fig, ax, ncol=5, y=-0.06)
    fig.text(0.5, -0.14, "6 cascades, 2 seeds (dots). Variants come from Reactome's disease curation: a failed "
                         "reaction is blocked, a gain-of-function one fires regardless of upstream. "
                         "Real-variant sets are small (4-20 scenarios) outside TGF-β and β-catenin.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, out, "11_mutation")


CELL = [("egfr", "EGFR"), ("erbb2", "ERBB2"), ("insr", "insulin receptor")]


def fig_cellline(out):
    """Held-out HPA cell lines, and knockouts inside them."""
    runs = load("tasks/dqn_cell_*.json")
    fig, ax = plt.subplots(figsize=(W * 0.8, H * 0.62))
    labels = [lab for _, lab in CELL]
    series = []
    for g, lab, c in [("line_test", "held-out cell lines", S1), ("line_ko_test", "held-out line + knockout", S2)]:
        ms, vss = zip(*[mean_over_seeds(runs, f"dqn_cell_{k}", lambda d, g=g: group(d, g)) for k, _ in CELL])
        series.append((lab, list(ms), list(vss)))
        ms2, vss2 = zip(*[mean_over_seeds(runs, f"dqn_cell_{k}", lambda d, g=g: group(d, g, "optimal_rate"))
                          for k, _ in CELL])
        series.append((lab + ", shortest route", list(ms2), list(vss2)))
    series = [series[0], series[2], series[1], series[3]]
    # colour = which split, texture = the stricter "shortest route" reading of it
    x = grouped_bars(ax, labels, series, [S1, S2, S1, S2], hatches=[None, None, "////", "////"])
    base = [mean_over_seeds(runs, f"dqn_cell_{k}", lambda d: stop_rate(d, "line_test"))[0] for k, _ in CELL]
    baseline_marks(ax, x, base)
    rate_axis(ax, "share of held-out scenarios")
    ax.set_title("Cell lines: transcriptome-driven absence transfers to unseen lines")
    legend_below(fig, ax, ncol=3, y=-0.09)
    fig.text(0.5, -0.22, "HPA nTPM >= 1 per line; lines with the same absent cascade proteins merged, then split by "
                         "line. 40-150 held-out lines per cascade, 2 seeds (dots). ERBB2 is the weak test: "
                         "STOP alone is right 82% of the time there.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, out, "12_cellline")


DRUG_SETTINGS = [("fp", "learned links\n+ fingerprints", S1), ("nofp", "learned links,\nno features", S5),
                 ("prior", "pretrained prior\n(GtoPdb)", S2), ("chembl", "pretrained prior\n+ ChEMBL", S3)]


def _link_const(baselines: dict, task_cid: str, g: str) -> float:
    rec = baselines.get(task_cid, {})
    return rec.get("link_const", {}).get(g, float("nan"))


def fig_new_links(out):
    """Top-1 link accuracy for unwired drugs / genes."""
    bl = json.load(open("results/baselines.json")) if os.path.exists("results/baselines.json") else {}
    drug = load("tasks/dqn_drug_*.json")
    gene = load("tasks/dqn_new_tcr_*.json")
    cid = {"egfr": "R-HSA-177929", "erbb2": "R-HSA-1227986:0", "insr": "R-HSA-74752"}
    fig, axes = plt.subplots(1, 2, figsize=(W, H * 0.62), gridspec_kw={"width_ratios": [3, 2]})

    ax = axes[0]
    last = lambda d, k: d["curve"][-1].get(k, float("nan"))
    series = []
    for key, lab, c in DRUG_SETTINGS:
        ms, vss = zip(*[mean_over_seeds(drug, f"dqn_drug_{k}_{key}", lambda d: last(d, "link_acc_test_new"))
                        for k, _ in CELL])
        series.append((lab.replace("\n", " "), list(ms), list(vss)))
    x = grouped_bars(ax, [lab for _, lab in CELL], series, [c for *_, c in DRUG_SETTINGS])
    baseline_marks(ax, x, [_link_const(bl, f"drug|{cid[k]}", "test_new") for k, _ in CELL], "best fixed guess")
    rate_axis(ax, "new drug's target found (top-1)")
    ax.set_title("A new drug's target")

    ax = axes[1]
    gs = [("noesm", "learned,\nno features", S5), ("esm", "learned\n+ ESM-2", S1),
          ("esm_align", "learned + ESM-2\n+ alignment", S4), ("prior", "pretrained\nlinker", S2)]
    ms, vss = zip(*[mean_over_seeds(gene, f"dqn_new_tcr_{k}", lambda d: d["curve"][-1].get("link_acc_test", np.nan))
                    for k, _, _ in gs])
    bars = ax.bar(np.arange(len(gs)), ms, 0.62, color=[c for *_, c in gs], zorder=3)
    bar_labels(ax, bars)
    for i, vs in enumerate(vss):
        if len(vs) > 1:
            seed_dots(ax, i, vs)
    ax.set_xticks(np.arange(len(gs)))
    ax.set_xticklabels([lab for _, lab, _ in gs], fontsize=9)
    baseline_marks(ax, np.arange(len(gs)), [_link_const(bl, "newgene|R-HSA-202403", "test")] * len(gs),
                   "best fixed guess", width=0.62)
    rate_axis(ax, "new gene's partner found (top-1)")
    ax.set_title("A new gene's partners (TCR)")
    legend_below(fig, axes[0], ncol=5, y=-0.07)

    fig.suptitle("Pretraining the link predictor outside the RL loop is what makes a new entity placeable",
                 fontsize=13, fontweight="bold", color=INK, y=1.01)
    fig.text(0.5, -0.19, "Links learned inside the RL loop fit the training entities and transfer no better than "
                        "naming the single most common partner. The drug prior transfers the targets of the most "
                        "similar known ligands (GtoPdb, then + 50k ChEMBL binders); the gene linker is trained over "
                        "all 593 cascades. Held-out entities are excluded from both.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, out, "13_new_links")


def fig_new_outcomes(out):
    """What better links are worth in outcomes."""
    drug = load("tasks/dqn_drug_*.json")
    gene = load("tasks/dqn_new_tcr_*.json")
    fig, axes = plt.subplots(1, 2, figsize=(W, H * 0.62), gridspec_kw={"width_ratios": [3, 2]})

    for ax, g, title in [(axes[0], "drug_new", "An unseen drug, unwired: only its structure says what it hits"),
                         (axes[1], "drug_new_seen", "A new chemotype for a mechanism seen in training")]:
        series = []
        for key, lab, c in DRUG_SETTINGS:
            ms, vss = zip(*[mean_over_seeds(drug, f"dqn_drug_{k}_{key}", lambda d, g=g: group(d, g)) for k, _ in CELL])
            series.append((lab.replace("\n", " "), list(ms), list(vss)))
        x = grouped_bars(ax, [lab for _, lab in CELL], series, [c for *_, c in DRUG_SETTINGS])
        base = [mean_over_seeds(drug, f"dqn_drug_{k}_chembl", lambda d, g=g: stop_rate(d, g))[0] for k, _ in CELL]
        baseline_marks(ax, x, base)
        rate_axis(ax, "ends in the right state")
        ax.set_title(title, fontsize=11.5)
    legend_below(fig, axes[0], ncol=5, y=-0.07)
    fig.suptitle("Drug outcomes follow the links where they were wrong, and stall where the policy is the limit",
                 fontsize=13, fontweight="bold", color=INK, y=1.01)
    fig.text(0.5, -0.18, "The insulin-receptor column is uninformative: no drug there blocks the target, so ignoring "
                         "the drug scores 1.00 (always-STOP 0.00 means STOP is never right). Test groups hold 4-20 "
                         "drugs, so two drugs move a bar by 0.1-0.25.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, out, "14_new_outcomes")


def fig_repeat(out):
    """The repeat-penalty sweep."""
    runs = load("repeat/dqn_*.json")
    pens = [1, 2, 5, 10]
    fig, axes = plt.subplots(1, 3, figsize=(W, H * 0.55))
    tasks = [("ko_tcr", "TCR knockouts", S1), ("mut_tgfb", "TGF-β mutations", S2)]
    for ax, (key, title) in zip(axes[:2], [("correct_rate", "Ends in the right state"),
                                           ("optimal_rate", "...by the shortest route")]):
        for t, lab, c in tasks:
            ms, vss = zip(*[mean_over_seeds(runs, f"dqn_{t}_r{p}", lambda d: group(d, "test", key)) for p in pens])
            ax.plot(pens, ms, "-o", color=c, lw=2, ms=8, label=lab, zorder=3)
            for p, vs in zip(pens, vss):
                for v in vs:
                    ax.scatter([p], [v], s=13, color=c, alpha=0.45, zorder=2)
        rate_axis(ax, "share of test scenarios")
        ax.set_xscale("log"); ax.set_xticks(pens); ax.set_xticklabels([f"-{p}" for p in pens])
        ax.set_xlabel("repeat penalty")
        ax.set_title(title, fontsize=11.5)
    ax = axes[2]
    for t, lab, c in tasks:
        stuck = []
        for p in pens:
            vs = [sum(r["end"] in ("repeat", "cap") for r in d["final"]["test"]["rows"])
                  for d in runs.get(f"dqn_{t}_r{p}", {}).values()]
            stuck.append(sum(vs))
        bars = ax.bar(np.arange(len(pens)) + (0.2 if t == "mut_tgfb" else -0.2), stuck, 0.36, color=c, label=lab,
                      zorder=3)
        bar_labels(ax, bars, fmt="{:.0f}", dy=0.03)
    ax.set_xticks(np.arange(len(pens))); ax.set_xticklabels([f"-{p}" for p in pens])
    ax.set_xlabel("repeat penalty"); ax.set_ylabel("episodes ending in a repeat loop")
    ax.set_ylim(0, 3.2); ax.set_yticks([0, 1, 2, 3]); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("Loops, both seeds pooled", fontsize=11.5)
    legend_below(fig, axes[0], ncol=2, y=-0.04)
    fig.suptitle("Repeat penalty: outcomes are within seed noise, but loops only disappear at -5",
                 fontsize=13, fontweight="bold", color=INK, y=1.02)
    fig.text(0.5, -0.13, "Repeating a reaction that already fired does nothing to the state. 2 seeds per point "
                         "(faint dots); the default was changed from -10 to -5 on this evidence.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, out, "15_repeat")


def fig_curves(out):
    """Learning curves: how much experience each task needs, and whether it converges."""
    fig, axes = plt.subplots(1, 3, figsize=(W, H * 0.5))
    panels = [
        (axes[0], "mut/dqn_*.json", [(f"dqn_{c}", lab) for c, lab in MUT[:4]], "test_correct",
         "Mutations, per cascade"),
        (axes[1], "tasks/dqn_cell_*.json", [(f"dqn_cell_{k}", lab) for k, lab in CELL], "line_test_correct",
         "Held-out cell lines"),
        (axes[2], "tasks/dqn_drug_*.json", [("dqn_drug_egfr_chembl", "EGFR"), ("dqn_drug_erbb2_chembl", "ERBB2"),
                                            ("dqn_drug_insr_chembl", "insulin receptor")], "drug_new_correct",
         "New drugs (pretrained prior + ChEMBL)"),
    ]
    for ax, pattern, names, key, title in panels:
        runs = load(pattern)
        for i, (name, lab) in enumerate(names):
            for seed, d in sorted(runs.get(name, {}).items()):
                xs = [c["transitions"] / 1000 for c in d["curve"]]
                ys = [c.get(key, np.nan) for c in d["curve"]]
                ax.plot(xs, ys, color=[S1, S2, S3, S4][i], lw=2 if seed == 0 else 1.2,
                        alpha=1 if seed == 0 else 0.5, label=lab if seed == 0 else None, zorder=3)
        rate_axis(ax, "held-out scenarios correct")
        ax.set_xlabel("environment transitions (thousands)")
        ax.set_title(title, fontsize=11.5)
        ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("Mutations and cell lines are learnt early; the drug task never settles",
                 fontsize=13, fontweight="bold", color=INK, y=1.03)
    fig.text(0.5, -0.06, "Solid = seed 0, faint = seed 1. 10k vector steps x 16 parallel envs; "
                         "evaluation every 1k steps on the held-out split.",
             ha="center", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, out, "16_curves")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="paper_files/figures")
    ap.add_argument("--only", default=None, help="substring of the figure name")
    a = ap.parse_args(argv)
    figs = [fig_arch, fig_mutation, fig_cellline, fig_new_links, fig_new_outcomes, fig_repeat, fig_curves]
    for f in figs:
        if a.only and a.only not in f.__name__:
            continue
        print(f.__name__)
        f(a.out)


if __name__ == "__main__":
    main()
