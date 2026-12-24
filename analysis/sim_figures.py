"""
Figures 30-32: the learned propagator against the simulator it was fitted to.

    PYTHONPATH=. python analysis/sim_figures.py

Reads the HPC output -- `results/sim_feasibility/shard_*.csv` (Phase 0) and
`results/sim/*.json` (the training grid) -- and writes into
paper_files/figures/. Both input directories are gitignored run output.

30  what `context` does to the task. Without cell context the trivial
    "everything fires" predictor is right 87% of the time; with it, 59%.
31  test accuracy against that predictor, per split and architecture. The
    three splits do NOT test the same thing: only the cascade split contains
    context scenarios, which is why its baseline sits so much lower.
32  accuracy by graph distance from the perturbed node. This is the propagation
    horizon: near the perturbation the model is almost exact, and it decays
    with every hop.
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import pathlib

from analysis.figstyle import (AXIS, CRIT, GOOD, GRID, INK, INK2, MUTED, S1, S2, S3, S4,
                               SURFACE, W, H, bar_labels, plt, save)

FEAS = "results/sim_feasibility"
RUNS = "results/sim"
OUT = pathlib.Path("paper_files/figures")

ARCHS = ["fixed:2", "fixed:4", "fixed:8", "recurrent:2", "recurrent:4",
         "recurrent:8", "recurrent:16"]
SPLITS = ["cascade", "gene", "target"]


# ---------------------------------------------------------------- loading
def feasibility(path: str = FEAS) -> dict:
    """Pooled Phase 0 counts: totals, per class, per state."""
    tot: collections.Counter = collections.Counter()
    states: collections.Counter = collections.Counter()
    kinds: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    shards = sorted(glob.glob(f"{path}/shard_*.csv"))
    for f in shards:
        for r in csv.DictReader(open(f)):
            if r["section"] == "baseline":
                if r["key"] in ("pairs", "changed"):
                    tot[r["key"]] += int(float(r["value"]))
                elif r["key"] == "state_distribution":
                    states[r["subkey"]] += int(float(r["value"]))
            elif r["section"] == "kind":
                kinds[r["key"]][r["subkey"]] += int(float(r["value"]))
    return {"shards": len(shards), "totals": tot, "states": states, "kinds": kinds}


def runs(path: str = RUNS) -> dict[tuple[str, str], list[dict]]:
    """``{(arch, split): [test metrics per seed]}``."""
    out: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{path}/*.json")):
        d = json.load(open(f))
        c = d.get("config", {})
        mode, depth = c.get("mode"), c.get("depth")   # explicit; n_steps is 8 even for fixed
        split = c.get("split")
        if mode and depth and split:
            t = dict(d["test"])
            t["_complete"] = d.get("complete", True)
            out[(f"{mode}:{depth}", split)].append(t)
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- figures
def fig30(feas: dict, R: dict, out: pathlib.Path):
    """What cell context does to the task."""
    k = feas["kinds"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(W, H * 0.62),
                                        gridspec_kw={"width_ratios": [1, 1.25, 1]})

    # Scenario counts per class, log scale: context dwarfs the rest.
    order = ["ko", "gof", "inhibit", "agonise", "context"]
    vals = [k[c]["scenarios"] for c in order]
    bars = ax1.bar(order, vals, color=[MUTED] * 4 + [S1], width=0.68)
    ax1.set_yscale("log")
    ax1.set_title("Scenarios per class")
    ax1.set_ylabel("scenarios (log)")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}",
                 ha="center", fontsize=8.5, color=INK2)
    ax1.tick_params(axis="x", rotation=30)
    ax1.set_ylim(top=max(vals) * 4)

    # The baseline with and without context, computed like-for-like on the same
    # held-out test sets (the feasibility shards record `changed` per class but
    # not `pairs`, so the split has to come from the runs' by_kind breakdown).
    tot_pairs = feas["totals"]["pairs"]
    agg: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for (arch, split), tests in R.items():
        if split != "cascade" or not arch.endswith(":4"):
            continue
        for t in tests:
            for kind, m in t.get("by_kind", {}).items():
                agg[kind][0] += m["pairs"]
                agg[kind][1] += m["changed"]
    allp = sum(v[0] for v in agg.values())
    allc = sum(v[1] for v in agg.values())
    nop = sum(v[0] for kk, v in agg.items() if kk != "context")
    noc = sum(v[1] for kk, v in agg.items() if kk != "context")
    labels = ["four classes\n(no context)", "all five\n(with context)"]
    acc = [1 - noc / nop, 1 - allc / allp]
    bars = ax2.bar(labels, acc, color=[MUTED, CRIT], width=0.52)
    ax2.axhline(0.5, color=AXIS, lw=1, ls=":")
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel("accuracy of \u201ceverything fires\u201d")
    ax2.set_title("The trivial predictor")
    bar_labels(ax2, bars, fmt="{:.3f}")
    ax2.grid(axis="y", color=GRID, lw=0.7)
    ax2.set_axisbelow(True)

    # State distribution: blocked is vanishingly rare, so it is really 3-class.
    st = feas["states"]  # noqa: F841  (also used in the caption below)
    names = ["fires", "absent", "cut", "blocked"]
    vals = [st.get(n, 0) for n in names]
    bars = ax3.barh(names[::-1], vals[::-1], color=[CRIT, S3, S2, S1][::-1], height=0.6)
    ax3.set_xscale("log")
    ax3.set_title("Reaction states")
    ax3.set_xlabel("(scenario, reaction) pairs (log)")
    for b, v in zip(bars, vals[::-1]):
        ax3.text(v * 1.3, b.get_y() + b.get_height() / 2, f"{v:,}",
                 va="center", fontsize=8.5, color=INK2)
    ax3.set_xlim(right=max(vals) * 12)

    fig.suptitle("Cell context is what makes predicting the simulator a real problem",
                 fontsize=14, fontweight="bold", color=INK, y=0.99)
    fig.text(0.5, 0.005,
             f"Phase 0: {feas['shards']} shards, {tot_pairs:,} (scenario, reaction) pairs. "
             f"The two baselines are measured on the same held-out cascades "
             f"({allp:,} test pairs), so they are like-for-like. `blocked` occurs "
             f"{st.get('blocked', 0)} times in {tot_pairs/1e6:.1f}M, leaving an "
             "effectively three-class problem.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, out, "30_sim_feasibility")


def fig31(R: dict, out: pathlib.Path):
    """Accuracy against the do-nothing predictor, per split."""
    fig, axes = plt.subplots(1, 3, figsize=(W, H * 0.6), sharey=True)
    for ax, split in zip(axes, SPLITS):
        present = [a for a in ARCHS if (a, split) in R]
        accs = [_mean([t["accuracy"] for t in R[(a, split)]]) for a in present]
        nseed = [len(R[(a, split)]) for a in present]
        wt = _mean([t["wt_accuracy"] for a in present for t in R[(a, split)]])
        cols = [S1 if a.startswith("fixed") else S3 for a in present]
        bars = ax.bar(range(len(present)), accs, color=cols, width=0.66)
        ax.axhline(wt, color=CRIT, lw=1.6, ls="--")
        ax.text(-0.45, wt + 0.015, f"everything fires  {wt:.3f}",
                ha="left", fontsize=8.5, color=CRIT)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([a.replace(":", "\n") for a in present], fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.set_title(f"held-out {split}")
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for b, v, n in zip(bars, accs, nseed):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                    ha="center", fontsize=8.5, color=INK2)
            if n < 3:
                ax.text(b.get_x() + b.get_width() / 2, 0.03, f"{n} seed",
                        ha="center", fontsize=7.5, color=MUTED)
    axes[0].set_ylabel("test accuracy")
    fig.suptitle("Only the held-out-cascade split contains cell context, and only there "
                 "does the model clearly win",
                 fontsize=14, fontweight="bold", color=INK, y=0.99)
    fig.text(0.5, 0.005,
             "Blue fixed-depth, green weight-tied recurrent. The held-out-gene and "
             "held-out-target splits contain no context scenarios at all, so their "
             "baseline is the easy 0.86 one; the model matches it but does not beat it.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    save(fig, out, "31_sim_accuracy")


BANDS = [(0, 1), (2, 3), (4, 6), (7, 10), (11, 15), (16, 26), (27, 99)]
BAND_LABELS = ["0-1", "2-3", "4-6", "7-10", "11-15", "16-26", "27+"]


def _by_band(tests: list[dict]) -> tuple[list[float | None], list[int]]:
    """Pair-weighted accuracy per depth band, pooled over seeds."""
    agg: dict[int, list[int]] = collections.defaultdict(lambda: [0, 0])
    for t in tests:
        for d, m in t.get("by_depth", {}).items():
            agg[int(d)][0] += round(m["accuracy"] * m["pairs"])
            agg[int(d)][1] += m["pairs"]
    accs, pairs = [], []
    for lo, hi in BANDS:
        c = sum(agg[d][0] for d in agg if lo <= d <= hi)
        n = sum(agg[d][1] for d in agg if lo <= d <= hi)
        accs.append(c / n if n else None)
        pairs.append(n)
    return accs, pairs


def fig32(R: dict, out: pathlib.Path):
    """Accuracy by distance from the perturbation: a receptive-field cliff."""
    fig, ax = plt.subplots(figsize=(W * 0.78, H * 0.62))
    picks = [("fixed:4", S1), ("recurrent:4", S3), ("recurrent:8", S2)]
    x = range(len(BANDS))
    width = 0.26
    for i, (arch, colour) in enumerate(picks):
        key = (arch, "cascade")
        if key not in R:
            continue
        accs, pairs = _by_band(R[key])
        xs = [j + (i - 1) * width for j in x]
        bars = ax.bar([xj for xj, a in zip(xs, accs) if a is not None],
                      [a for a in accs if a is not None],
                      width=width, color=colour,
                      label=f"{arch}  ({len(R[key])} seed"
                            f"{'s' if len(R[key]) > 1 else ''})")
        for b, a in zip(bars, [a for a in accs if a is not None]):
            ax.text(b.get_x() + b.get_width() / 2, a + 0.012, f"{a:.2f}",
                    ha="center", fontsize=7.5, color=INK2, rotation=90)

    wt = _mean([t["wt_accuracy"] for a in ARCHS if (a, "cascade") in R
                for t in R[(a, "cascade")]])
    ax.axhline(wt, color=CRIT, lw=1.4, ls="--")
    ax.text(len(BANDS) - 0.5, wt - 0.055, f"everything fires  {wt:.3f}",
            ha="right", fontsize=9, color=CRIT)

    # The cliff: where the depth-4 models run out of receptive field.
    ax.axvline(1.5, color=MUTED, lw=1, ls=":")
    ax.text(1.62, 0.30, "beyond 4 hops a depth-4 model\ncannot see the perturbation",
            fontsize=9.5, color=INK2)

    _, pairs = _by_band(R[("fixed:4", "cascade")])
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{l}\n{p:,}" for l, p in zip(BAND_LABELS, pairs)], fontsize=9)
    ax.set_xlabel("hops from the perturbed node  /  test pairs in the band")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9.5, loc="lower left", ncol=1)
    ax.set_title("Not distance decay but a receptive-field cliff: 8 steps removes it",
                 fontsize=13)
    fig.text(0.5, 0.005,
             "Held-out cascades, pair-weighted within each band. Every model is near-exact "
             "within 3 hops. The depth-4 models then fall to ~0.79 and stay flat; doubling to "
             "8 recurrent steps holds ~0.92 all the way out. Only the depth-4 models reach "
             "the 27+ band, on 9,384 pairs, where both collapse.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out, "32_sim_horizon")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--feasibility", default=FEAS)
    ap.add_argument("--runs", default=RUNS)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    feas = feasibility(a.feasibility)
    R = runs(a.runs)
    if not feas["shards"]:
        raise SystemExit(f"no shard_*.csv in {a.feasibility}")
    if not R:
        raise SystemExit(f"no run JSON in {a.runs}")
    part = sum(1 for v in R.values() for t in v if not t.get("_complete", True))
    print(f"{feas['shards']} feasibility shards, "
          f"{sum(len(v) for v in R.values())} runs over {len(R)} configurations"
          + (f"  -- {part} cancelled before finishing, numbers from fewer epochs"
             if part else ""))
    fig30(feas, R, out)
    fig31(R, out)
    fig32(R, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
