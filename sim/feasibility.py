"""Phase 0: what a learned propagator has to beat, measured before any model.

A per-reaction state predictor looks easy to score well on and is easy to
score meaninglessly. Most single perturbations change almost nothing --
knocking out PTPRC costs zero reactions because the CD45/CD148 OR set covers
it, and 34 of 37 Gbeta/Ggamma subunit knockouts are fully vacuous for the
same reason -- so a model that simply echoes the wild-type state can look
accurate while having learned no propagation at all.

So this measures the baselines first:

``predict_wt``        echo the unperturbed state. Accuracy is high exactly to
                      the extent that perturbations do nothing; its recall on
                      changed reactions is 0 by construction.
``predict_majority``  always the commonest state (``fires``).
``changed_rate``      the share of (scenario, reaction) pairs whose state
                      differs from the wild type. This is the headroom, and
                      the denominator any reported gain should use.

The first two are the **same predictor** here, not two that happen to agree:
the wild type fires every one of the 8,608 reactions in all 593 cascades, so
echoing it *is* always answering ``fires``. Both measure 0.8722 over the four
cheap classes, which is the number to quote as "the score for doing nothing".

One trap in reading the per-class rows. The ``gof`` and ``agonise`` classes
pair their perturbation with a background knockout, because both are vacuous
alone -- every curated gain-of-function reaction already fires in the wild
type, and no single agonist changed anything in 103 channel cases. Their high
informative share is therefore mostly the *background* doing the work, not
the agonist or the variant. It is still the right prediction task, since the
model is given the whole perturbation, but the share is not evidence that
agonism does something the propagator can see.

and reports, per scenario class and per cascade, how many scenarios exist and
what share of them are informative at all. Classes that turn out to be
almost entirely vacuous are evaluation sets, not training signal -- the
conclusion already reached for gain-of-function by a different route.

    PYTHONPATH=. uv run --no-sync python -m sim.feasibility --kinds ko
    PYTHONPATH=. uv run --no-sync python -m sim.feasibility            # all five
    PYTHONPATH=. uv run --no-sync python -m sim.feasibility --shard 0 --n-shards 8
"""

from __future__ import annotations

import argparse
import collections
import csv
import time
from pathlib import Path

import networkx as nx

from reactome_graphs import scenarios as sc
from reactome_graphs.corpus import CASCADES, DISEASE, HPA, load_cascades, load_disease, load_expression

OUT = "results/sim_feasibility.csv"


def measure(C: nx.MultiDiGraph, specs: list[sc.Spec],
            disease: nx.MultiDiGraph | None = None) -> dict:
    """Counts for one cascade: per class, and the baselines over every pair."""
    rs = sc.reactions(C)
    wt = sc.wild_type(C)
    wt_vec = [wt.get(r) for r in rs]
    n_rx = len(rs)

    per: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    changed_per_scenario: dict[str, list[int]] = collections.defaultdict(list)
    states: collections.Counter = collections.Counter()
    confusion: collections.Counter = collections.Counter()

    for sp in specs:
        status = sp.run(C, disease)["status"]
        vec = [status.get(r) for r in rs]
        diff = sum(a != b for a, b in zip(vec, wt_vec))
        per[sp.kind]["scenarios"] += 1
        per[sp.kind]["informative"] += int(diff > 0)
        per[sp.kind]["pairs"] += n_rx
        per[sp.kind]["changed"] += diff
        changed_per_scenario[sp.kind].append(diff)
        for a, b in zip(vec, wt_vec):
            states[a] += 1
            confusion[(b, a)] += 1

    pairs = sum(per[k]["pairs"] for k in per)
    changed = sum(per[k]["changed"] for k in per)
    return {
        "cascade": C.graph["name"],
        "id": C.graph["id"],
        "n_reactions": n_rx,
        "n_genes": len(sc.cascade_genes(C)),
        "wt_fires": sum(v == sc.FIRES for v in wt_vec),
        "per_kind": {k: dict(v) for k, v in per.items()},
        "changed_hist": {k: v for k, v in changed_per_scenario.items()},
        "states": dict(states),
        "confusion": {f"{a}->{b}": n for (a, b), n in confusion.items()},
        "pairs": pairs,
        "changed": changed,
    }


def baselines(rows: list[dict]) -> dict:
    """The numbers a model is reported against, pooled over cascades."""
    pairs = sum(r["pairs"] for r in rows)
    changed = sum(r["changed"] for r in rows)
    states: collections.Counter = collections.Counter()
    for r in rows:
        states.update(r["states"])
    top = states.most_common(1)[0] if states else (None, 0)
    return {
        "pairs": pairs,
        "changed": changed,
        "changed_rate": changed / pairs if pairs else 0.0,
        # echoing the wild type is right on every unchanged pair and wrong on
        # every changed one; its recall on the changed pairs is 0.
        "predict_wt_accuracy": 1 - changed / pairs if pairs else 0.0,
        "predict_wt_changed_recall": 0.0,
        "predict_majority_state": top[0],
        "predict_majority_accuracy": top[1] / pairs if pairs else 0.0,
        "state_distribution": dict(states),
    }


def report(rows: list[dict]) -> dict:
    per: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rows:
        for k, v in r["per_kind"].items():
            per[k].update(v)
    out = {"cascades": len(rows), "per_kind": {k: dict(v) for k, v in per.items()},
           "baselines": baselines(rows)}

    b = out["baselines"]
    print(f"\ncascades {len(rows)}   "
          f"(scenario, reaction) pairs {b['pairs']:,}   changed {b['changed']:,} "
          f"({b['changed_rate']:.2%})")
    print("\n  BASELINES TO BEAT")
    print(f"    echo wild-type state      accuracy {b['predict_wt_accuracy']:.4f}   "
          "recall on changed 0.0000")
    print(f"    always '{b['predict_majority_state']}'{'':14s}accuracy "
          f"{b['predict_majority_accuracy']:.4f}")
    print(f"    state distribution        "
          + "  ".join(f"{k} {v:,}" for k, v in sorted(b["state_distribution"].items())))

    print(f"\n  {'class':10s} {'scenarios':>10s} {'informative':>12s} {'share':>8s} "
          f"{'pairs':>12s} {'changed':>10s} {'rate':>8s}")
    for k in sc.KINDS:
        if k not in per:
            continue
        v = per[k]
        share = v["informative"] / v["scenarios"] if v["scenarios"] else 0.0
        rate = v["changed"] / v["pairs"] if v["pairs"] else 0.0
        flag = "  (eval-only)" if k in sc.EVAL_ONLY else ""
        print(f"  {k:10s} {v['scenarios']:10,d} {v['informative']:12,d} {share:7.1%} "
              f"{v['pairs']:12,d} {v['changed']:10,d} {rate:7.2%}{flag}")
    return out


def save(rows: list[dict], summary: dict, path: str = OUT) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "key", "subkey", "value"])
        for k, v in summary["baselines"].items():
            if isinstance(v, dict):
                for a, b in sorted(v.items()):
                    w.writerow(["baseline", k, a, b])
            else:
                w.writerow(["baseline", k, "", v])
        for k, v in summary["per_kind"].items():
            for a, b in sorted(v.items()):
                w.writerow(["kind", k, a, b])
        for r in rows:
            for k, v in r["per_kind"].items():
                w.writerow(["cascade", r["cascade"], f"{k}_scenarios", v.get("scenarios", 0)])
                w.writerow(["cascade", r["cascade"], f"{k}_informative", v.get("informative", 0)])
                w.writerow(["cascade", r["cascade"], f"{k}_changed", v.get("changed", 0)])
            w.writerow(["cascade", r["cascade"], "n_reactions", r["n_reactions"]])
            w.writerow(["cascade", r["cascade"], "wt_fires", r["wt_fires"]])
    print(f"\nwrote {path}")


def merge(folder: str, out: str = OUT) -> dict:
    """Pool the per-shard CSVs an array job wrote back into one summary.

    Only the ``cascade`` rows are re-read: the ``baseline`` and ``kind`` rows
    of a shard describe that shard alone, so they are recomputed here over
    every cascade rather than summed, which would double-count the
    denominators.
    """
    per: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    seen: set[str] = set()
    paths = sorted(Path(folder).glob("shard_*.csv"))
    if not paths:
        raise SystemExit(f"no shard_*.csv under {folder}")
    for path in paths:
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                if row["section"] != "cascade":
                    continue
                seen.add(row["key"])
                kind, _, field = row["subkey"].rpartition("_")
                if kind:
                    per[kind][field] += int(float(row["value"]))
    summary = {"cascades": len(seen), "per_kind": {k: dict(v) for k, v in per.items()}}
    print(f"\nmerged {len(paths)} shards, {len(seen)} cascades")
    print(f"\n  {'class':10s} {'scenarios':>10s} {'informative':>12s} {'share':>8s} "
          f"{'changed':>10s}")
    for k in sc.KINDS:
        if k not in per:
            continue
        v = per[k]
        share = v["informative"] / v["scenarios"] if v["scenarios"] else 0.0
        print(f"  {k:10s} {v['scenarios']:10,d} {v['informative']:12,d} {share:7.1%} "
              f"{v['changed']:10,d}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "key", "subkey", "value"])
        w.writerow(["merged", "cascades", "", len(seen)])
        for k, v in summary["per_kind"].items():
            for a, b in sorted(v.items()):
                w.writerow(["kind", k, a, b])
    print(f"\nwrote {out}")
    return summary


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--merge", default=None, metavar="DIR",
                   help="pool an array job's shard_*.csv instead of measuring")
    p.add_argument("--kinds", nargs="+", default=list(sc.KINDS), choices=list(sc.KINDS))
    p.add_argument("--cascades", default=CASCADES)
    p.add_argument("--disease", default=DISEASE)
    p.add_argument("--hpa", default=HPA)
    p.add_argument("--limit", type=int, default=None, help="first N cascades (smoke test)")
    p.add_argument("--max-per-kind", type=int, default=None, help="subsample each class")
    p.add_argument("--n-lines", type=int, default=None, help="cap HPA cell lines")
    p.add_argument("--n-background", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=OUT)
    a = p.parse_args(argv)

    if a.merge:
        return merge(a.merge, a.out)

    Cs = load_cascades(a.cascades)
    Cs.sort(key=lambda C: C.graph["name"])
    if a.limit:
        Cs = Cs[: a.limit]
    Cs = [C for i, C in enumerate(Cs) if i % a.n_shards == a.shard]
    expr = load_expression(a.hpa, a.n_lines) if "context" in a.kinds else None
    dis = load_disease(a.disease) if "gof" in a.kinds else {}

    rows, t0 = [], time.perf_counter()
    for i, C in enumerate(Cs):
        D = dis.get(C.graph["id"])
        specs = sc.build(C, a.kinds, expression=expr, n_background=a.n_background,
                         seed=a.seed, max_per_kind=a.max_per_kind, disease=D)
        rows.append(measure(C, specs, D))
        if (i + 1) % 25 == 0 or i + 1 == len(Cs):
            el = time.perf_counter() - t0
            print(f"  {i + 1}/{len(Cs)} cascades  {el:6.1f}s  "
                  f"({el / (i + 1):.2f}s each)", flush=True)

    summary = report(rows)
    save(rows, summary, a.out)
    return summary


if __name__ == "__main__":
    main()
