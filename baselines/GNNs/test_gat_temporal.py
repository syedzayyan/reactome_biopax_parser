"""
test_gat_temporal.py — FISH GAT-temporal (DTDG/snapshot-recurrent) benchmark:
6 conditions x N granularities x N seeds.

Fully homogeneous (edge-type-ignoring) GAT inside the same DTDG scaffold as
test_rgcn_temporal.py / test_gcn_temporal.py — see those files for the
granularity-sweep rationale (arXiv 2510.07586 Table 6) and the
edge-type-homogeneity rationale.

Conditions
----------
  {no-compartment, +compartment} x {regression, CORN, CORAL}
  x granularities in --granularities (default 5,20,50)

Usage
-----
    python test_gat_temporal.py \\
        --biopax ../../data/biopax3/R-HSA-168256.xml \\
        --pathway-name Immune \\
        --epochs 200 \\
        --seeds 5 \\
        --granularities 5,20,50
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from fish_gat_temporal import FISHGATTemporal, build_dataset, evaluate, train
from runner_common import (
    add_common_args, json_safe_write, load_and_featurise,
    load_pickled_graph, make_conditions,
    resolve_compartment_embeddings, resolve_device, set_seed, summary_table,
)

CONDITIONS = make_conditions()


def run_one(condition, data, seed, n_snapshots, snapshot_mode, epochs, hidden,
            n_layers, lr, n_order_bins, device, gat_heads=4, verbose=False,
            compute_hits=False, smart_train=False, n_negatives=10,
            time_target="min_max", dropout=0.2, order_weight=1.0):
    set_seed(seed)
    model = FISHGATTemporal(
        data, hidden=hidden, n_layers=n_layers, dropout=dropout,
        order_mode=condition.order_mode, n_order_bins=n_order_bins,
        use_compartment=condition.use_compartment,
        smart_negatives=smart_train, n_negatives=n_negatives,
        n_snapshots=n_snapshots, snapshot_mode=snapshot_mode, gat_heads=gat_heads,
    )
    base_lw = condition.loss_weights
    effective_lw = (base_lw[0], base_lw[1], base_lw[2] * order_weight)
    start = time.time()
    train(
        model, data, epochs=epochs, lr=lr, loss_weights=effective_lw,
        device=device, log_every=epochs if not verbose else max(epochs // 10, 1),
    )
    metrics = evaluate(model, data, device=device, seed=seed, compute_hits=compute_hits)
    metrics["seconds"] = round(time.time() - start, 1)
    metrics["seed"] = seed
    metrics["condition"] = condition.name
    metrics["architecture"] = "gat_temporal"
    metrics["use_compartment"] = condition.use_compartment
    metrics["order_mode"] = condition.order_mode
    metrics["time_target"] = time_target
    metrics["n_negatives"] = n_negatives
    metrics["smart_train"] = smart_train
    metrics["n_snapshots"] = n_snapshots
    metrics["snapshot_mode"] = snapshot_mode
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument(
        "--granularities", default="5,20,50",
        help="Comma-separated list of --n-snapshots values to sweep."
    )
    parser.add_argument(
        "--snapshot-mode", default="uniform_width",
        choices=["uniform_width", "quantile"],
    )
    parser.add_argument("--gat-heads", type=int, default=4,
                        help="Attention heads per GATConv layer (min effective value is 4).")
    args = parser.parse_args()
    granularities = [int(x) for x in args.granularities.split(",")]

    device = resolve_device(args, parser)
    print(f"[main] Using device={device}")

    print(f"[main] Loading {args.pathway_name}")
    if args.biopax:
        G = load_and_featurise(
            args.biopax, reaction_partners=args.reaction_partners,
            include_complexes=not args.no_complexes, esm_device=device,
        )
    else:
        G = load_pickled_graph(args.pickle)
    print(f"[main] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    compartment_embeddings = resolve_compartment_embeddings(args)

    n_runs = len(CONDITIONS) * len(granularities) * args.seeds
    print(f"[main] Running {len(CONDITIONS)} conditions x {len(granularities)} "
          f"granularities x {args.seeds} seeds = {n_runs} runs on device={device}")

    order_modes = list(dict.fromkeys(c.order_mode for c in CONDITIONS))

    results = []
    run_idx = 0
    for seed in range(args.seeds):
        data_for_mode = {
            mode: build_dataset(
                G, split="semi_inductive", order_mode=mode,
                n_order_bins=args.n_order_bins,
                compartment_embeddings=compartment_embeddings,
                time_target=args.time_target, split_cache=args.split_cache, seed=seed,
            )
            for mode in order_modes
        }
        for n_snap in granularities:
            for condition in CONDITIONS:
                run_idx += 1
                print(f"\n[{run_idx}/{n_runs}] {condition.name}  "
                      f"n_snapshots={n_snap}  seed={seed}")
                m = run_one(
                    condition, data_for_mode[condition.order_mode], seed,
                    n_snapshots=n_snap, snapshot_mode=args.snapshot_mode,
                    epochs=args.epochs, hidden=args.hidden, n_layers=args.n_layers,
                    lr=args.lr, n_order_bins=args.n_order_bins, device=device,
                    gat_heads=args.gat_heads, verbose=args.verbose, compute_hits=args.hits,
                    smart_train=args.smart_train, n_negatives=args.n_negatives,
                    time_target=args.time_target, dropout=args.dropout,
                    order_weight=args.order_weight,
                )
                print(
                    f"  exist={m['exist_auc']:.3f}/{m.get('exist_auc_smart', float('nan')):.3f}  "
                    f"type_top1={m['type_top1']:.3f}  order_rho={m['order_spearman']:+.3f}  "
                    f"pair_acc={m['order_pairwise_acc']:.3f}  ({m['seconds']}s)"
                )
                results.append(m)

    json_safe_write(results, args.out_json, args.out_csv)
    print(f"\n[main] Wrote {args.out_json} and {args.out_csv}")

    print("\n" + "=" * 72)
    print(f"SUMMARY: {args.pathway_name}, semi-inductive split, {args.seeds} seeds, "
          f"GAT-temporal, granularities={granularities}")
    print("=" * 72)
    summary = summary_table(results, group_cols=["condition", "n_snapshots"])
    with pd.option_context("display.max_colwidth", 32, "display.width", 200):
        print(summary.to_string())


if __name__ == "__main__":
    main()
