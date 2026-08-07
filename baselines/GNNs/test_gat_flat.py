"""
test_gat_flat.py — FISH GAT-flat benchmark: 6 conditions x N seeds.

Flattened (whole-graph) plain GAT, edge type ignored in message passing.
See test_gcn_flat.py for the sibling GCN runner; identical structure here
with --gat-heads added.

Conditions
----------
  {no-compartment, +compartment} x {regression, CORN, CORAL}

Usage
-----
    python test_gat_flat.py \\
        --biopax ../../data/biopax3/R-HSA-168256.xml \\
        --pathway-name Immune \\
        --epochs 200 \\
        --seeds 5
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from fish_gat_flat import FISHGATFlat, build_dataset, evaluate, train
from runner_common import (
    add_common_args, json_safe_write, load_and_featurise,
    load_pickled_graph, make_conditions,
    resolve_compartment_embeddings, resolve_device, set_seed, summary_table,
)

CONDITIONS = make_conditions()


def run_one(condition, data, seed, epochs, hidden, n_layers, lr, n_order_bins,
            device, gat_heads=4, verbose=False, compute_hits=False, smart_train=False,
            n_negatives=10, time_target="min_max", dropout=0.2, order_weight=1.0):
    set_seed(seed)
    model = FISHGATFlat(
        data, hidden=hidden, n_layers=n_layers, dropout=dropout,
        order_mode=condition.order_mode, n_order_bins=n_order_bins,
        use_compartment=condition.use_compartment,
        smart_negatives=smart_train, n_negatives=n_negatives, gat_heads=gat_heads,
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
    metrics["architecture"] = "gat_flat"
    metrics["use_compartment"] = condition.use_compartment
    metrics["order_mode"] = condition.order_mode
    metrics["time_target"] = time_target
    metrics["n_negatives"] = n_negatives
    metrics["smart_train"] = smart_train
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--gat-heads", type=int, default=4,
                        help="Attention heads per GATConv layer (min effective value is 4).")
    args = parser.parse_args()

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

    n_runs = len(CONDITIONS) * args.seeds
    print(f"[main] Running {len(CONDITIONS)} conditions x {args.seeds} seeds "
          f"= {n_runs} runs on device={device}")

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
        for condition in CONDITIONS:
            run_idx += 1
            print(f"\n[{run_idx}/{n_runs}] {condition.name}  seed={seed}")
            m = run_one(
                condition, data_for_mode[condition.order_mode], seed,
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
    print(f"SUMMARY: {args.pathway_name}, semi-inductive split, {args.seeds} seeds, GAT-flat")
    print("=" * 72)
    summary = summary_table(results, group_cols="condition")
    with pd.option_context("display.max_colwidth", 32, "display.width", 200):
        print(summary.to_string())


if __name__ == "__main__":
    main()
