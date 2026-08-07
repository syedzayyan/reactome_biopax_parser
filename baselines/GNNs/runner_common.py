"""
runner_common.py — CLI helpers shared by the 5 new FISH baseline runners
(test_rgcn_temporal.py, test_gcn_temporal.py, test_gat_temporal.py,
test_gcn_flat.py, test_gat_flat.py).

Factored out of test.py's near-identical loader/seed/CLI/summary boilerplate
(the ~20 flags and helpers that don't depend on which architecture is being
benchmarked) so the 5 new runners aren't ~400 lines of copy-paste each.
test.py / test_tgat.py themselves are left untouched — this module is only
consumed by the new runners.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ── condition definition (shared by all 5 new runners) ─────────────────────
#
# Unlike test.py's Condition (which also sweeps architecture/time_encoding),
# architecture is fixed per new runner (implied by which model class it
# imports) and none of the 5 new models support time_encoding (see each
# model's module docstring), so the grid here is just
# {use_compartment} x {order_mode} = 6 conditions.


@dataclass
class Condition:
    name: str
    use_compartment: bool
    order_mode: str            # 'regression' | 'corn' | 'coral'

    @property
    def loss_weights(self) -> tuple[float, float, float]:
        # CORAL loss is on a much larger scale than CORN/MSE; down-weight so
        # the multi-task sum isn't dominated by ordering for CORAL alone.
        if self.order_mode == "coral":
            return (1.0, 1.0, 1.0 / 20)
        return (1.0, 1.0, 1.0)


def make_conditions() -> list[Condition]:
    conditions = []
    for comp in (False, True):
        for decoder in ("regression", "corn", "coral"):
            name = (f"+c {decoder}" if comp else decoder)
            conditions.append(Condition(name=name, use_compartment=comp, order_mode=decoder))
    return conditions


# ── pathway loading ─────────────────────────────────────────────────────────


def load_and_featurise(
    biopax_path: str,
    reaction_partners: bool,
    include_complexes: bool,
    esm_device: str = "cpu",
):
    """Parse and featurise a BioPAX file once. Returns the prepared networkx graph."""
    from reactome_graphs import NodeFeaturiser, ReactomeBioPAX

    parser = ReactomeBioPAX(uniprot_accession_num=True)
    G = parser.parse_biopax_into_networkx(
        biopax_path,
        reaction_partners=reaction_partners,
        include_complexes=include_complexes,
    )
    featuriser = NodeFeaturiser(G, xref_dict={}, parser=parser,
                                protein_model_device=esm_device)
    featuriser.download_and_store()
    featuriser.featurise()
    return G


def load_pickled_graph(pickle_path: str):
    """Alternative loader for an already parsed + featurised pickle."""
    import pickle
    with open(pickle_path, "rb") as fh:
        return pickle.load(fh)


ANC2VEC_COMMIT = "d828ad7ce9606e98cd349a5c48d6fc825edcf4c1"
ANC2VEC_URL = (
    f"https://raw.githubusercontent.com/aedera/anc2vec/{ANC2VEC_COMMIT}"
    "/anc2vec/data/embeddings.npz"
)


def ensure_go_embeddings(cache_dir: str = ".cache/go_embeddings") -> Path:
    """
    Download (once) and cache pretrained Gene Ontology term embeddings from
    anc2vec (Edera et al. 2022, MIT licensed) — 200-dim structural embeddings
    trained on GO's ancestor relationships, pinned to a fixed commit so the
    vectors don't silently change under us.

    We fetch just the raw embeddings.npz data file rather than `pip install
    anc2vec`, since importing that package pulls in a pinned old TensorFlow
    (<2.5) purely to expose an unpickling helper we don't need.

    Caveat: these vectors were built from GO release 2020-10-06, so any GO
    term added or renamed after that date won't be in the table and will
    fall back to a zero vector wherever it's looked up (build_dataset() in
    fish_rgcn.py logs the match rate so this is visible, not silent). Core
    cellular-compartment terms (cytosol, nucleus, membrane, ...) are old and
    stable, so in practice this mostly matters for newer/obscure GO terms.

    Returns the path to a converted .npz with 'keys'/'vectors' arrays, the
    same schema load_compartment_embeddings() already expects.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    out_path = cache / "go_anc2vec_embeddings.npz"
    if out_path.exists():
        return out_path

    import requests

    raw_path = cache / "anc2vec_embeddings_raw.npz"
    print(f"[GO] Downloading pretrained anc2vec GO embeddings from {ANC2VEC_URL}")
    r = requests.get(ANC2VEC_URL, timeout=60)
    r.raise_for_status()
    raw_path.write_bytes(r.content)

    embds = np.load(raw_path, allow_pickle=True)["embds"].item()
    keys = np.array(list(embds.keys()))
    vectors = np.stack(list(embds.values())).astype(np.float32)
    np.savez(out_path, keys=keys, vectors=vectors)
    raw_path.unlink()
    print(f"[GO] Cached {len(keys)} GO term embeddings (dim={vectors.shape[1]}) -> {out_path}")
    return out_path


def resolve_compartment_embeddings(args: argparse.Namespace) -> dict | None:
    """
    Turns the --compartment-embeddings / --go-embeddings CLI flags into a
    loaded {key: vector} dict, or None if neither was requested.

    --compartment-embeddings <path> always wins if given. --go-embeddings is
    the "just turn it on" shortcut: auto-downloads/caches pretrained anc2vec
    GO term embeddings and uses those.
    """
    if args.compartment_embeddings:
        print(f"[main] Loading compartment embeddings from {args.compartment_embeddings}")
        return load_compartment_embeddings(args.compartment_embeddings)
    if getattr(args, "go_embeddings", False):
        path = ensure_go_embeddings()
        print(f"[main] Loading pretrained GO (anc2vec) embeddings from {path}")
        return load_compartment_embeddings(str(path))
    return None


def load_compartment_embeddings(path: str) -> dict:
    """
    Load compartment embeddings (e.g. GO2Vec) from disk.

    Accepts:
      .npz file with arrays 'keys' (1D str/bytes) and 'vectors' (2D float).
      .pkl pickle file containing a dict {key_str -> np.ndarray}.
      .tsv with one row per term: `key\\tv1\\tv2\\t...\\tvD`.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npz":
        npz = np.load(p, allow_pickle=False)
        if "keys" not in npz or "vectors" not in npz:
            raise ValueError(f"{path}: .npz must contain 'keys' and 'vectors' arrays.")
        keys = [k.decode() if isinstance(k, bytes) else str(k) for k in npz["keys"]]
        vectors = npz["vectors"].astype(np.float32)
        return {k: vectors[i] for i, k in enumerate(keys)}
    if suffix in (".pkl", ".pickle"):
        import pickle
        with open(p, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: pickle must contain a dict.")
        return {k: np.asarray(v, dtype=np.float32) for k, v in obj.items()}
    if suffix in (".tsv", ".txt"):
        out = {}
        with open(p) as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                key, *vals = parts
                out[key] = np.asarray(vals, dtype=np.float32)
        return out
    raise ValueError(f"Unrecognised compartment-embeddings file type: {suffix}")


# ── seeding / device ────────────────────────────────────────────────────────


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    """Explicit --device wins; then --gpu/--cpu shortcuts; else auto-detect."""
    if args.gpu and args.cpu:
        parser.error("Cannot pass --gpu and --cpu together.")
    if args.device is not None:
        return args.device
    if args.gpu:
        if not torch.cuda.is_available():
            parser.error("--gpu requested but torch.cuda.is_available() is False.")
        return "cuda"
    if args.cpu:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── CLI arguments shared by every new runner ────────────────────────────────


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """
    Adds the ~20 flags identical across all 5 new runners. Each runner adds
    its own architecture-specific flags on top (e.g. --gat-heads,
    --granularities) after calling this.
    """
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--biopax", help="Path to a .xml/.owl BioPAX Level 3 file")
    src.add_argument("--pickle", help="Path to a pre-parsed and featurised pickle")
    parser.add_argument("--pathway-name", default="Pathway")
    parser.add_argument("--reaction-partners", action="store_true")
    parser.add_argument(
        "--no-complexes", action="store_true",
        help="Pass include_complexes=False to the parser."
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n-order-bins", type=int, default=20)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--order-weight", type=float, default=1.0,
        help="Weight on the order loss in the multi-task sum."
    )
    parser.add_argument(
        "--time-target", default="min_max",
        choices=["min_max", "log_min_max", "rank"],
        help="Transform applied to raw step times before computing the "
             "regression target for the order head. Only affects "
             "order_mode=regression conditions; CORN/CORAL use quantile "
             "bins regardless."
    )
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of seeds; sweeps 0..seeds-1.")
    parser.add_argument("--device", default=None,
                        help="Override device: cuda | cuda:0 | cpu | mps. "
                             "Default: auto-detect (cuda > mps > cpu).")
    parser.add_argument("--gpu", action="store_true",
                        help="Shortcut: force CUDA if available, error if not.")
    parser.add_argument("--cpu", action="store_true",
                        help="Shortcut: force CPU.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-epoch losses for each run.")
    parser.add_argument(
        "--hits", action="store_true",
        help="Also compute Hits@K (K=1, 10, 100) against all-nodes and "
             "type-matched candidate pools. Expensive."
    )
    parser.add_argument(
        "--smart-train", action="store_true",
        help="Train the existence head with type-matched negatives instead "
             "of uniform random negatives."
    )
    parser.add_argument(
        "--n-negatives", type=int, default=10,
        help="Number of negative samples per positive during training."
    )
    parser.add_argument("--out-json", default="results.json")
    parser.add_argument("--out-csv", default="results.csv")
    parser.add_argument(
        "--compartment-embeddings", default=None,
        help="Path to a .npz/.pkl/.tsv of compartment embeddings (e.g. GO2Vec). "
             "When omitted, a one-hot per compartment vocab is used instead."
    )
    parser.add_argument(
        "--go-embeddings", action="store_true",
        help="Use pretrained anc2vec Gene Ontology term embeddings for the "
             "compartment features, auto-downloaded and cached on first use. "
             "Shortcut for --compartment-embeddings <auto-downloaded anc2vec "
             "file>; ignored if --compartment-embeddings is also given."
    )
    parser.add_argument(
        "--split-cache", default=None,
        help="Path to a JSON file caching the semi-inductive split per seed, "
             "shared across model scripts so they all see identical splits."
    )


# ── output ───────────────────────────────────────────────────────────────────


def json_safe_write(results: list[dict], out_json: str, out_csv: str) -> None:
    json_safe = []
    for r in results:
        r_clean = {
            k: (v if not isinstance(v, (np.floating, np.integer)) else float(v))
            for k, v in r.items()
        }
        json_safe.append(r_clean)
    with open(out_json, "w") as fh:
        json.dump(json_safe, fh, indent=2)
    pd.DataFrame(results).to_csv(out_csv, index=False)


def summary_table(results: list[dict], group_cols: list[str] | str = "condition") -> pd.DataFrame:
    """
    Mean +/- std per metric, grouped by `group_cols` (a single column name
    or a list, e.g. ["condition", "n_snapshots"] for the temporal runners'
    granularity sweep — the FISH analogue of the TGM paper's Table 6).
    """
    df = pd.DataFrame(results)
    metric_cols = [
        "exist_auc",
        "exist_auc_smart",
        "mrr", "mrr_type",
        "hits_at_1", "hits_at_10", "hits_at_100",
        "hits_at_1_type", "hits_at_10_type", "hits_at_100_type",
        "type_macro_auc",
        "type_top1",
        "order_spearman",
        "order_pairwise_acc",
        "ind_exist_auc",
        "ind_exist_auc_smart",
        "ind_mrr", "ind_mrr_type",
        "ind_hits_at_1", "ind_hits_at_10", "ind_hits_at_100",
        "ind_hits_at_1_type", "ind_hits_at_10_type", "ind_hits_at_100_type",
    ]
    metric_cols = [c for c in metric_cols if c in df.columns]

    grouped = df.groupby(group_cols, sort=False)[metric_cols]
    means = grouped.mean()
    stds = grouped.std()
    out = pd.DataFrame(index=means.index)
    for col in metric_cols:
        out[col] = [
            f"{m:+.3f} ± {s:.3f}" if "spearman" in col or "rho" in col
            else f"{m:.3f} ± {s:.3f}"
            for m, s in zip(means[col], stds[col])
        ]
    return out
