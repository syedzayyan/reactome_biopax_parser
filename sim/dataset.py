"""Phase 1: (cascade, perturbation) -> per-reaction state, as tensors.

One example is a cascade graph plus a perturbation, and its label is the
state of every healthy reaction under that perturbation:
``fires`` / ``absent`` / ``blocked`` / ``cut``. The graph is shared across a
cascade's examples; only the perturbation block and the labels change.

**Node features.** A static block (node type, event type, location, modified)
and a perturbation block, both following ``rl.graph_obs`` so the two agents
see the same thing:

    absent      a leaf entity knocked out, or not expressed in the cell line
    v_blocked   a reaction a loss-of-function variant removes
    v_forced    a reaction a gain-of-function variant drives
    ag_forced   a reaction an agonist drives
    supplied    an entity whose slot an agonist fills

Only the *leaf* perturbation is given, never its consequence. Whether a
complex downstream is lost, and so which reactions still fire, is the whole
question -- handing the model ``presence`` would be handing it the answer.

**Splits.** The fit itself is circular: a model trained and tested on the
same cascade rediscovers the propagator it was fitted to, as the round-1 rule
bandit did at F1 1.0. Three splits, none of which admit that:

    cascade    held-out pathways -- logic never seen
    gene       held-out perturbed genes within seen pathways
    target     held-out drug target sets (the ``inhibit`` class)

``gof`` is never in a training split; see ``scenarios.EVAL_ONLY``.

**The leak to avoid.** Do not drop the edges of a perturbed node per
scenario. Its neighbours lose a message in that scenario only, which is
visible, and an earlier link-prediction head drove its loss to 0 by step
1,000 with no node features at all. Perturbation here is a *feature*, never
a change of wiring.

    PYTHONPATH=. uv run --no-sync python -m sim.dataset --limit 20 --out data/sim/smoke
    PYTHONPATH=. uv run --no-sync python -m sim.dataset --shard 0 --n-shards 16 --out data/sim/full
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import networkx as nx
import numpy as np

from reactome_graphs import scenarios as sc
from reactome_graphs.corpus import CASCADES, DISEASE, HPA, load_cascades, load_disease, load_expression
from reactome_graphs.features import PERTURB, edge_block, perturb_block, relations, static_block
from reactome_graphs.propagate import _healthy

#: The cascade's own edge kinds only: a drug is a perturbation here, not a
#: node, so ``inhibits`` / ``activates`` have no place (rl/ does add them).
RELATIONS = relations(drugs=False)
STATE_INDEX = {s: i for i, s in enumerate(sc.STATES)}
SPLITS = ("cascade", "gene", "target")
OUT = "data/sim"


def spec_features(C: nx.MultiDiGraph, spec: sc.Spec, nodes: list, idx: dict,
                  disease: nx.MultiDiGraph | None = None) -> np.ndarray:
    """``perturb_block`` for one ``Spec``, on whichever graph it needs.

    A gain-of-function spec reads ``variant_of`` edges and so has to run on
    the disease overlay; the rest run on the plain cascade. Both graphs carry
    the same healthy reactions, so either way the block lines up with the same
    node order.
    """
    G = disease if spec.on_disease and disease is not None else C
    return perturb_block(G, spec.kwargs, nodes, idx)


def perturbed_genes(spec: sc.Spec) -> list[str]:
    """Gene symbols a spec perturbs, for the gene split."""
    kw = spec.kwargs
    out = list(kw.get("genes", ()))
    out += list(kw.get("agonise", ()) or ())
    v = kw.get("variants")
    if isinstance(v, (list, tuple, set)):
        out += list(v)
    return sorted(set(out))


def build_cascade(C: nx.MultiDiGraph, specs: list[sc.Spec],
                  disease: nx.MultiDiGraph | None = None) -> dict:
    """Graph tensors plus one row per spec: features, labels, and metadata."""
    H = _healthy(C)
    rx = sc.reactions(C)
    ents = sorted((n for n, d in H.nodes(data=True) if d.get("kind") != "reaction"), key=str)
    nodes = list(rx) + ents
    idx = {x: i for i, x in enumerate(nodes)}

    ei, rel = edge_block(C, idx, drugs=False)
    wt = sc.wild_type(C)
    wt_y = np.asarray([STATE_INDEX[wt[r]] for r in rx], dtype=np.int8)

    blocks, labels, meta = [], [], []
    for sp in specs:
        status = sp.run(C, disease)["status"]
        y = np.asarray([STATE_INDEX[status[r]] for r in rx], dtype=np.int8)
        blocks.append(spec_features(C, sp, nodes, idx, disease))
        labels.append(y)
        meta.append({"name": sp.name, "kind": sp.kind,
                     "genes": perturbed_genes(sp),
                     "target_set": "|".join(sorted(sp.kwargs.get("genes", ())))
                                   if sp.kind == "inhibit" else "",
                     "changed": int((y != wt_y).sum())})
    return {
        "cascade": C.graph["name"],
        "id": C.graph["id"],
        "n_reactions": len(rx),
        "n_nodes": len(nodes),
        "reaction_names": [str(C.nodes[r].get("name") or r) for r in rx],
        "steps": np.asarray([C.nodes[r].get("step", 0) for r in rx], dtype=np.int16),
        "static": static_block(C, nodes),
        "edge_index": ei,
        "edge_rel": rel,
        "wt": wt_y,
        "perturb": np.stack(blocks) if blocks else np.zeros((0, len(nodes), len(PERTURB)), np.float32),
        "labels": np.stack(labels) if labels else np.zeros((0, len(rx)), np.int8),
        "meta": meta,
    }


def save_cascade(d: dict, out: str | Path) -> Path:
    """One ``.npz`` per cascade plus its metadata as JSON inside the archive."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{d['id']}.npz"
    np.savez_compressed(
        path,
        static=d["static"], edge_index=d["edge_index"], edge_rel=d["edge_rel"],
        wt=d["wt"], perturb=d["perturb"], labels=d["labels"], steps=d["steps"],
        meta=np.asarray(json.dumps({k: d[k] for k in
                                    ("cascade", "id", "n_reactions", "n_nodes",
                                     "reaction_names", "meta")})),
    )
    return path


def load_cascade(path: str | Path) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    d.update(json.loads(str(z["meta"])))
    return d


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kinds", nargs="+", default=list(sc.KINDS), choices=list(sc.KINDS))
    p.add_argument("--cascades", default=CASCADES)
    p.add_argument("--disease", default=DISEASE)
    p.add_argument("--hpa", default=HPA)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-per-kind", type=int, default=None)
    p.add_argument("--n-lines", type=int, default=None)
    p.add_argument("--n-background", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=OUT)
    a = p.parse_args(argv)

    Cs = load_cascades(a.cascades)
    Cs.sort(key=lambda C: C.graph["name"])
    if a.limit:
        Cs = Cs[: a.limit]
    Cs = [C for i, C in enumerate(Cs) if i % a.n_shards == a.shard]
    expr = load_expression(a.hpa, a.n_lines) if "context" in a.kinds else None
    dis = load_disease(a.disease) if "gof" in a.kinds else {}

    t0, n_scen = time.perf_counter(), 0
    for i, C in enumerate(Cs):
        D = dis.get(C.graph["id"])
        specs = sc.build(C, a.kinds, expression=expr, n_background=a.n_background,
                         seed=a.seed, max_per_kind=a.max_per_kind, disease=D)
        d = build_cascade(C, specs, D)
        save_cascade(d, a.out)
        n_scen += len(specs)
        if (i + 1) % 10 == 0 or i + 1 == len(Cs):
            el = time.perf_counter() - t0
            print(f"  {i + 1}/{len(Cs)} cascades  {n_scen:,} scenarios  {el:6.1f}s", flush=True)
    print(f"wrote {len(Cs)} cascades, {n_scen:,} scenarios to {a.out}")


if __name__ == "__main__":
    main()
