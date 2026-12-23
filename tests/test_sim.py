"""The learned propagator: scenario classes, dataset tensors, splits, model.

    PYTHONPATH=. uv run --no-sync --with pytest python -m pytest tests/test_sim.py -q
"""

from __future__ import annotations

import json

import networkx as nx
import numpy as np
import pytest
import torch

from reactome_graphs import scenarios as sc
from reactome_graphs.context import CellContext, Expression
from reactome_graphs.features import PERTURB, edge_block
from reactome_graphs.propagate import ABSENT, CUT, FIRES
from sim.dataset import RELATIONS, build_cascade, load_cascade, save_cascade
from sim.model import N_STATES, RGCN, n_parameters
from sim.train import Metrics, features, split


def _protein(G, n, gene, location="cytosol", **kw):
    G.add_node(n, kind="entity", entity_type="protein", logic=None, gene=gene,
               location=location, name=n, **kw)


def _reaction(G, n, step, ins, outs, catalyst=None):
    G.add_node(n, kind="reaction", logic="AND", name=n, step=step)
    for i in ins:
        G.add_edge(i, n, key="input")
    for o in outs:
        G.add_edge(n, o, key="output")
    if catalyst:
        G.add_edge(catalyst, n, key="catalyst")


@pytest.fixture
def chain():
    """R1: A -> pA (catalysed by K); R2: pA -> ppA; R3: ppA + B -> ppA:B,
    where B is an OR set of B1 / B2."""
    G = nx.MultiDiGraph()
    G.graph.update(id="TEST-1", name="test chain", reactions=3)
    for n, g in (("A", "GA"), ("K", "GK"), ("B1", "GB1"), ("B2", "GB2")):
        _protein(G, n, g)
    _protein(G, "pA", "GA", modifications=["p"])
    _protein(G, "ppA", "GA", modifications=["p", "p"])
    G.add_node("B", kind="entity", entity_type="protein", logic="OR", name="B", location="cytosol")
    G.add_edge("B1", "B", key="member")
    G.add_edge("B2", "B", key="member")
    G.add_node("ppA:B", kind="entity", entity_type="complex", logic="AND", name="ppA:B",
               location="cytosol")
    G.add_edge("ppA", "ppA:B", key="component")
    G.add_edge("B", "ppA:B", key="component")
    _reaction(G, "R1", 0, ["A"], ["pA"], catalyst="K")
    _reaction(G, "R2", 1, ["pA"], ["ppA"])
    _reaction(G, "R3", 2, ["ppA", "B"], ["ppA:B"])
    G.add_edge("R1", "R2", key="next_step", flow="direct")
    G.add_edge("R2", "R3", key="next_step", flow="direct")
    return G


# --- scenarios -------------------------------------------------------------

def test_reactions_are_ordered_by_step(chain):
    assert sc.reactions(chain) == ["R1", "R2", "R3"]


def test_ko_specs_cover_every_gene(chain):
    specs = sc.ko_specs(chain)
    assert [s.kind for s in specs] == ["ko"] * 4
    assert {s.kwargs["genes"][0] for s in specs} == {"GA", "GB1", "GB2", "GK"}


def test_breakers_are_only_genes_that_cost_something(chain):
    # GB1 alone is covered by GB2 through the OR set, so it breaks nothing.
    assert sc.breakers(chain) == ["GA", "GK"]


def test_spec_without_disease_overlay_refuses_to_run(chain):
    sp = sc.Spec("gof", "gof:X", {"variants": ["X"]}, on_disease=True)
    with pytest.raises(ValueError, match="disease overlay"):
        sp.run(chain)


def test_build_skips_gof_without_an_overlay(chain):
    specs = sc.build(chain, ("ko", "gof"))
    assert {s.kind for s in specs} == {"ko"}


def test_max_per_kind_subsamples_deterministically(chain):
    a = sc.build(chain, ("ko",), max_per_kind=2, seed=3)
    b = sc.build(chain, ("ko",), max_per_kind=2, seed=3)
    assert len(a) == 2 and [s.name for s in a] == [s.name for s in b]


def test_context_specs_collapse_identical_patterns(chain):
    expr = Expression({"l1": {"GA": 5, "GK": 5, "GB1": 5, "GB2": 5},
                       "l2": {"GA": 5, "GK": 5, "GB1": 5, "GB2": 5},
                       "l3": {"GA": 0, "GK": 5, "GB1": 5, "GB2": 5}},
                      threshold=1, measure="nTPM")
    specs, lines = sc.context_specs(chain, expr)
    assert len(specs) == 2                      # l1 and l2 share a pattern
    assert sorted(len(v) for v in lines.values()) == [1, 2]


# --- dataset ---------------------------------------------------------------

def test_edge_index_is_symmetric_in_relations(chain):
    idx = {x: i for i, x in enumerate(sc.reactions(chain))}
    idx.update({x: i + len(idx) for i, x in enumerate(
        sorted(n for n, d in chain.nodes(data=True) if d.get("kind") != "reaction"))})
    ei, rel = edge_block(chain, idx)
    assert ei.shape[0] == 2 and ei.shape[1] == rel.shape[0]
    assert rel.shape[0] % 2 == 0                       # every edge both ways
    assert set(rel.tolist()) <= set(range(len(RELATIONS)))


def test_build_cascade_labels_match_the_propagator(chain):
    specs = sc.ko_specs(chain)
    d = build_cascade(chain, specs)
    assert d["labels"].shape == (4, 3)
    ko_k = next(i for i, m in enumerate(d["meta"]) if m["genes"] == ["GK"])
    # knocking out the catalyst: R1 absent, R2 and R3 cut
    assert [sc.STATES[i] for i in d["labels"][ko_k]] == [ABSENT, CUT, CUT]
    assert [sc.STATES[i] for i in d["wt"]] == [FIRES] * 3


def test_perturb_block_marks_only_the_leaf(chain):
    """The consequence must not be handed to the model -- only the knockout."""
    d = build_cascade(chain, [sc.Spec("ko", "ko:GK", {"genes": ["GK"]})])
    absent = d["perturb"][0, :, PERTURB.index("absent")]
    marked = {d["reaction_names"][i] if i < d["n_reactions"] else i
              for i in np.nonzero(absent)[0]}
    assert len(marked) == 1                       # K only, not pA / ppA / the reactions
    assert absent[: d["n_reactions"]].sum() == 0  # and never a reaction


def test_npz_round_trip(chain, tmp_path):
    d = build_cascade(chain, sc.ko_specs(chain))
    back = load_cascade(save_cascade(d, tmp_path))
    assert back["cascade"] == d["cascade"] and back["n_reactions"] == d["n_reactions"]
    assert np.array_equal(back["labels"], d["labels"])
    assert np.array_equal(back["static"], d["static"])
    assert [m["name"] for m in back["meta"]] == [m["name"] for m in d["meta"]]


# --- splits ----------------------------------------------------------------

def _fake(n_cascades=4, n_scen=6):
    out = []
    for c in range(n_cascades):
        meta = [{"name": f"ko:G{c}{s}", "kind": "ko", "genes": [f"G{c}{s}"],
                 "target_set": "", "changed": 1} for s in range(n_scen - 1)]
        meta.append({"name": "gof:X", "kind": "gof", "genes": ["X"], "target_set": "",
                     "changed": 1})
        out.append({"cascade": f"c{c}", "id": f"c{c}", "n_reactions": 3, "meta": meta,
                    "static": np.zeros((5, 35), np.float32),
                    "perturb": np.zeros((n_scen, 5, len(PERTURB)), np.float32),
                    "labels": np.zeros((n_scen, 3), np.int8),
                    "wt": np.zeros(3, np.int8), "steps": np.arange(3, dtype=np.int16),
                    "edge_index": np.zeros((2, 0), np.int64),
                    "edge_rel": np.zeros(0, np.int64)})
    return out


@pytest.mark.parametrize("how", ["cascade", "gene", "target"])
def test_splits_are_disjoint_and_hold_back_gof(how):
    cs = _fake()
    tr, te = split(cs, how, 0.25, seed=0)
    assert not set(tr) & set(te)
    assert len(tr) + len(te) == sum(len(d["meta"]) for d in cs)
    gof = {(ci, si) for ci, d in enumerate(cs)
           for si, m in enumerate(d["meta"]) if m["kind"] == "gof"}
    assert gof <= set(te)
    assert not gof & set(tr)


def test_cascade_split_holds_out_whole_cascades():
    cs = _fake()
    tr, _ = split(cs, "cascade", 0.25, seed=0)
    train_cascades = {ci for ci, _ in tr}
    assert len(train_cascades) < len(cs)


def test_features_concatenate_static_and_perturbation():
    d = _fake(1, 3)[0]
    x = features(d, [0, 1])
    assert tuple(x.shape) == (2, 5, 35 + len(PERTURB))


# --- model -----------------------------------------------------------------

def test_depth_and_parameter_count_trade_off():
    fixed = RGCN(10, len(RELATIONS), hidden=16, n_layers=8, mode="fixed")
    rec = RGCN(10, len(RELATIONS), hidden=16, n_steps=8, mode="recurrent")
    assert fixed.depth == rec.depth == 8
    # weight tying is the point: the same depth for far fewer parameters
    assert n_parameters(rec) < n_parameters(fixed)


def test_forward_shapes(chain):
    d = build_cascade(chain, sc.ko_specs(chain))
    x = features(d, [0, 1, 2])
    ei, er = torch.from_numpy(d["edge_index"]), torch.from_numpy(d["edge_rel"])
    for m in (RGCN(x.shape[-1], len(RELATIONS), hidden=16, n_layers=2),
              RGCN(x.shape[-1], len(RELATIONS), hidden=16, n_steps=3, mode="recurrent")):
        out = m(x, ei, er, d["n_reactions"])
        assert tuple(out.shape) == (3, d["n_reactions"], N_STATES)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="mode must be"):
        RGCN(10, len(RELATIONS), mode="magic")


def test_isolated_node_survives_message_passing(chain):
    """Zero in-degree must not divide by zero -- the corpus has lonely nodes."""
    chain.add_node("lonely", kind="entity", entity_type="protein", logic=None,
                   gene="GL", location="cytosol", name="lonely")
    d = build_cascade(chain, [sc.Spec("ko", "ko:GL", {"genes": ["GL"]})])
    x = features(d, [0])
    out = RGCN(x.shape[-1], len(RELATIONS), hidden=16, n_steps=3, mode="recurrent")(
        x, torch.from_numpy(d["edge_index"]), torch.from_numpy(d["edge_rel"]), d["n_reactions"])
    assert torch.isfinite(out).all()


# --- metrics ---------------------------------------------------------------

def test_metrics_separate_accuracy_from_changed_recall():
    m = Metrics()
    wt = np.zeros((1, 4), np.int64)
    true = np.array([[0, 0, 1, 2]])            # two pairs differ from the wild type
    pred = np.array([[0, 0, 1, 0]])            # one of them caught
    m.add(pred, true, wt, ["ko"], np.arange(4))
    s = m.summary()
    assert s["pairs"] == 4
    assert s["accuracy"] == 0.75
    assert s["wt_accuracy"] == 0.5
    assert s["changed_pairs"] == 2
    assert s["changed_recall"] == 0.5
    assert s["changed_precision"] == 1.0       # it moved one pair, correctly


def test_merge_pools_shards_without_double_counting(chain, tmp_path):
    """The HPC entry point: a shard's own baseline rows must not be summed."""
    from sim.feasibility import main as feas_main

    shards = []
    for shard in (0, 1):
        shards.append(feas_main(["--kinds", "ko", "--limit", "6", "--shard", str(shard),
                                 "--n-shards", "2",
                                 "--out", str(tmp_path / f"shard_{shard}.csv")]))
    merged = feas_main(["--merge", str(tmp_path), "--out", str(tmp_path / "all.csv")])
    assert merged["cascades"] == 6
    ko = merged["per_kind"]["ko"]
    # scenarios add across shards; the baselines, which share a denominator,
    # must not be summed -- so merge recomputes rather than totalling them
    assert ko["scenarios"] == sum(s["per_kind"]["ko"]["scenarios"] for s in shards)
    assert 0 < ko["informative"] <= ko["scenarios"]


def test_summarise_tabulates_runs(tmp_path):
    from sim.train import summarise

    for i, mode in enumerate(("fixed", "recurrent")):
        (tmp_path / f"{mode}.json").write_text(json.dumps({
            "config": {"mode": mode, "depth": 2 + i, "split": "cascade", "seed": 0,
                       "params": 100 + i},
            "test": {"accuracy": 0.5, "wt_accuracy": 0.4, "changed_recall": 0.3,
                     "changed_precision": 0.2, "macro_f1": 0.1}}))
    rows = summarise(str(tmp_path))
    assert len(rows) == 2
    assert {r["mode"] for r in rows} == {"fixed", "recurrent"}


def test_echoing_the_wild_type_scores_zero_changed_recall():
    m = Metrics()
    wt = np.zeros((1, 4), np.int64)
    true = np.array([[0, 1, 1, 0]])
    m.add(wt.copy(), true, wt, ["ko"], np.arange(4))
    s = m.summary()
    assert s["accuracy"] == s["wt_accuracy"] == 0.5
    assert s["changed_recall"] == 0.0
