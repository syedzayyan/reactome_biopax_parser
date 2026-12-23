"""
Tests for step-order confidence (reactome_graphs/parser/order_quality.py).

  TestStub       — chain / linked / unlinked and sub-pathway kinds on a stub
  TestFixture    — committed R-HSA-139910: attributes exist on edges
  TestRealFiles  — GPCR and immune (data/biopax3, skipped if absent)
"""

from pathlib import Path

import pytest

from reactome_graphs.parser import ReactomeBioPAX
from reactome_graphs.parser.order_quality import compute_order_quality, order_report

DATA = Path(__file__).parent.parent / "data" / "biopax3"
SMALL_PATHWAY_FILE = Path(__file__).parent / "fixtures" / "R-HSA-139910.xml"
GPCR_FILE = DATA / "R-HSA-372790.xml"
IMMUNE_FILE = DATA / "R-HSA-168256.xml"


class Stub:
    """Steps s1->s2->s3 (chain), s4->s5 (linked pair), s6, s7 (unlinked)."""

    def __init__(self):
        nxt = {"s1": ["s2"], "s2": ["s3"], "s3": [], "s4": ["s5"], "s5": [], "s6": [], "s7": []}
        self.reactionOrder = {s: ([f"r{s[1]}", []], n) for s, n in nxt.items()}
        self.reactions = {f"r{i}": ([], [], "reaction") for i in range(1, 8)}
        self.pathway_to_steps = {
            "Pchain": ["s1", "s2", "s3"],
            "Pcat": ["s6", "s7", "s4"],
            "Pmix": ["s1", "s3", "s4", "s5"],
        }
        self.pathway_names = {"Pchain": "chain", "Pcat": "catalogue", "Pmix": "mixed"}
        self.global_step_depth = {"s1": 0, "s2": 1, "s3": 2, "s4": 0, "s5": 1, "s6": 0, "s7": 0}


class TestStub:
    @pytest.fixture
    def stub(self):
        s = Stub()
        compute_order_quality(s)
        return s

    def test_reaction_confidence(self, stub):
        c = stub.reaction_order_confidence
        assert [c[f"r{i}"] for i in range(1, 8)] == [
            "chain", "chain", "chain", "linked", "linked", "unlinked", "unlinked"
        ]

    def test_subpathway_kinds(self, stub):
        sub = stub.subpathway_order
        assert sub["Pchain"]["kind"] == "ordered"
        assert sub["Pchain"]["ordered_pair_share"] == 1.0
        assert sub["Pcat"]["kind"] == "catalogue"
        assert sub["Pcat"]["unlinked_share"] == pytest.approx(2 / 3)
        # 6 pairs, ordered: (s1,s3) and (s4,s5)
        assert sub["Pmix"]["ordered_pair_share"] == pytest.approx(2 / 6)
        assert sub["Pmix"]["kind"] == "partial"

    def test_summary(self, stub):
        s = order_report(stub, verbose=False)["summary"]
        assert s["unlinked_share"] == pytest.approx(2 / 7)
        assert s["chain_share"] == pytest.approx(3 / 7)
        # ordered pairs: s1<s2, s1<s3, s2<s3, s4<s5 out of 21
        assert s["ordered_pair_share"] == pytest.approx(4 / 21)
        assert s["subpathways_catalogue"] == 1


class TestFixture:
    def test_edges_carry_order_confidence(self):
        G = ReactomeBioPAX().parse_biopax_into_networkx(str(SMALL_PATHWAY_FILE))
        for *_, d in G.edges(data=True):
            if d["type"] != "complex_component":
                assert d["order_confidence"] in {"chain", "linked", "unlinked"}

    def test_hypergraph_carries_order_confidence(self):
        pytest.importorskip("hypernetx")
        H = ReactomeBioPAX().parse_biopax_into_hypergraph(str(SMALL_PATHWAY_FILE))
        assert not hasattr(H, "_edge_attributes"), "fell back to plain dicts"
        store = H.edges.property_store
        props = [store.get_properties(e) for e in H.edges]
        rxn = [pr for pr in props if pr.get("type") != "complex"]
        assert rxn
        assert all(pr["order_confidence"] in {"chain", "linked", "unlinked"} for pr in rxn)
        assert all(pr.get("event_type") for pr in rxn)

@pytest.mark.skipif(not GPCR_FILE.exists(), reason="GPCR pathway not present")
def test_gpcr_has_catalogue_subpathways():
    p = ReactomeBioPAX()
    p.parse_biopax3_file(str(GPCR_FILE))
    kinds = {v["name"]: v["kind"] for v in p.subpathway_order.values()}
    assert kinds["Leukotriene receptors"] == "catalogue"
    assert kinds["G beta:gamma signalling through CDC42"] == "ordered"
    s = p.order_report(verbose=False)["summary"]
    assert s["depth0_share"] > 0.5


@pytest.mark.skipif(not IMMUNE_FILE.exists(), reason="immune pathway not present")
def test_immune_neutrophil_degranulation_is_catalogue():
    p = ReactomeBioPAX()
    p.parse_biopax3_file(str(IMMUNE_FILE))
    kinds = {v["name"]: v["kind"] for v in p.subpathway_order.values()}
    assert kinds["Neutrophil degranulation"] == "catalogue"
    assert kinds["Downstream TCR signaling"] == "ordered"
