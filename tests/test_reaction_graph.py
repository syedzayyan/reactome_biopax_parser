"""
The unflattened reaction graph: reaction / set / complex nodes, AND / OR.

    uv run pytest tests/test_reaction_graph.py -q
"""

from pathlib import Path

import pytest

from reactome_graphs import ReactomeBioPAX
from reactome_graphs.graft import Graft, GraftEntity, GraftReaction
from reactome_graphs.parser.reaction_graph import requirements

FIXTURE = Path(__file__).parent / "fixtures" / "R-HSA-139910.xml"
SIGNAL_FILE = Path(__file__).parent.parent / "data" / "biopax3" / "R-HSA-162582.xml"


def _labels(p, ids):
    return {p._make_label_for_id(e) for e in ids}


class TestFixture:
    @pytest.fixture(scope="class")
    def built(self):
        p = ReactomeBioPAX(uniprot_accession_num=True)
        return p, p.parse_biopax_into_reaction_graph(str(FIXTURE))

    def test_reactions_are_nodes_with_their_inputs_and_outputs(self, built):
        p, G = built
        for rid, (left, right, _) in p.reactions.items():
            node = p.reaction_meta[rid]["stable_id"] or rid
            d = G.nodes[node]
            assert d["kind"] == "reaction" and d["logic"] == "AND"
            assert {u for u, _, k in G.in_edges(node, keys=True) if k == "input"} == _labels(p, left)
            assert {v for _, v, k in G.out_edges(node, keys=True) if k == "output"} == _labels(p, right)

    def test_catalyst_is_a_requirement(self, built):
        p, G = built
        rid, cat = next(iter(p.catalysis_dets.items()))
        node = p.reaction_meta[rid]["stable_id"]
        assert p._make_label_for_id(cat["controller"]) in requirements(G, node)["all"]

    def test_complexes_are_and_over_components(self, built):
        p, G = built
        for cid, rec in p.complexes.items():
            node = p._make_label_for_id(cid)
            assert G.nodes[node]["logic"] == "AND"
            assert set(requirements(G, node)["all"]) == _labels(p, rec["components"])

    def test_every_reaction_has_a_distinct_time_and_curated_next_steps(self, built):
        _, G = built
        R = [n for n, d in G.nodes(data=True) if d["kind"] == "reaction"]
        assert len({G.nodes[r]["time"] for r in R}) == len(R)
        for u, v, k in G.edges(keys=True):
            if k == "next_step":
                assert G.nodes[u]["kind"] == G.nodes[v]["kind"] == "reaction"
                assert G.nodes[u]["time"] < G.nodes[v]["time"]


@pytest.mark.skipif(not SIGNAL_FILE.exists(), reason="Signal Transduction file not present")
class TestSignalTransduction:
    @pytest.fixture(scope="class")
    def built(self):
        p = ReactomeBioPAX(uniprot_accession_num=True)
        return p, p.parse_biopax_into_reaction_graph(str(SIGNAL_FILE))

    def test_sets_stay_nodes_with_or_over_members(self, built):
        p, G = built
        sets = [n for n, d in G.nodes(data=True) if d.get("logic") == "OR"]
        assert len(sets) > 1000
        egf = "[OR] EGF-like ligands [extracellular region] #R-HSA-9624194"
        assert "EGF [extracellular region]" in requirements(G, egf)["any"]

    def test_members_do_not_inherit_set_edges(self, built):
        # the flat graph copies a set's reaction edges onto each member
        _, G = built
        egf = "EGF [extracellular region]"
        for _, v, k in G.out_edges(egf, keys=True):
            if k == "input":
                assert "[OR] EGF-like ligands" not in str(v)
        assert ("EGF [extracellular region]", "[OR] EGF-like ligands [extracellular region] #R-HSA-9624194",
                "member") in G.edges(keys=True)

    def test_one_reaction_node_per_reaction(self, built):
        p, G = built
        assert sum(d["kind"] == "reaction" for _, d in G.nodes(data=True)) == len(p.reactions)

    def test_shc1_binding_needs_receptor_and_shc(self, built):
        _, G = built
        need = requirements(G, "R-HSA-177925")["all"]
        assert len(need) == 2 and "SHC [cytosol]" in need

    def test_graft_and_release_dates(self):
        p = ReactomeBioPAX(uniprot_accession_num=True)
        kinase = Graft(
            name="test kinase",
            refs={"SHC1": "R-HSA-74680", "p-SHC1": "R-HSA-912321",
                  "ATP": ("ATP", "cytosol"), "ADP": ("ADP", "cytosol")},
            entities=[GraftEntity("K", "Test kinase", uniprot="TESTK1")],
            reactions=[GraftReaction("Test kinase phosphorylates SHC1", ["SHC1", "ATP"], ["p-SHC1", "ADP"],
                                     catalyst="K")],
        )
        G = p.parse_biopax_into_reaction_graph(str(SIGNAL_FILE), grafts=[kinase],
                                               release_dates={"R-HSA-177925": "2004-12-14"})
        assert G.nodes["graft:test kinase:0"]["graft"] == "test kinase"
        assert ("Test kinase [cytosol]", "graft:test kinase:0", "catalyst") in G.edges(keys=True)
        assert G.nodes["R-HSA-177925"]["release_date"] == "2004-12-14"


@pytest.mark.skipif(not SIGNAL_FILE.exists(), reason="Signal Transduction file not present")
def test_reaction_stoichiometry():
    p = ReactomeBioPAX(uniprot_accession_num=True)
    G = p.parse_biopax_into_reaction_graph(str(SIGNAL_FILE))
    coeffs = [d["stoichiometry"] for _, _, k, d in G.edges(keys=True, data=True) if k in ("input", "output")]
    assert all(c >= 1 for c in coeffs)
    assert sum(c > 1 for c in coeffs) > 100      # e.g. 2 ATP -> 2 ADP, PIP2 dimers
    rid, meta = next((r, m) for r, m in p.reaction_meta.items() if any(v > 1 for v in m["stoichiometry"].values()))
    e, c = next((e, c) for e, c in meta["stoichiometry"].items() if c > 1)
    node = meta["stable_id"]
    label = p._make_label_for_id(e)
    edge = (label, node, "input") if label in {u for u, _ in G.in_edges(node)} else (node, label, "output")
    assert G.edges[edge]["stoichiometry"] == c


def test_hypergraph_is_unflattened():
    pytest.importorskip("hypernetx")
    from reactome_graphs.parser.reaction_graph import to_hypergraph

    p = ReactomeBioPAX(uniprot_accession_num=True)
    G = p.parse_biopax_into_reaction_graph(str(FIXTURE))
    H = to_hypergraph(G)
    complexes = [n for n, d in G.nodes(data=True) if d.get("logic") == "AND" and d["kind"] == "entity"]
    assert set(H.nodes) == {n for n, d in G.nodes(data=True) if d["kind"] == "entity"}
    for c in complexes:                                   # complexes are nodes and hyperedges
        props = H.edges.property_store.get_properties(f"complex_{c}")
        assert props["head"] == [c] and set(props["tail"]) == set(requirements(G, c)["all"])
    r = H.edges.property_store.get_properties("reactants_R-HSA-139908")
    assert r["logic"] == "AND" and r["reaction"] == "R-HSA-139908"
    assert set(r["tail"]) == set(requirements(G, "R-HSA-139908")["all"]) - {"JNK1 [cytosol]"}
    assert H.edges.property_store.get_properties("catalysis_R-HSA-139908")["tail"] == ["JNK1 [cytosol]"]
    assert sorted(dict(r["stoichiometry"]).values()) == [1.0, 1.0]
