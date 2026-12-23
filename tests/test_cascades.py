"""
Cascades: flow-checked nextStep links, link repair, pathway selection, steps.

    PYTHONPATH=. uv run --no-sync --with pytest python -m pytest tests/test_cascades.py -q
"""

from pathlib import Path

import pytest

from reactome_graphs import ReactomeBioPAX
from reactome_graphs.cascades import (
    FLOW,
    FLOW_KINDS,
    find_cascades,
    flow_baseline,
    label_flow,
    merge_reaction_graphs,
    repair_links,
    score_pathways,
    snapshots,
    step_layers,
)

DATA = Path(__file__).parent.parent / "data" / "biopax3"
FIXTURE = Path(__file__).parent / "fixtures" / "R-HSA-139910.xml"
TCR = DATA / "R-HSA-202403.xml"
TLR = DATA / "R-HSA-168898.xml"
AUTOPHAGY, VESICLE = DATA / "R-HSA-9612973.xml", DATA / "R-HSA-5653656.xml"

PLCG1_HYDROLYSIS = "R-HSA-202407"       # PLC-gamma1 hydrolyses PIP2 (makes DAG)
PDK1_TRANSLOCATION = "R-HSA-202164"
PKCQ_TRANSLOCATION = "R-HSA-202328"     # needs DAG


def _graph(path):
    return ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_reaction_graph(str(path))


def test_pathway_tree_on_reaction_graph():
    G = _graph(FIXTURE)
    T = G.graph["pathways"]
    assert "R-HSA-139910" in T
    reactions = {n for n, d in G.nodes(data=True) if d["kind"] == "reaction"}
    assert set().union(*(set(t["reactions"]) for t in T.values())) <= reactions
    assert all(c in T for t in T.values() for c in t["children"])


@pytest.mark.skipif(not TCR.exists(), reason="TCR signaling file not present")
class TestTCR:
    @pytest.fixture(scope="class")
    def G(self):
        G = merge_reaction_graphs({"tcr": _graph(TCR)})
        label_flow(G)
        return G

    def test_every_link_gets_a_flow(self, G):
        flows = [d["flow"] for _, _, k, d in G.edges(keys=True, data=True) if k == "next_step"]
        assert flows and set(flows) <= set(FLOW_KINDS)
        assert flows.count("direct") / len(flows) > 0.6
        assert G.edges[PDK1_TRANSLOCATION, PKCQ_TRANSLOCATION, "next_step"]["flow"] == "none"

    def test_repair_links_the_real_supplier(self, G):
        before = score_pathways(G)["R-HSA-202403"]["coherence"]
        assert repair_links(G) > 0
        d = G.edges[PLCG1_HYDROLYSIS, PKCQ_TRANSLOCATION, "next_step"]          # DAG, found walking back
        assert d["inferred"] and d["flow"] == "direct"
        pkcq = next(n for n, d in G.nodes(data=True) if d.get("name") == "Phosphorylation of PKC theta")
        assert any(G.nodes[v]["name"] == "Phosphorylation of CARMA1"            # active PKC theta, walking on
                   for _, v, k, d in G.out_edges(pkcq, keys=True, data=True)
                   if k == "next_step" and d.get("inferred"))
        after = score_pathways(G)["R-HSA-202403"]
        assert before < 0.6 and after["coherence"] >= 0.85

    def test_cascade_steps_follow_kept_links(self, G):
        if not any(d.get("inferred") for _, _, d in G.edges(data=True)):
            repair_links(G)
        found = find_cascades(G)
        C = next(c for c in found if c.graph["id"] == "R-HSA-202403")
        assert C.graph["kind"] == "pathway" and C.graph["steps"] >= 10
        for u, v, k, d in C.edges(keys=True, data=True):
            if k == "next_step":
                assert d["flow"] in FLOW
                a, b = C.nodes[u], C.nodes[v]
                assert a["step"] < b["step"] or a.get("loop") is not None and a.get("loop") == b.get("loop")
        layers = step_layers(C)
        assert sum(map(len, layers)) == C.graph["reactions"]

    def test_snapshots_and_hypergraph(self, G):
        found = find_cascades(G)
        C = next(c for c in found if c.graph["id"] == "R-HSA-202403")
        snaps = snapshots(C)
        sizes = [s.number_of_nodes() for s in snaps]
        assert sizes == sorted(sizes) and len(snaps) == C.graph["steps"]
        assert {n for n, d in snaps[-1].nodes(data=True) if d["kind"] == "reaction"} == \
            {n for n, d in C.nodes(data=True) if d["kind"] == "reaction"}
        pytest.importorskip("hypernetx")
        from reactome_graphs.parser.reaction_graph import to_hypergraph

        H = to_hypergraph(C)
        r = next(n for n, d in C.nodes(data=True) if d["kind"] == "reaction" and d["step"] == 0)
        assert H.edges.property_store.get_properties(f"reactants_{r}")["step"] == 0


@pytest.mark.skipif(not TLR.exists(), reason="TLR file not present")
def test_curated_links_carry_more_flow_than_random_pairs():
    G = merge_reaction_graphs([_graph(TLR)])
    label_flow(G)
    b = flow_baseline(G)
    assert b["direct"]["next_step"] > 2 * b["direct"]["random_same_subpathway"]
    assert b["none"]["next_step"] < b["none"]["random_same_subpathway"]


@pytest.mark.skipif(not (AUTOPHAGY.exists() and VESICLE.exists()), reason="top-level files not present")
def test_merge_keys_entities_by_state():
    # "TSC2 [cytosol]" is phospho-TSC2 in Autophagy, unmodified TSC2 in Vesicle-mediated transport
    a, v = _graph(AUTOPHAGY), _graph(VESICLE)
    assert a.nodes["TSC2 [cytosol]"]["state_key"] != v.nodes["TSC2 [cytosol]"]["state_key"]
    M = merge_reaction_graphs({"autophagy": a, "vesicle": v})
    tsc2 = [n for n, d in M.nodes(data=True) if d["kind"] == "entity" and n.startswith("TSC2 [cytosol]")]
    assert len(tsc2) == 2 and len({M.nodes[n]["state_key"] for n in tsc2}) == 2
    keys = [d["state_key"] for _, d in M.nodes(data=True) if d["kind"] == "entity"]
    assert len(keys) == len(set(keys))
    shared = {n for n, d in a.nodes(data=True) if d["kind"] == "reaction"} & \
             {n for n, d in v.nodes(data=True) if d["kind"] == "reaction"}
    assert all(M.nodes[r]["sources"] == ["autophagy", "vesicle"] for r in shared)
    assert set(M.graph["pathways"]) == set(a.graph["pathways"]) | set(v.graph["pathways"])
