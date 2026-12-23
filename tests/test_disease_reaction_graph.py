"""
Disease reactions on the reaction graph: Diseases of Immune System on the
Toll-like receptor cascades.

    uv run pytest tests/test_disease_reaction_graph.py -q
"""

import json
from pathlib import Path

import pytest

from reactome_graphs import ReactomeBioPAX
from reactome_graphs.parser.disease_reaction_graph import GOF, LOF, overlay_disease
from reactome_graphs.parser.reaction_graph import requirements, to_hypergraph

DATA = Path(__file__).parent.parent / "data"
HEALTHY = DATA / "biopax3" / "R-HSA-168898.xml"
DISEASE = DATA / "biopax3" / "R-HSA-5260271.xml"
INFO = DATA / "reactome_reaction_info.json"

pytestmark = pytest.mark.skipif(not (HEALTHY.exists() and DISEASE.exists() and INFO.exists()),
                                reason="TLR / immune disease files or reaction info cache not present")


@pytest.fixture(scope="module")
def overlaid():
    G = ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_reaction_graph(str(HEALTHY))
    n_before = sum(d["kind"] == "reaction" for _, d in G.nodes(data=True))
    summary = overlay_disease(G, str(DISEASE), reaction_info=json.loads(INFO.read_text()))
    return G, summary, n_before


def test_disease_reactions_link_to_normal_ones(overlaid):
    G, summary, n_before = overlaid
    disease = [n for n, d in G.nodes(data=True) if d["kind"] == "reaction" and d.get("disease")]
    assert len(disease) == summary["reactions_added"] > 0
    assert sum(d["kind"] == "reaction" and not d.get("disease") for _, d in G.nodes(data=True)) == n_before
    for n in disease:
        for _, v, k, d in G.out_edges(n, keys=True, data=True):
            if k == "variant_of":
                assert G.nodes[v]["kind"] == "reaction" and n in G.nodes[v]["disease_reactions"]
                assert G.nodes[n]["time"] <= G.nodes[v]["time"]


def test_failed_reactions_are_loss_of_function_with_no_outputs(overlaid):
    G, _, _ = overlaid
    irak4 = G.nodes["R-HSA-5602353"]       # Defective IRAK4 does not bind MyD88:MAL:BTK:TLR2/4
    assert irak4["failed"] and irak4["effect"] == LOF
    assert not [v for _, v, k in G.out_edges("R-HSA-5602353", keys=True) if k == "output"]
    assert {d.get("effect") for _, d in G.nodes(data=True) if d.get("disease") and d["kind"] == "reaction"} <= {LOF, GOF, None}


def test_mutants_are_typed_and_wild_type_is_reused(overlaid):
    G, summary, _ = overlaid
    need = requirements(G, "R-HSA-5602353")["all"]
    mutants = next(n for n in need if "IRAK4" in n)
    assert G.nodes[mutants]["logic"] == "OR" and G.nodes[mutants]["contains_variant"]
    leaf = next(u for u, _, k in G.in_edges(mutants, keys=True) if k == "member")
    v = G.nodes[leaf]["variants"][0]
    assert v["uniprot"] == "Q9NWZ3" and v["position"]
    receptor = next(n for n in need if "IRAK4" not in n)
    assert not G.nodes[receptor].get("disease")            # the healthy TLR complex node
    assert summary["entities_reused"] > 0


def test_hypergraph_keeps_disease_attributes(overlaid):
    pytest.importorskip("hypernetx")
    G, _, _ = overlaid
    H = to_hypergraph(G)
    props = H.edges.property_store.get_properties("reactants_R-HSA-5602353")
    assert props["failed"] and props["effect"] == LOF
    assert "products_R-HSA-5602353" not in H.edges           # FailedReaction: no outputs
