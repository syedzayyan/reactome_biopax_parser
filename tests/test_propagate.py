"""
Propagation through cascades: knockouts, cell context, disease variants.

    PYTHONPATH=. uv run --no-sync --with pytest python -m pytest tests/test_propagate.py -q
"""

from pathlib import Path

import networkx as nx
import pytest

from reactome_graphs.cascades import build_cascades
from reactome_graphs.context import CellContext, Expression
from reactome_graphs.propagate import ABSENT, BLOCKED, CUT, FIRES, propagate, scenario

DATA = Path(__file__).parent.parent / "data" / "biopax3"
DISEASE = DATA / "R-HSA-1643685.xml"
REACTION_INFO = Path(__file__).parent.parent / "data" / "reactome_reaction_info.json"


def _protein(G, n, gene, location="cytosol", **kw):
    G.add_node(n, kind="entity", entity_type="protein", logic=None, gene=gene, location=location, name=n, **kw)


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
    """R1: A -> pA (by K);  R2: pA -> ppA;  R3: ppA + B -> ppA:B;  A and K
    are starting material, B is a set of B1 / B2."""
    G = nx.MultiDiGraph()
    _protein(G, "A", "GA")
    _protein(G, "K", "GK")
    _protein(G, "pA", "GA", modifications=["p"])
    _protein(G, "ppA", "GA", modifications=["p", "p"])
    _protein(G, "B1", "GB1")
    _protein(G, "B2", "GB2")
    G.add_node("B", kind="entity", entity_type="protein", logic="OR", name="B", location="cytosol")
    G.add_edge("B1", "B", key="member")
    G.add_edge("B2", "B", key="member")
    G.add_node("ppA:B", kind="entity", entity_type="complex", logic="AND", name="ppA:B", location="cytosol")
    G.add_edge("ppA", "ppA:B", key="component")
    G.add_edge("B", "ppA:B", key="component")
    _reaction(G, "R1", 0, ["A"], ["pA"], catalyst="K")
    _reaction(G, "R2", 1, ["pA"], ["ppA"])
    _reaction(G, "R3", 2, ["ppA", "B"], ["ppA:B"])
    G.add_edge("R1", "R2", key="next_step", flow="direct")
    G.add_edge("R2", "R3", key="next_step", flow="direct")
    return G


def test_wild_type_fires(chain):
    assert set(propagate(chain).values()) == {FIRES}


def test_knockout_absent_then_cut(chain):
    s = scenario(chain, genes=["GK"])["status"]
    assert s == {"R1": ABSENT, "R2": CUT, "R3": CUT}


def test_set_needs_one_member(chain):
    assert scenario(chain, genes=["GB1"])["status"]["R3"] == FIRES
    assert scenario(chain, genes=["GB1", "GB2"])["status"]["R3"] == ABSENT


def test_blocked_and_forced(chain):
    assert propagate(chain, blocked={"R2"}) == {"R1": FIRES, "R2": BLOCKED, "R3": CUT}
    assert propagate(chain, blocked={"R1"}, forced={"R2"})["R3"] == FIRES


def test_context(chain):
    expr = Expression({"cell": {"GA": 5, "GK": 0, "GB1": 3, "GB2": 0}}, threshold=1, measure="nTPM")
    CellContext(expr).apply(chain)
    s = scenario(chain, context="cell")
    assert s["status"] == {"R1": ABSENT, "R2": CUT, "R3": CUT} and s["last_step"] is None


@pytest.fixture(scope="module")
def cascades():
    files = ["R-HSA-202403", "R-HSA-109606", "R-HSA-195253"]
    if not all((DATA / f"{f}.xml").exists() for f in files):
        pytest.skip("BioPAX files not present")
    _, found = build_cascades(DATA, pathways=files, progress=False)
    return {c.graph["id"]: c for c in found}


def _named(C, name):
    return next(n for n, d in C.nodes(data=True) if d.get("name", "").startswith(name) and not d.get("disease"))


@pytest.mark.parametrize("genes, dag, nfkb", [
    (["ZAP70"], CUT, CUT), (["LCK"], CUT, CUT), (["LAT"], CUT, CUT),
    (["BCL10"], FIRES, CUT), (["MALT1"], FIRES, CUT),
    (["CSK"], FIRES, FIRES),          # an inhibitor: basal Lck is starting material
    (["PTPN22"], FIRES, FIRES),
])
def test_tcr_knockouts(cascades, genes, dag, nfkb):
    C = cascades["R-HSA-202403"]
    s = scenario(C, genes=genes)["status"]
    assert s[_named(C, "PLC-gamma1 hydrolyses PIP2")] == dag
    assert s[_named(C, "Released NF-kB complex")] == nfkb


def test_bax_bak_redundant(cascades):
    C = cascades["R-HSA-109606"]
    casp3 = _named(C, "Cleavage of Procaspase-3 by the apoptosome")
    assert scenario(C, genes=["BAX"])["status"][casp3] == FIRES
    assert scenario(C, genes=["BAX", "BAK1"])["status"][casp3] == CUT


def test_wild_type_complete(cascades):
    for C in cascades.values():
        assert scenario(C)["counts"]["fires"] == C.graph["reactions"]


@pytest.mark.skipif(not (DISEASE.exists() and REACTION_INFO.exists()), reason="Disease file not present")
def test_apc_loss_stops_beta_catenin_degradation():
    import json

    from reactome_graphs.parser import ReactomeBioPAX
    from reactome_graphs.parser.disease_reaction_graph import overlay_disease

    _, found = build_cascades(DATA, pathways=["R-HSA-195253"], min_coherence=0.6, progress=False)
    C = next(c for c in found if any(d.get("name", "").startswith("Degradation of ubiquitinated beta catenin")
                                     for _, d in c.nodes(data=True)))
    dp = ReactomeBioPAX(uniprot_accession_num=True)
    dp.parse_biopax3_file(str(DISEASE))
    overlay_disease(C, dp, reaction_info=json.loads(REACTION_INFO.read_text()), linked_only=True)
    degradation = _named(C, "Degradation of ubiquitinated beta catenin")
    assert scenario(C)["status"][degradation] == FIRES
    for gene in ("APC", "AXIN1", "CTNNB1"):
        s = scenario(C, variants=gene)
        assert s["counts"][BLOCKED] and s["status"][degradation] == CUT


def test_supplied_partner_counts_as_present(chain):
    expr = Expression({"cell": {"GA": 5, "GK": 0, "GB1": 3, "GB2": 0}}, threshold=1, measure="nTPM")
    CellContext(expr, supplied=["GK"]).apply(chain)
    assert scenario(chain, context="cell")["status"]["R1"] == FIRES
    G = chain.copy()
    CellContext(expr, supplied=["G*"]).apply(G)               # prefix
    assert set(scenario(G, context="cell")["status"].values()) == {FIRES}


def test_handoffs_and_overlap(chain):
    from reactome_graphs.cascades import handoffs, step_overlap

    rows = {(r["a"], r["b"]): r for r in handoffs(chain, detail=True)}
    r = rows[("R2", "R3")]
    assert r["outputs"] == {"ppA": "as_is"}
    assert r["needs"] == {"ppA": "from_a", "B": "outside"}
    ov = step_overlap(chain)
    assert [o["step"] for o in ov] == [0, 1]
    assert ov[1]["states"] == 1 / 4                           # {pA, ppA} vs {ppA, B, ppA:B}
    assert ov[0]["proteins"] is None                          # no UniProt in the toy graph


def test_tcr_jurkat_needs_mhc_from_partner(cascades):
    hpa = DATA.parent / "hpa" / "rna_celline_subset.tsv"
    if not hpa.exists():
        pytest.skip("HPA subset not present")
    from reactome_graphs.context import MHC_PARTNER, hpa_table

    expr = hpa_table(hpa, contexts=["JURKAT", "K-562"])
    C = cascades["R-HSA-202403"].copy()
    CellContext(expr).apply(C)
    alone = scenario(C, context="JURKAT")["last_step"]
    CellContext(expr, supplied=MHC_PARTNER).apply(C)
    assert scenario(C, context="JURKAT")["last_step"] > alone
    assert scenario(C, context="K-562")["counts"][FIRES] == 0
