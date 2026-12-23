"""
Cell context overlay: expression tables (HPA, Tabula Sapiens pseudobulk)
and absence following AND / OR on the reaction graph.

    uv run pytest tests/test_context.py -q
"""

from pathlib import Path

import numpy as np
import pytest

from reactome_graphs import ReactomeBioPAX
from reactome_graphs.context import CellContext, Expression, context_subgraph, hpa_table, tabula_sapiens

FIXTURE = Path(__file__).parent / "fixtures" / "R-HSA-139910.xml"
SIGNAL_FILE = Path(__file__).parent.parent / "data" / "biopax3" / "R-HSA-162582.xml"
HPA_FILE = Path(__file__).parent.parent / "data" / "hpa" / "rna_celline_A431_A549_K562.tsv"


@pytest.fixture
def fixture_graph():
    return ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_reaction_graph(str(FIXTURE))


def test_absence_follows_and(fixture_graph):
    G = fixture_graph
    expr = Expression({"no_DLC2": {"DYNLL2": 0.0, "BMF": 50.0, "MAPK8": 20.0},
                       "all": {"DYNLL2": 5.0, "BMF": 50.0, "MAPK8": 20.0}}, threshold=1.0, measure="nTPM")
    summary = CellContext(expr).apply(G)
    absent = {n for n, d in G.nodes(data=True) if not d["present"]["no_DLC2"]}
    assert absent == {"DLC2 [plasma membrane]", "BMF sequestered to dynein (DLC2) [plasma membrane]",
                      "Dynein (DLC2) on microtubules [plasma membrane]", "R-HSA-139908"}
    assert all(d["present"]["all"] for _, d in G.nodes(data=True))
    assert G.nodes["DLC2 [plasma membrane]"]["expression"] == {"no_DLC2": 0.0, "all": 5.0}
    assert summary["no_DLC2"]["reactions_possible"] == 1
    assert "R-HSA-139908" not in context_subgraph(G, "no_DLC2")


def test_unmeasured_genes_count_as_present(fixture_graph):
    G = fixture_graph
    CellContext(Expression({"x": {"BMF": 50.0}}, 1.0, "nTPM")).apply(G)
    assert G.nodes["JNK1 [cytosol]"]["present"]["x"] and G.nodes["JNK1 [cytosol]"]["unmeasured"]


@pytest.mark.skipif(not SIGNAL_FILE.exists(), reason="Signal Transduction file not present")
def test_sets_survive_while_any_member_is_present():
    G = ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_reaction_graph(str(SIGNAL_FILE))
    egf_like = "[OR] EGF-like ligands [extracellular region] #R-HSA-9624194"
    members = {G.nodes[u]["gene"] for u, _, k in G.in_edges(egf_like, keys=True) if k == "member"}
    only_egf = {g: (5.0 if g == "EGF" else 0.0) for g in members}
    CellContext(Expression({"egf": only_egf, "none": dict.fromkeys(members, 0.0)}, 1.0, "nTPM"),
                external=()).apply(G)
    assert G.nodes[egf_like]["present"]["egf"]
    assert not G.nodes[egf_like]["present"]["none"]
    assert G.nodes["EGF [extracellular region]"]["present"]["none"] is False


@pytest.mark.skipif(not HPA_FILE.exists(), reason="HPA extract not present")
def test_hpa_table():
    expr = hpa_table(HPA_FILE)
    assert expr.contexts == ["A-431", "A-549", "K-562"]
    assert expr.expressed("A-431", "EGFR") and expr.expressed("K-562", "EGFR") is False
    assert expr.expressed("K-562", "NOT_A_GENE") is None


def test_tabula_sapiens_pseudobulk():
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    import scipy.sparse as sp

    # 30 T cells (CD3E in all, EGFR in none), 25 B cells (CD19 in 5), 3 rare cells
    X = np.zeros((58, 3))
    X[:30, 0] = 1
    X[30:35, 2] = 2
    obs = pd.DataFrame({"cell_type": ["T cell"] * 30 + ["B cell"] * 25 + ["rare"] * 3,
                        "tissue": ["blood"] * 50 + ["spleen"] * 8}, index=[f"c{i}" for i in range(58)])
    var = pd.DataFrame({"feature_name": ["CD3E", "EGFR", "CD19"]}, index=["ENSG1", "ENSG2", "ENSG3"])
    ad = anndata.AnnData(sp.csr_matrix(X), obs=obs, var=var)
    expr = tabula_sapiens(ad, min_fraction=0.1, min_cells=20)
    assert expr.contexts == ["B cell", "T cell"]                 # "rare" has < 20 cells
    assert expr.values["T cell"]["CD3E"] == 1.0
    assert expr.values["B cell"]["CD19"] == pytest.approx(0.2) and expr.expressed("B cell", "CD19")
    assert not expr.expressed("T cell", "EGFR")
    assert expr.extra["mean"]["B cell"]["CD19"] == pytest.approx(10 / 25)
    by_tissue = tabula_sapiens(ad, groupby=["tissue", "cell_type"], obs_filter={"tissue": "blood"}, min_cells=1)
    assert by_tissue.contexts == ["blood | B cell", "blood | T cell"]
