"""
Grafting entities and reactions Reactome lacks.

    uv run pytest tests/test_graft.py -q
"""

from pathlib import Path

import pytest

from reactome_graphs import ReactomeBioPAX
from reactome_graphs.graft import Graft, GraftEntity, GraftReaction

SIGNAL_FILE = Path(__file__).parent.parent / "data" / "biopax3" / "R-HSA-162582.xml"

KINASE = Graft(
    name="test kinase",
    refs={"SHC1": "R-HSA-74680", "p-SHC1": "R-HSA-912321",
          "ATP": ("ATP", "cytosol"), "ADP": ("ADP", "cytosol")},
    entities=[GraftEntity("K", "Test kinase", uniprot="TESTK1")],
    reactions=[GraftReaction("Test kinase phosphorylates SHC1", ["SHC1", "ATP"], ["p-SHC1", "ADP"],
                             catalyst="K")],
)


@pytest.mark.skipif(not SIGNAL_FILE.exists(), reason="Signal Transduction file not present")
class TestGraft:
    @pytest.fixture(scope="class")
    def parsed(self):
        p = ReactomeBioPAX(uniprot_accession_num=True)
        G = p.parse_biopax_into_networkx(str(SIGNAL_FILE), grafts=[KINASE])
        return p, G

    def test_graft_reaction_is_in_the_graph(self, parsed):
        p, G = parsed
        rid = "graft:test kinase:0"
        assert p.reaction_meta[rid]["graft"] == "test kinase"
        assert p.reaction_events[rid]["event_type"] == "phosphorylation"   # classified as usual
        k = p.proteins["graft:K"]["label"]
        assert G.nodes[k]["graft"] == "test kinase"
        assert any(d.get("type") == "catalysis" for _, _, d in G.out_edges(k, data=True))

    def test_unknown_ref_fails_loudly(self):
        p = ReactomeBioPAX(uniprot_accession_num=True)
        p.parse_biopax3_file(str(SIGNAL_FILE))
        bad = Graft("bad", refs={"X": "R-HSA-0"})
        with pytest.raises(LookupError):
            bad.apply(p)
