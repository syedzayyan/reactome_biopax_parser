"""
Entity states and node labels on graph nodes.

    uv run pytest tests/test_entity_states.py -q
"""

from collections import defaultdict
from pathlib import Path

import pytest

from reactome_graphs import ReactomeBioPAX
from reactome_graphs.parser.entity_states import short_site

MAPK_FILE = Path(__file__).parent.parent / "data" / "biopax3" / "R-HSA-5683057.xml"


def test_short_site():
    assert short_site("O4'-phospho-L-tyrosine", 349) == "pY349"
    assert short_site("O-phospho-L-serine", None) == "pS"
    assert short_site("S-palmitoyl-L-cysteine", 180) == "palmitoylC180"


@pytest.fixture(scope="module")
def mapk():
    p = ReactomeBioPAX(uniprot_accession_num=True)
    G = p.parse_biopax_into_networkx(str(MAPK_FILE))
    return p, G


@pytest.mark.skipif(not MAPK_FILE.exists(), reason="MAPK family signaling file not present")
class TestMapkStates:
    def test_no_label_merges_distinct_states(self, mapk):
        p, _ = mapk
        states = defaultdict(set)
        for store in (p.proteins, p.molecules, p.dna, p.rna, p.physical_entity, p.complexes):
            for rec in store.values():
                states[rec["label"]].add(rec["state_key"])
        assert all(len(s) == 1 for s in states.values())

    def test_braf_states_are_separate_nodes(self, mapk):
        _, G = mapk
        braf = [n for n in G if n.startswith("BRAF (") and n.endswith("[cytosol]")]
        assert len(braf) > 1   # used to be one "BRAF [cytosol]" node
        mods = {G.nodes[n]["state_key"] for n in braf}
        assert len(mods) == len(braf)

    def test_nodes_carry_state_key(self, mapk):
        _, G = mapk
        assert all("state_key" in d for _, d in G.nodes(data=True))
