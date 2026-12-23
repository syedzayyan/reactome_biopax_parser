"""
Tests for reaction event-type labelling and bp:Control (regulation) parsing.

  TestTextPatterns   — keyword classifier over reaction names (pure, fast)
  TestModClasses     — PSI-MOD term -> modification class
  TestSmallFixture   — R-HSA-139910 (committed fixture): structural labels
  TestImmune         — R-HSA-168256 (data/biopax3, skipped if absent):
                       Control parsing and regulation edges
"""

from pathlib import Path

import pytest

from reactome_graphs.parser import ReactomeBioPAX
from reactome_graphs.parser.event_types import modification_class, text_event_types

SMALL_PATHWAY_FILE = Path(__file__).parent / "fixtures" / "R-HSA-139910.xml"
IMMUNE_PATHWAY_FILE = (
    Path(__file__).parent.parent / "data" / "biopax3" / "R-HSA-168256.xml"
)


class TestTextPatterns:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("SRPK1 phosphorylates PRM1 in PRM1:dsDNA", "phosphorylation"),
            ("PTPN22 dephosphorylates LCK", "dephosphorylation"),
            ("ZFP36L2 binds CNOT6L of CCR4-CNOT complex", "binding"),
            ("NPM2 dissociates p-S9-PRM1 from HIRA", "dissociation"),
            ("UHRF1:DPPA3 translocates from the nucleoplasm to the cytosol", "translocation"),
            ("Caspase-3 cleaves pro-interleukin-16", "cleavage"),
            ("TRAF2,6 ubiquitinates NLRC5", "ubiquitination"),
            ("USP18 deubiquitinates TAK1", "deubiquitination"),
        ],
    )
    def test_primary_keyword(self, name, expected):
        assert text_event_types(name)[0] == expected

    def test_dissociation_is_not_binding(self):
        assert "binding" not in text_event_types("X dissociates from Y")

    def test_no_keywords(self):
        assert text_event_types("Nitrite ion and HNO2 form a conjugated acid-base pair") == []


class TestModClasses:
    @pytest.mark.parametrize(
        "term, expected",
        [
            ("O-phospho-L-serine", "phosphorylation"),
            ("O4'-phospho-L-tyrosine", "phosphorylation"),
            ("ubiquitinylated lysine", "ubiquitination"),
            ("S-farnesyl-L-cysteine methyl ester", "lipidation"),
            ("O5-glucosylgalactosyl-L-hydroxylysine", "glycosylation"),
            ("N6-acetyl-L-lysine", "acetylation"),
            ("half cystine", "modification"),
        ],
    )
    def test_class(self, term, expected):
        assert modification_class(term) == expected


class TestSmallFixture:
    @pytest.fixture(scope="class")
    def parser(self):
        p = ReactomeBioPAX()
        p.parse_biopax3_file(str(SMALL_PATHWAY_FILE))
        return p

    def test_structural_phosphorylation(self, parser):
        ev = parser.reaction_events["BiochemicalReaction1"]
        assert ev["event_type"] == "phosphorylation"
        assert ev["event_source"] == "structure"
        assert ev["modifications_gained"]

    def test_translocation(self, parser):
        assert parser.reaction_events["BiochemicalReaction2"]["event_type"] == "translocation"

    def test_every_edge_has_event_type(self):
        G = ReactomeBioPAX().parse_biopax_into_networkx(str(SMALL_PATHWAY_FILE))
        for *_, d in G.edges(data=True):
            if d["type"] != "complex_component":
                assert d.get("event_type"), d


@pytest.mark.skipif(not IMMUNE_PATHWAY_FILE.exists(), reason="immune pathway not present")
class TestImmune:
    @pytest.fixture(scope="class")
    def parsed(self):
        p = ReactomeBioPAX(uniprot_accession_num=True)
        G = p.parse_biopax_into_networkx(str(IMMUNE_PATHWAY_FILE))
        return p, G

    def test_controls_parsed(self, parsed):
        p, _ = parsed
        n = sum(len(v) for v in p.control_dets.values())
        assert n == 310  # 178 INHIBITION + 132 ACTIVATION in this release

    def test_multiple_controls_per_reaction_kept(self, parsed):
        p, _ = parsed
        assert any(len(v) > 1 for v in p.control_dets.values())

    def test_regulation_edges(self, parsed):
        _, G = parsed
        reg = [d for *_, d in G.edges(data=True) if d["type"] == "regulation"]
        assert reg
        assert {d["control_type"] for d in reg} == {"ACTIVATION", "INHIBITION"}

    def test_regulation_can_be_disabled(self):
        G = ReactomeBioPAX().parse_biopax_into_networkx(
            str(IMMUNE_PATHWAY_FILE), include_regulation=False
        )
        assert not any(d["type"] == "regulation" for *_, d in G.edges(data=True))
