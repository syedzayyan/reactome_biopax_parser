"""
Tests for reactome_graphs.variants (no network: Content Service not called).

  TestChangeTokens  — protein-change parsing from display names
  TestStubParser    — removal features, residue usage on a stub
  TestSignalDisease — R-HSA-5663202 (data/biopax3, skipped if absent)
"""

from pathlib import Path

import pytest

from reactome_graphs.parser import ReactomeBioPAX
from reactome_graphs.variants import (
    extract_variant_entities,
    parse_change_tokens,
    residue_usage,
)

SIGNAL_DISEASE_FILE = (
    Path(__file__).parent.parent / "data" / "biopax3" / "R-HSA-5663202.xml"
)


class TestChangeTokens:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("EGFR L858R", [("L858R", "substitution", 858, "L", "R", None)]),
            ("TP53 R175*", [("R175*", "nonsense", 175, "R", "*", None)]),
            ("IRAK4 Q293X", [("Q293X", "nonsense", 293, "Q", "*", None)]),
            ("EGFR E746_A750del", [("E746_A750del", "deletion", 746, "E", None, 750)]),
            ("MYD88 L230Afs*188", [("L230Afs*188", "frameshift", 230, "L", None, None)]),
        ],
    )
    def test_tokens(self, name, expected):
        got = [(v.label, v.kind, v.position, v.ref, v.alt, v.end)
               for v in parse_change_tokens("P0", name)]
        assert got == expected

    def test_compound_name(self):
        labels = [v.label for v in parse_change_tokens("P0", "EGFR E746_A750del;T790M")]
        assert labels == ["E746_A750del", "T790M"]

    @pytest.mark.parametrize("name", ["p-Y1068-EGFR", "PI3K", "S1PR1", "CD3", "H2O", "C5b"])
    def test_no_false_positives(self, name):
        assert parse_change_tokens("P0", name) == []


class Stub:
    """R1: KIN phosphorylates SUB at Y10 (creates); R2: GRB binds p-Y10-SUB (requires)."""

    def __init__(self):
        phos = ("O4'-phospho-L-tyrosine", 10)
        self.proteins = {
            "SUB": {"name": "SUB", "uniprot_id": "UniProt:PS", "members": [], "modification_sites": []},
            "pSUB": {"name": "p-Y10-SUB", "uniprot_id": "UniProt:PS", "members": [], "modification_sites": [phos]},
            "KIN": {"name": "KIN", "uniprot_id": "UniProt:PK", "members": [], "modification_sites": []},
            "GRB": {"name": "GRB", "uniprot_id": "UniProt:PG", "members": [], "modification_sites": []},
            "SUBmut": {"name": "SUB Y10F", "uniprot_id": "UniProt:PS", "members": [],
                       "modification_sites": [("L-tyrosine removal", 10)], "xref": []},
        }
        self.molecules, self.dna, self.rna, self.physical_entity = {}, {}, {}, {}
        self.complexes = {"GRB:pSUB": {"components": ["GRB", "pSUB"], "members": []}}
        self.reactions = {"R1": (["SUB"], ["pSUB"], "reaction"),
                          "R2": (["GRB", "pSUB"], ["GRB:pSUB"], "reaction")}
        self.catalysis_dets = {"R1": {"controller": "KIN", "controlType": "ACTIVATION"}}
        self.control_dets = {}
        self.reaction_meta = {"R1": {"stable_id": "R-1"}, "R2": {"stable_id": "R-2"}}
        self.relationship_xrefs = {}


class TestStubParser:
    def test_residue_usage(self):
        usage = residue_usage(Stub())
        assert usage[("PS", 10)] == {"R-1": {"creates"}, "R-2": {"requires"}}

    def test_removal_feature_merges_with_name(self):
        ves = extract_variant_entities(Stub())
        assert set(ves) == {"SUBmut"}
        (v,) = ves["SUBmut"].variants
        assert (v.label, v.position, v.ref, v.alt) == ("Y10F", 10, "Y", "F")


@pytest.mark.skipif(not SIGNAL_DISEASE_FILE.exists(), reason="disease file not present")
class TestSignalDisease:
    @pytest.fixture(scope="class")
    def variants(self):
        p = ReactomeBioPAX(uniprot_accession_num=True)
        p.parse_biopax3_file(str(SIGNAL_DISEASE_FILE))
        return extract_variant_entities(p)

    def test_egfr_l858r(self, variants):
        ve = next(ve for ve in variants.values() if ve.name == "EGFR L858R")
        assert ve.uniprot == "P00533"
        (v,) = ve.variants
        assert (v.position, v.ref, v.alt, v.kind) == (858, "L", "R", "substitution")
        assert "COSM12979" in ve.cosmic

    def test_many_variants(self, variants):
        assert len(variants) > 400
