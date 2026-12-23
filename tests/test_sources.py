"""
Tests for reactome_graphs.sources (offline — no network calls).

  TestResolveSource  — path / bytes / file-like / cached stable ID / bad input
  TestExtract        — subtree extraction reproduces a pathway
"""

import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from reactome_graphs.parser import ReactomeBioPAX
from reactome_graphs.utils import pathway_reactions
from reactome_graphs.sources import extract_pathway, looks_like_biopax, resolve_source

FIXTURE = Path(__file__).parent / "fixtures" / "R-HSA-139910.xml"
IMMUNE_FILE = Path(__file__).parent.parent / "data" / "biopax3" / "R-HSA-168256.xml"


def graph_size(source, **kw):
    G = ReactomeBioPAX().parse_biopax_into_networkx(source, **kw)
    return G.number_of_nodes(), G.number_of_edges()


class TestResolveSource:
    def test_path(self):
        assert resolve_source(str(FIXTURE)) == str(FIXTURE)

    def test_bytes_and_filelike_parse_identically(self):
        raw = FIXTURE.read_bytes()
        assert graph_size(raw) == graph_size(io.BytesIO(raw)) == graph_size(str(FIXTURE)) == (10, 14)

    def test_cached_stable_id_needs_no_network(self, tmp_path):
        shutil.copy(FIXTURE, tmp_path / "R-HSA-139910.xml")
        p = ReactomeBioPAX()
        p.parse_biopax3_file("R-HSA-139910", cache_dir=tmp_path)
        assert len(p.reactions) == 2

    def test_unknown_string_raises(self):
        with pytest.raises(FileNotFoundError):
            resolve_source("not-a-file-or-id")

    def test_exporter_error_body_is_not_biopax(self):
        assert not looks_like_biopax(
            b"Error in biopax exporter: No operations allowed after connection closed."
        )
        assert looks_like_biopax(FIXTURE.read_bytes())


class TestExtract:
    def test_reextracting_a_pathway_reproduces_it(self, tmp_path):
        out = extract_pathway(FIXTURE, "R-HSA-139910", tmp_path / "x.xml")
        assert graph_size(str(out)) == (10, 14)

    @pytest.mark.skipif(not IMMUNE_FILE.exists(), reason="immune pathway not present")
    def test_subpathway_extract_matches_subtree(self, tmp_path):
        full = ReactomeBioPAX()
        full.parse_biopax3_file(str(IMMUNE_FILE))
        expected = {
            full.reaction_meta[r]["stable_id"]
            for r in pathway_reactions(full, "TCR signaling")
        }
        # stable ID of the "TCR signaling" Pathway element
        bp = "{http://www.biopax.org/release/biopax-level3.owl#}"
        rdf = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
        root = ET.parse(IMMUNE_FILE).getroot()
        xrefs = {x.get(f"{rdf}ID"): x.findtext(f"{bp}id") for x in root.iter(f"{bp}UnificationXref")}
        tcr = next(
            el for el in root.iter(f"{bp}Pathway") if el.findtext(f"{bp}displayName") == "TCR signaling"
        )
        stable_id = next(
            xrefs[x.get(f"{rdf}resource").lstrip("#")]
            for x in tcr.findall(f"{bp}xref")
            if (xrefs.get(x.get(f"{rdf}resource").lstrip("#")) or "").startswith("R-HSA-")
        )

        out = extract_pathway(IMMUNE_FILE, stable_id, tmp_path / f"{stable_id}.xml")
        sub = ReactomeBioPAX()
        sub.parse_biopax3_file(str(out))
        assert {m["stable_id"] for m in sub.reaction_meta.values()} == expected
        # no nextStep may point outside the extracted steps
        for _, (_, nxt) in sub.reactionOrder.items():
            assert all(n in sub.reactionOrder for n in nxt)
