"""
Getting BioPAX into the parser: local files, stable IDs, URLs, bytes.

``resolve_source`` turns anything the parser accepts into something
``xml.etree.ElementTree.parse`` can read:

    "data/biopax3/R-HSA-168256.xml"   existing path        -> path
    "R-HSA-168256"                    Reactome stable ID   -> cached file
    "https://.../file.owl"            URL                  -> bytes
    b"<?xml ..."                      raw XML              -> BytesIO
    open(...) / io.BytesIO(...)       file-like            -> as is

A stable ID is looked up in ``cache_dir`` first. If it isn't cached:

    1. Reactome's per-pathway BioPAX exporter is tried. It sometimes answers
       HTTP 200 with an error message as the body ("Error in biopax
       exporter: ..."), so the response is validated before it's saved.
    2. Otherwise the species' bulk file is downloaded once from
       https://reactome.org/download/current/biopax.zip (one .owl per
       species, ~330 MB for human) and the pathway's subtree is extracted:
       the pathway, its sub-pathways, their PathwaySteps, and every element
       those reference. nextStep links leaving the subtree are dropped so the
       extract doesn't pull in neighbouring pathways.
"""

from __future__ import annotations

import os
import io
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import BinaryIO, Union

import requests

BIOPAX = "http://www.biopax.org/release/biopax-level3.owl#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_ID = f"{{{RDF}}}ID"
_RES = f"{{{RDF}}}resource"

EXPORTER_URL = "https://reactome.org/ReactomeRESTfulAPI/RESTfulWS/biopaxExporter/Level3/{db_id}"
CONTENT_QUERY_URL = "https://reactome.org/ContentService/data/query/{stable_id}"
# Every past release stays served at /download/<n>/, and "current" moves each
# quarter. REACTOME_RELEASE pins the bulk file so a rebuild is reproducible;
# unset, it follows current as before. Note this pins the *bulk* path only --
# the per-pathway exporter tried first in fetch_biopax has no release argument
# and always answers for the current one.
BULK_URL = "https://reactome.org/download/{}/biopax.zip".format(
    os.environ.get("REACTOME_RELEASE", "current"))
DEFAULT_CACHE = Path("data/biopax3")
_HEADERS = {"User-Agent": "reactome-graphs"}

STABLE_ID = re.compile(r"^R-([A-Z]{3})-(\d+)$")
SPECIES_FILES = {
    "HSA": "Homo_sapiens.owl", "MMU": "Mus_musculus.owl", "RNO": "Rattus_norvegicus.owl",
    "BTA": "Bos_taurus.owl", "CFA": "Canis_familiaris.owl", "GGA": "Gallus_gallus.owl",
    "XTR": "Xenopus_tropicalis.owl", "DRE": "Danio_rerio.owl", "DME": "Drosophila_melanogaster.owl",
    "CEL": "Caenorhabditis_elegans.owl", "SCE": "Saccharomyces_cerevisiae.owl",
    "SPO": "Schizosaccharomyces_pombe.owl", "DDI": "Dictyostelium_discoideum.owl",
    "PFA": "Plasmodium_falciparum.owl", "SSC": "Sus_scrofa.owl",
}

Source = Union[str, Path, bytes, BinaryIO]


class BioPAXFetchError(RuntimeError):
    pass


def looks_like_biopax(content: bytes) -> bool:
    head = content[:4096]
    return b"<rdf:RDF" in head or (b"<?xml" in head and b"biopax" in content[:65536])


def resolve_source(source: Source, cache_dir: str | Path = DEFAULT_CACHE):
    """Return a path or binary file object that ``ET.parse`` can read."""
    if isinstance(source, (bytes, bytearray)):
        return io.BytesIO(source)
    if hasattr(source, "read"):
        return source
    s = str(source)
    if Path(s).exists():
        return s
    if STABLE_ID.match(s):
        return str(fetch_biopax(s, cache_dir=cache_dir))
    if s.startswith(("http://", "https://")):
        r = requests.get(s, timeout=120, headers=_HEADERS)
        r.raise_for_status()
        if not looks_like_biopax(r.content):
            raise BioPAXFetchError(f"{s} did not return BioPAX: {r.content[:120]!r}")
        return io.BytesIO(r.content)
    raise FileNotFoundError(
        f"{s!r} is not an existing file, a Reactome stable ID (R-HSA-123) or a URL"
    )


def fetch_biopax(
    stable_id: str,
    cache_dir: str | Path = DEFAULT_CACHE,
    use_bulk: bool = True,
    force: bool = False,
) -> Path:
    """Path to the BioPAX file for a Reactome pathway, downloading if needed."""
    m = STABLE_ID.match(stable_id)
    if not m:
        raise ValueError(f"Not a Reactome stable ID: {stable_id!r}")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{stable_id}.xml"
    if out.exists() and not force:
        return out

    content = _try_exporter(m.group(2))
    if content is not None:
        out.write_bytes(content)
        return out
    if not use_bulk:
        raise BioPAXFetchError(
            f"Per-pathway exporter failed for {stable_id} and use_bulk=False"
        )
    species_file = SPECIES_FILES.get(m.group(1))
    if species_file is None:
        raise BioPAXFetchError(f"No bulk BioPAX file known for species {m.group(1)}")
    bulk = download_bulk_species(species_file, cache_dir / "_bulk")
    extract_pathway(bulk, stable_id, out)
    return out


def _try_exporter(db_id: str) -> bytes | None:
    try:
        r = requests.get(EXPORTER_URL.format(db_id=db_id), timeout=300, headers=_HEADERS)
    except requests.RequestException:
        return None
    if r.ok and looks_like_biopax(r.content):
        return r.content
    return None


def download_bulk_species(species_file: str, bulk_dir: str | Path) -> Path:
    """Download biopax.zip once and unpack one species' .owl into ``bulk_dir``."""
    bulk_dir = Path(bulk_dir)
    bulk_dir.mkdir(parents=True, exist_ok=True)
    owl = bulk_dir / species_file
    if owl.exists():
        return owl
    zpath = bulk_dir / "biopax.zip"
    if not zpath.exists():
        tmp = zpath.with_suffix(".part")
        with requests.get(BULK_URL, stream=True, timeout=600, headers=_HEADERS) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                shutil.copyfileobj(r.raw, fh, length=1 << 20)
        tmp.rename(zpath)
    with zipfile.ZipFile(zpath) as z:
        with z.open(species_file) as src, open(owl, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    return owl


def extract_pathway(bulk_owl: str | Path, stable_id: str, out_path: str | Path) -> Path:
    """Write the sub-document for one pathway of a bulk BioPAX file."""
    ET.register_namespace("rdf", RDF)
    ET.register_namespace("bp", BIOPAX)
    ET.register_namespace("rdfs", "http://www.w3.org/2000/01/rdf-schema#")
    ET.register_namespace("owl", "http://www.w3.org/2002/07/owl#")
    ET.register_namespace("xsd", "http://www.w3.org/2001/XMLSchema#")
    tree = ET.parse(bulk_owl)
    root = tree.getroot()
    by_id = {el.get(_ID): el for el in root if el.get(_ID)}

    def ref(el):
        return el.get(_RES, "").lstrip("#")

    # find the Pathway whose Reactome xref is the stable ID
    stable_xrefs = {
        el.get(_ID)
        for el in root.iter(f"{{{BIOPAX}}}UnificationXref")
        if (el.findtext(f"{{{BIOPAX}}}id") or "") == stable_id
    }
    start = next(
        (
            pid
            for pid, el in by_id.items()
            if el.tag == f"{{{BIOPAX}}}Pathway"
            and any(ref(x) in stable_xrefs for x in el.findall(f"{{{BIOPAX}}}xref"))
        ),
        None,
    )
    if start is None:
        raise BioPAXFetchError(f"{stable_id} not found as a Pathway in {bulk_owl}")

    # 1) pathway subtree and its steps
    pathways, stack = set(), [start]
    while stack:
        pid = stack.pop()
        if pid in pathways:
            continue
        pathways.add(pid)
        for c in by_id[pid].findall(f"{{{BIOPAX}}}pathwayComponent"):
            cid = ref(c)
            if cid in by_id and by_id[cid].tag == f"{{{BIOPAX}}}Pathway":
                stack.append(cid)
    steps = {
        ref(s)
        for pid in pathways
        for s in by_id[pid].findall(f"{{{BIOPAX}}}pathwayOrder")
    }

    # 2) closure over references; nextStep only within the subtree's steps
    keep, stack = set(), [start, *steps]
    while stack:
        eid = stack.pop()
        if eid in keep or eid not in by_id:
            continue
        keep.add(eid)
        for child in by_id[eid]:
            target = ref(child)
            if not target:
                continue
            if child.tag == f"{{{BIOPAX}}}nextStep" and target not in steps:
                continue
            if child.tag == f"{{{BIOPAX}}}pathwayComponent" and (
                by_id.get(target) is not None
                and by_id[target].tag == f"{{{BIOPAX}}}Pathway"
                and target not in pathways
            ):
                continue
            stack.append(target)

    new_root = ET.Element(root.tag, root.attrib)
    for el in root:
        eid = el.get(_ID)
        # keep referenced elements, plus the owl:Ontology header (no rdf:ID)
        if (eid is None and not el.tag.endswith("}Ontology")) or (eid is not None and eid not in keep):
            continue
        new_el = ET.SubElement(new_root, el.tag, el.attrib)
        new_el.text, new_el.tail = el.text, el.tail
        for child in el:
            if child.tag == f"{{{BIOPAX}}}nextStep" and ref(child) not in steps:
                continue
            new_el.append(child)
    out_path = Path(out_path)
    ET.ElementTree(new_root).write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


__all__ = [
    "resolve_source",
    "fetch_biopax",
    "extract_pathway",
    "download_bulk_species",
    "looks_like_biopax",
    "BioPAXFetchError",
]
