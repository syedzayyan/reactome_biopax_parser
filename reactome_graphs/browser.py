"""
Entry points for running reactome_graphs inside Pyodide (in-browser Python),
so the BioPAX parsing logic doesn't need a JavaScript rewrite.

Typical browser usage (inside a Pyodide worker):

    import reactome_graphs.browser as rgb
    rgb.ensure_browser_http()

    hits = reactome_graphs.search_pathways("apoptosis")   # user picks one
    graph_json = reactome_graphs.build_pathway_graph_json(hits[0]["id"])
    # hand graph_json (a str) back to JS, e.g. via postMessage

Requires only the base install (networkx/requests/pandas/tqdm) — none of
this touches torch, which stays behind the `gnn` extra and isn't available
in Pyodide anyway.
"""

from __future__ import annotations

import io
import json
import sys

import networkx as nx

from .parser import ReactomeBioPAX
from .utils import fetch_biopax_xml_bytes

_http_patched = False


def ensure_browser_http() -> None:
    """
    Make `requests` work inside Pyodide's browser sandbox.

    Plain `requests` needs raw sockets, which don't exist in the browser —
    `pyodide-http` monkeypatches it to route through the browser's fetch/XHR
    instead. This is a no-op outside Pyodide (detected via
    sys.platform == "emscripten", the standard Pyodide check), so it's safe
    to call unconditionally and costs nothing in normal Python.
    """
    global _http_patched
    if _http_patched or sys.platform != "emscripten":
        return
    import pyodide_http

    pyodide_http.patch_all()
    _http_patched = True


def build_pathway_graph_json(
    pathway_id: str,
    reaction_partners: bool = False,
    include_complexes: bool = True,
    uniprot_accession_num: bool = True,
) -> str:
    """
    Download a Reactome pathway's BioPAX file and parse it straight into the
    node-link JSON string the graph viewer HTML expects — entirely in
    memory, no disk/filesystem access required.

    Args:
        pathway_id: Reactome pathway stable ID (e.g. "R-HSA-199420"), as
            returned by search_pathways().
        reaction_partners: See ReactomeBioPAX.parse_biopax_into_networkx.
        include_complexes: See ReactomeBioPAX.parse_biopax_into_networkx.
        uniprot_accession_num: Passed to the ReactomeBioPAX constructor.

    Returns:
        str: JSON string with "nodes" and "edges" arrays, matching the
        schema index.html's file-input loader parses.
    """
    ensure_browser_http()

    xml_bytes = fetch_biopax_xml_bytes(pathway_id)
    parser = ReactomeBioPAX(uniprot_accession_num=uniprot_accession_num)
    G = parser.parse_biopax_into_networkx(
        io.BytesIO(xml_bytes),
        reaction_partners=reaction_partners,
        include_complexes=include_complexes,
    )

    data = nx.node_link_data(G, edges="edges")
    return json.dumps(data, default=str)
