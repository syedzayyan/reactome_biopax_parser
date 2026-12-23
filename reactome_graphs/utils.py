import re
import time
from typing import List

import pandas as pd
import requests
from tqdm.auto import tqdm

_HIGHLIGHT_TAG_RE = re.compile(r"</?span[^>]*>")


def download_list_of_pathways(save_dir: str = "./"):
    """Download the master list of Reactome pathways.

    Fetches the Reactome pathway list (ReactomePathways.txt) from the Reactome
    database and saves it locally as a text file.

    Args:
        save_dir (str, optional): Directory path to save the file. Defaults to "./".
    """
    res = requests.get("https://reactome.org/download/current/ReactomePathways.txt")
    if res.ok:
        with open(f"{save_dir}list_of_pathways.txt", mode="wb") as file:
            file.write(res.content)
    else:
        ValueError(res)


def fetch_biopax_xml_bytes(id: str) -> bytes:
    """Fetch a single BioPAX Level 3 file's raw XML bytes by Reactome pathway ID.

    Uses the per-pathway exporter only (no bulk fallback). The exporter sometimes answers HTTP 200
    with an error message as the body; that raises instead of returning it.

    Args:
        id (str): Reactome pathway ID (e.g., "R-HSA-199420").

    Returns:
        bytes: The raw BioPAX XML content.
    """
    from .sources import EXPORTER_URL, STABLE_ID, BioPAXFetchError, looks_like_biopax

    m = STABLE_ID.match(id)
    db_id = m.group(2) if m else id
    res = requests.get(EXPORTER_URL.format(db_id=db_id), timeout=60)
    res.raise_for_status()
    if not looks_like_biopax(res.content):
        raise BioPAXFetchError(f"Exporter returned no BioPAX for {id}: {res.content[:120]!r}")
    return res.content


def download_single_biopax_file_by_pathway_id(id: str, save_dir: str = "./", use_bulk: bool = True):
    """Download a single BioPAX Level 3 file by Reactome pathway ID.

    Tries the per-pathway exporter, then falls back to extracting the pathway
    from Reactome's bulk BioPAX download (see ``reactome_graphs.sources``).
    Saves ``{save_dir}/{id}.xml`` and returns its path.

    Args:
        id (str): Reactome pathway ID (e.g., "R-HSA-199420").
        save_dir (str, optional): Directory to save the BioPAX XML file. Defaults to "./".
        use_bulk (bool, optional): Fall back to the bulk download (~174 MB zip)
            if the per-pathway exporter fails. Defaults to True.
    """
    from .sources import fetch_biopax

    return fetch_biopax(id, cache_dir=save_dir, use_bulk=use_bulk)


def search_pathways(query: str, species: str = "Homo sapiens", limit: int = 10) -> List[dict]:
    """Search Reactome pathways by free-text name via the ContentService search API.

    Covers both a fuzzy "user typed something" search and an "exact pathway
    name" lookup — for the latter, the exact match is typically the (or one
    of the) top-ranked entries.

    Args:
        query (str): Free-text search string (e.g. "apoptosis" or an exact
            pathway name like "Signal Transduction").
        species (str, optional): Species filter. Defaults to "Homo sapiens".
        limit (int, optional): Max number of results to return. Defaults to 10.

    Returns:
        List[dict]: Best-match-first list of {"id": stId, "name": clean_name,
            "species": [...]} dicts.
    """
    res = requests.get(
        "https://reactome.org/ContentService/search/query",
        params={"query": query, "species": species, "cluster": "true", "types": "Pathway"},
        timeout=30,
    )
    res.raise_for_status()
    payload = res.json()

    entries = []
    for group in payload.get("results", []):
        entries.extend(group.get("entries", []))

    return [
        {
            "id": e.get("stId") or e.get("id"),
            "name": _HIGHLIGHT_TAG_RE.sub("", e.get("name", "")),
            "species": e.get("species", []),
        }
        for e in entries[:limit]
    ]


def download_biopax_files_by_org(
    save_dir: str = "./", species: str = "Homo sapiens", sleep_timer: int = 30
):
    """Download BioPAX Level 3 files for all pathways of a given organism.

    Reads the list of Reactome pathways, filters by species name, and downloads
    each corresponding BioPAX file sequentially. Retries failed downloads after
    a sleep delay.

    Args:
        save_dir (str, optional): Directory path to save BioPAX files. Defaults to "./".
        species (str, optional): Species name to filter pathways (e.g., "Homo sapiens"). Defaults to "Homo sapiens".
        sleep_timer (int, optional): Delay (in seconds) before retrying a failed download. Defaults to 30.
    """
    list_of_pathways = pd.read_csv(
        "./data/list_of_pathways.txt", delimiter="\t", names=["id", "name", "species"]
    )
    list_of_pathways = list_of_pathways[list_of_pathways.species == species]
    for ids in tqdm(list_of_pathways.id):
        try:
            download_single_biopax_file_by_pathway_id(ids, save_dir)
        except Exception as e:
            print(e)
            time.sleep(sleep_timer)
            download_single_biopax_file_by_pathway_id(ids, save_dir)


def query_entities_to_json(save_dir: str = "./", reactome_id: str = "R-HSA-198171"):
    request_url = f"https://reactome.org/ContentService/data/query/{reactome_id}"
    res = requests.get(request_url, stream=True)
    if res.ok:
        with open(f"{save_dir}{reactome_id}.json", "wb") as out_file:
            out_file.write(res.content)
    else:
        ValueError(res)


def download_uniprot_json_from_accession_id(uniprot_ids: List[str]):
    for ids in tqdm(uniprot_ids):
        res = requests.get(
            f"https://www.ebi.ac.uk/proteins/api/proteins/{ids}", stream=True
        )
        request_success = False
        while not request_success:
            if res.ok:
                with open(f"./data/protein_json/{ids}.json", "wb") as out_file:
                    out_file.write(res.content)
                    request_success = True
            else:
                time.sleep(0.1)


def normalise_uniprot(accession: str | None) -> str:
    """'UniProt:P43403-2' -> 'P43403'."""
    return (accession or "").removeprefix("UniProt:").split("-")[0]


def pathway_reactions(parser, pathway_name: str) -> set[str]:
    """All reaction IDs in the sub-pathway tree rooted at ``pathway_name``."""
    by_name = {name: pid for pid, name in parser.pathway_names.items()}
    if pathway_name not in by_name:
        raise KeyError(f"Unknown pathway {pathway_name!r}")
    out: set[str] = set()
    stack, seen = [by_name[pathway_name]], set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        for comp in parser.pathway_components.get(pid, ()):
            if comp in parser.reactions:
                out.add(comp)
            elif comp in parser.pathway_components:
                stack.append(comp)
    return out
