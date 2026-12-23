"""
Reactome release dates, for time-split evaluation.

Only events (reactions, pathways) carry a ``releaseDate`` in Reactome; an
entity's first appearance is the earliest release date of any reaction that
uses it. BioPAX exports don't include dates, so they come from the Content
Service (batched, cached as JSON; each ID is fetched once).

    from reactome_graphs.release import fetch_release_dates
    dates = fetch_release_dates(stable_ids, cache_path="data/release_dates.json")
    G = parser.parse_biopax_into_networkx("R-HSA-162582.xml", release_dates=dates)
    # reaction edges now carry release_date; parser.reaction_meta[r]["release_date"] too
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

CONTENT_SERVICE = "https://reactome.org/ContentService/data/query/ids"
DEFAULT_CACHE = Path("data") / "release_dates.json"


def fetch_release_dates(
    stable_ids: Iterable[str],
    cache_path: str | Path | None = DEFAULT_CACHE,
    batch_size: int = 20,
    timeout: float = 60.0,
    retries: int = 5,
) -> dict[str, str | None]:
    """{stable ID: 'YYYY-MM-DD' or None (not an event / unknown)}."""
    path = Path(cache_path) if cache_path else None
    cache: dict = json.loads(path.read_text()) if path and path.exists() else {}
    todo = [s for s in dict.fromkeys(stable_ids) if s and s.startswith("R-") and s not in cache]
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        req = urllib.request.Request(
            CONTENT_SERVICE, data=",".join(chunk).encode(), method="POST",
            # the service rejects urllib's default User-Agent with 403
            headers={"Content-Type": "text/plain", "User-Agent": "reactome-graphs"})
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    objs = json.loads(resp.read())
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        for obj in objs:
            cache[obj["stId"]] = obj.get("releaseDate")
        for s in chunk:
            cache.setdefault(s, None)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache))
    return {s: cache.get(s) for s in dict.fromkeys(stable_ids)}


def annotate_release_dates(parser, dates: dict[str, str | None]) -> None:
    """Set ``reaction_meta[r]['release_date']`` and each entity's
    ``first_release`` (earliest date of a reaction it takes part in)."""
    first: dict = {}
    for rid, meta in parser.reaction_meta.items():
        date = dates.get(meta.get("stable_id"))
        meta["release_date"] = date
        if not date or rid not in parser.reactions:
            continue
        left, right, _ = parser.reactions[rid]
        cat = parser.catalysis_dets.get(rid, {}).get("controller")
        for e in (*left, *right, *([cat] if cat else [])):
            if e not in first or date < first[e]:
                first[e] = date
    for store in (parser.proteins, parser.molecules, parser.dna, parser.rna,
                  parser.physical_entity, parser.complexes):
        for eid, rec in store.items():
            rec["first_release"] = first.get(eid)


def reaction_stable_ids(parser) -> list[str]:
    return [m["stable_id"] for m in parser.reaction_meta.values() if m.get("stable_id")]


__all__ = ["fetch_release_dates", "annotate_release_dates", "reaction_stable_ids"]


if __name__ == "__main__":
    # python -m reactome_graphs.release data/biopax3/R-HSA-162582.xml ...  (fills the cache)
    import sys

    from .parser import ReactomeBioPAX

    ids: list = []
    for fn in sys.argv[1:]:
        p = ReactomeBioPAX()
        p.parse_biopax3_file(fn)
        ids += reaction_stable_ids(p)
        print(f"{fn}: {len(p.reaction_meta)} reactions", flush=True)
    dates = fetch_release_dates(ids)
    print(f"{len(dates)} reactions, {sum(v is not None for v in dates.values())} dated -> {DEFAULT_CACHE}")
