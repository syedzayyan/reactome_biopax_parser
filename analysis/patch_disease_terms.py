"""Attach Disease Ontology terms to the disease cascades already on disk.

`disease_reaction_graph.overlay_disease` now writes a ``diseases`` attribute
(the Content Service's DOID terms) on every disease reaction it adds, but
`data/cascades/cascades_disease.pkl` was built before that existed and holds
only ``disease=True``. The attribute is a pure function of the reaction's
stable ID, so it can be filled in from the cached Content Service responses
instead of re-parsing the 70 MB disease BioPAX file -- the result is
identical to a rebuild, for this attribute.

Run after `reactome_graphs.variants.fetch_reaction_info` has been re-run to
populate the ``disease`` key in the cache.

    PYTHONPATH=. uv run --no-sync python -m analysis.patch_disease_terms
"""

from __future__ import annotations

import collections
import json
import pickle
from pathlib import Path

CASCADES = "data/cascades/cascades_disease.pkl"
INFO = "data/reactome_reaction_info.json"


def patch(cascades_path: str = CASCADES, info_path: str = INFO,
          write: bool = True) -> dict:
    info = json.loads(Path(info_path).read_text())
    cascades = pickle.load(open(cascades_path, "rb"))

    stats = collections.Counter()
    terms = collections.Counter()
    for C in cascades:
        for _, d in C.nodes(data=True):
            if d.get("kind") != "reaction" or not d.get("disease"):
                continue
            stats["disease_reactions"] += 1
            sid = d.get("stable_id")
            entry = info.get(sid) if sid else None
            if entry is None:
                stats["not_in_cache"] += 1
                d.setdefault("diseases", [])
                continue
            d["diseases"] = entry.get("disease") or []
            if d["diseases"]:
                stats["labelled"] += 1
                terms.update((t["id"], t["name"]) for t in d["diseases"])
            else:
                stats["no_term"] += 1

    if write:
        with open(cascades_path, "wb") as fh:
            pickle.dump(cascades, fh)

    print(f"disease reactions {stats['disease_reactions']}   "
          f"labelled {stats['labelled']}   no term {stats['no_term']}   "
          f"not cached {stats['not_in_cache']}")
    print(f"distinct DOID terms {len(terms)}")
    for (ident, name), n in terms.most_common(15):
        print(f"  {n:4d}  DOID:{ident:11s} {name}")

    # A disease node is only worth adding if it joins several reactions, so
    # report how the terms spread over cascades, not just reactions.
    per_cascade = collections.Counter()
    for C in cascades:
        seen = {(t["id"], t["name"]) for _, d in C.nodes(data=True)
                for t in (d.get("diseases") or [])}
        per_cascade[len(seen)] += 1
    print(f"\nterms per cascade: {dict(sorted(per_cascade.items()))}")
    return {"stats": dict(stats), "terms": terms}


if __name__ == "__main__":
    patch()
