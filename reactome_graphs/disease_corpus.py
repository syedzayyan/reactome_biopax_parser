"""
Build ``cascades_disease.pkl``: the cascades with Reactome's Disease pathway
overlaid, which is what carries the ``variant_of`` edges the ``gof`` and
variant scenarios read.

``reactome_graphs.cascades`` deliberately excludes the Disease pathway from the
parse -- its reactions are failures and substitutions, not normal flow -- and
writes only ``cascades.pkl``, ``reaction_graph.pkl`` and ``cascades.csv``. The
disease overlay is a second pass over those cascades, and until now it lived
outside the repository, so a rebuild produced a corpus that the ``gof`` class
could not run against.

    PYTHONPATH=. python -m reactome_graphs.disease_corpus

Needs the Disease BioPAX export (``data/biopax3/R-HSA-1643685.xml``) and the
Content Service reaction-info cache, which says which reactions are
``FailedReaction`` and what each normal counterpart is. Without a cached
``data/reactome_reaction_info.json`` the ids are fetched, so run it where there
is network.

Only cascades that actually gain a disease reaction are kept, which is why the
result is far smaller than the input.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import networkx as nx

from .corpus import CASCADES, DISEASE as DISEASE_PKL
from .parser import ReactomeBioPAX
from .parser.disease_reaction_graph import overlay_disease

DISEASE_ID = "R-HSA-1643685"
DISEASE_XML = f"data/biopax3/{DISEASE_ID}.xml"
REACTION_INFO = "data/reactome_reaction_info.json"


def disease_parser(path: str | Path = DISEASE_XML) -> ReactomeBioPAX:
    """Parse the Disease pathway once, to overlay onto every cascade."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(
            f"{p} not found. It is the Disease pathway export, which the normal\n"
            f"parse excludes. Fetch it with the other sources:\n"
            f"    scripts/download_data.sh biopax3")
    dp = ReactomeBioPAX(uniprot_accession_num=True)
    dp.parse_biopax3_file(str(p))
    return dp


def overlay(
    cascades: list[nx.MultiDiGraph],
    dp: ReactomeBioPAX,
    reaction_info: dict | None = None,
    linked_only: bool = True,
    progress: bool = True,
) -> list[nx.MultiDiGraph]:
    """Each cascade that gains a disease reaction, overlaid, as a new graph.

    The cascades are copied, so the input list is left as it was and the
    healthy corpus stays byte-identical to what ``cascades`` wrote.
    """
    kept = []
    for i, C in enumerate(cascades, 1):
        D = C.copy()
        overlay_disease(D, dp, reaction_info=reaction_info, linked_only=linked_only)
        variants = sum(1 for *_, k, _ in D.edges(keys=True, data=True) if k == "variant_of")
        if variants:
            kept.append(D)
        if progress:
            print(f"  [{i}/{len(cascades)}] {C.graph['name'][:46]:46s} "
                  f"{variants:4d} variant_of", flush=True)
    return kept


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cascades", default=CASCADES)
    ap.add_argument("--disease", default=DISEASE_XML)
    ap.add_argument("--reaction-info", default=REACTION_INFO)
    ap.add_argument("--out", default=DISEASE_PKL)
    ap.add_argument("--limit", type=int, default=None, help="first N cascades (smoke test)")
    ap.add_argument("--all-shared", action="store_true",
                    help="also add disease reactions that merely share an entity state")
    a = ap.parse_args(argv)

    with open(a.cascades, "rb") as fh:
        Cs = pickle.load(fh)
    if a.limit:
        Cs = Cs[: a.limit]

    info_path = Path(a.reaction_info)
    info = json.loads(info_path.read_text()) if info_path.exists() else None
    if info is None:
        print(f"no {info_path} -- reaction info will be fetched (needs network)", flush=True)

    dp = disease_parser(a.disease)
    kept = overlay(Cs, dp, reaction_info=info, linked_only=not a.all_shared)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as fh:
        pickle.dump(kept, fh)
    print(f"\n{len(kept)} of {len(Cs)} cascades carry disease reactions -> {a.out}")
    return 0


__all__ = ["DISEASE_ID", "DISEASE_XML", "disease_parser", "overlay", "main"]


if __name__ == "__main__":
    sys.exit(main())
