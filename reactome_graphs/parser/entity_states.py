"""
Entity states and node labels.

Graph nodes are keyed by label, and a label used to be just
``name [location]``. Reactome often gives different states of one protein the
same display name: BRAF and p-S446,S729-BRAF are both "BRAF [cytosol]", and
SHC1 and p-Y349,Y350,Y427-SHC1 are both "SHC [cytosol]". Those states then
collapsed into one node, and the reaction that converts one into the other
became a self-loop that was dropped. In Signal Transduction (R-HSA-162582)
148 labels merged distinct entities, 111 of them protein states.

Two record fields are added after parsing:

    state_key   canonical, file-independent identity of what the entity is:
                protein = UniProt (with isoform) + fragment + modified residues +
                compartment; complex =
                sorted component states; set = sorted member states.
                Different entities with the same state_key are the same thing
                under different names (e.g. p-MEK1 made by RAF vs released
                from the MEK1:ERK1 loop).
    label       the node label. Unchanged (``name [location]``) unless that
                label is shared by entities in different states; then each
                modified protein gets its residues, ``BRAF (pS446,pS729)
                [cytosol]``, and anything still colliding gets its Reactome
                stable ID, ``... #R-HSA-123``.
"""

from __future__ import annotations

import re
from collections import defaultdict

_RESIDUE = {"serine": "S", "threonine": "T", "tyrosine": "Y", "lysine": "K", "cysteine": "C",
            "arginine": "R", "histidine": "H", "aspartic acid": "D", "aspartate": "D",
            "glutamic acid": "E", "glutamate": "E", "glycine": "G", "proline": "P",
            "asparagine": "N", "glutamine": "Q", "methionine": "M", "tryptophan": "W",
            "alanine": "A", "leucine": "L", "isoleucine": "I", "valine": "V", "phenylalanine": "F"}
_MOD_WORD = re.compile(r"(phospho|[a-z]+yl)", re.I)


def _stores(p):
    return (p.proteins, p.molecules, p.dna, p.rna, p.physical_entity, p.complexes)


def _record(p, eid):
    for store in _stores(p):
        if eid in store:
            return store[eid]
    return None


def _uniprot(rec) -> str:
    # keep the isoform: P29353-1 and P29353-2 are different products
    return (rec.get("uniprot_id") or "").removeprefix("UniProt:")


def _sites(rec) -> tuple:
    return tuple(sorted((str(t), -1 if pos is None else pos) for t, pos in rec.get("modification_sites") or ()))


def short_site(term: str, pos) -> str:
    """'O4'-phospho-L-tyrosine', 349 -> 'pY349'; 'S-palmitoyl-L-cysteine', 180 -> 'palmitoylC180'."""
    t = term.lower()
    res = next((v for k, v in _RESIDUE.items() if k in t), "")
    m = _MOD_WORD.search(t.split("-l-")[0] if "-l-" in t else t)
    word = "p" if m and m.group(1).lower() == "phospho" else (m.group(1).lower() if m else t[:8])
    return f"{word}{res}{'' if pos in (None, -1) else pos}"


def state_key(p, eid: str, _seen: frozenset = frozenset()) -> str:
    cache = p.__dict__.setdefault("_state_cache", {})
    if eid in cache:
        return cache[eid]
    rec = _record(p, eid)
    if rec is None or eid in _seen:
        return eid
    seen = _seen | {eid}
    loc = (rec.get("cellularLocation") or {}).get("common_name", "")
    if rec.get("members"):
        key = "set{" + "|".join(sorted(state_key(p, m, seen) for m in rec["members"])) + "}"
    elif eid in p.complexes:
        key = "cx{" + "|".join(sorted(state_key(p, c, seen) for c in rec.get("components", []))) + "}@" + loc
    else:
        ident = _uniprot(rec) or rec.get("entityRef") or rec.get("name", eid)
        for begin, end in rec.get("fragments") or ():
            ident += f"[{begin}-{end}]"
        sites = ",".join(f"{t}@{pos}" for t, pos in _sites(rec))  # full terms: exact
        key = f"{ident}({sites})@{loc}" if sites else f"{ident}@{loc}"
    cache[eid] = key
    return key


def _stable_id(rec, eid) -> str:
    return next((x["DB_ID"] for x in rec.get("xref") or ()
                 if isinstance(x, dict) and x.get("DB_NAME") == "Reactome"), eid)


def base_label(rec) -> str:
    loc = (rec.get("cellularLocation") or {}).get("common_name") if isinstance(rec.get("cellularLocation"), dict) else None
    prefix = "[OR] " if rec.get("members") else ""
    return f"{prefix}{rec['name']} [{loc}]" if loc else f"{prefix}{rec['name']}"


def assign_state_labels(p) -> int:
    """Set ``state_key`` and ``label`` on every entity record; returns how many labels changed."""
    p.__dict__["_state_cache"] = {}
    groups: dict = defaultdict(list)
    for store in _stores(p):
        for eid, rec in store.items():
            rec["state_key"] = state_key(p, eid)
            rec.pop("label", None)
            groups[base_label(rec)].append((eid, rec))
    changed = 0
    for label, items in groups.items():
        if len({rec["state_key"] for _, rec in items}) == 1:
            for _, rec in items:
                rec["label"] = label
            continue
        # distinct states share a label: name modified proteins by their residues
        named = {}
        for eid, rec in items:
            sites = _sites(rec) if eid in p.proteins else ()
            if sites:
                mods = ",".join(short_site(t, pos) for t, pos in sites)
                stem, _, loc = label.rpartition(" [") if label.endswith("]") else (label, "", "")
                named[eid] = f"{stem} ({mods}) [{loc}" if loc else f"{label} ({mods})"
            else:
                named[eid] = label
        # anything still shared by distinct states gets its stable ID
        by_new: dict = defaultdict(set)
        for eid, rec in items:
            by_new[named[eid]].add(rec["state_key"])
        for eid, rec in items:
            new = named[eid]
            if len(by_new[new]) > 1:
                new = f"{new} #{_stable_id(rec, eid)}"
            rec["label"] = new
            changed += new != label
    return changed
