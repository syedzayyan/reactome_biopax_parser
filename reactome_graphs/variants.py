"""
Disease variants in Reactome BioPAX, and which normal reactions they hit.

Reactome disease files do name the variant — the BioPAX just doesn't make it
a first-class object:

    * display names carry the protein change ("EGFR L858R",
      "EGFR E746_A750del;T790M"),
    * a ModificationFeature records the removed residue and its position
      ("L-leucine removal" at 858),
    * xrefs point to COSMIC / ClinGen / ClinVar.

What the BioPAX export does NOT carry is the link from a disease reaction to
its normal counterpart, nor whether it is a FailedReaction. Both live in the
Reactome graph database and are fetched (and cached) from the public Content
Service by stable ID (``fetch_reaction_info``).

``residue_usage`` indexes, for a normal pathway, which reactions *create* a
modified residue (a phosphosite appears on the right) or *require* one (a
modified residue on the left or on the catalyst). A variant that removes such
a residue should stop those reactions — a learning-free baseline for
"does the reaction stop or propagate".
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .utils import normalise_uniprot

AMINO_ACIDS = {
    "alanine": "A", "arginine": "R", "asparagine": "N", "aspartic acid": "D",
    "cysteine": "C", "glutamine": "Q", "glutamic acid": "E", "glycine": "G",
    "histidine": "H", "isoleucine": "I", "leucine": "L", "lysine": "K",
    "methionine": "M", "phenylalanine": "F", "proline": "P", "serine": "S",
    "threonine": "T", "tryptophan": "W", "tyrosine": "Y", "valine": "V",
}
_REMOVAL = re.compile(r"^(?:L-)?([a-z ]+?) removal$", re.I)

# Protein-change tokens in display names: L858R, G12D, R175*, E746_A750del,
# L230Afs*188, Q61X, A767_V769dup, E709_T710delinsD. The look-behind rejects
# PTM prefixes such as "p-Y1068-EGFR" and gene symbols such as "PI3K".
_AA = "ACDEFGHIKLMNPQRSTVWY"
_CHANGE = re.compile(
    rf"(?<![\w-])([{_AA}])(\d+)(?:_([{_AA}])(\d+))?"
    rf"(delins[{_AA}*]+|del|ins[{_AA}*]+|dup|[{_AA}]?fs\*?\d*|\*|X|[{_AA}])(?![\w])"
)

COSMIC, CLINGEN, CLINVAR = "COSMIC", "ClinGen", "ClinVar"


@dataclass(frozen=True)
class Variant:
    uniprot: str
    position: int | None
    ref: str | None  # wild-type residue (one-letter)
    alt: str | None  # replacement residue, or None if unknown / not a substitution
    kind: str  # substitution | nonsense | deletion | insertion | delins | duplication | frameshift | residue_removal
    label: str  # e.g. "L858R"; "L858?" when only the removal is recorded
    end: int | None = None  # for ranges (E746_A750del)


@dataclass
class VariantEntity:
    entity_id: str
    name: str
    uniprot: str
    variants: list[Variant]
    cosmic: list[str] = field(default_factory=list)
    clingen: list[str] = field(default_factory=list)
    clinvar: list[str] = field(default_factory=list)


def _kind(change: str) -> tuple[str, str | None]:
    if change in ("*", "X"):
        return "nonsense", "*"
    if change.startswith("delins"):
        return "delins", change[6:]
    if change == "del":
        return "deletion", None
    if change.startswith("ins"):
        return "insertion", change[3:]
    if change == "dup":
        return "duplication", None
    if "fs" in change:
        return "frameshift", None
    return "substitution", change


def parse_change_tokens(uniprot: str, name: str) -> list[Variant]:
    """Protein-change tokens in a display name, e.g. 'EGFR E746_A750del;T790M'."""
    out = []
    for m in _CHANGE.finditer(name or ""):
        ref, pos, ref2, end, change = m.groups()
        kind, alt = _kind(change)
        out.append(
            Variant(
                uniprot=uniprot,
                position=int(pos),
                ref=ref,
                alt=alt,
                kind=kind,
                label=m.group(0),
                end=int(end) if end else None,
            )
        )
    return out


def _removed_residues(record: dict) -> list[tuple[str, int | None]]:
    out = []
    for term, pos in record.get("modification_sites", ()):
        m = _REMOVAL.match(term or "")
        if m and m.group(1).lower() in AMINO_ACIDS:
            out.append((AMINO_ACIDS[m.group(1).lower()], pos))
    return out


def _xref_ids(parser, record: dict, db: str) -> list[str]:
    """IDs from ``db``; unresolved xref IDs are looked up as RelationshipXrefs."""
    rel = getattr(parser, "relationship_xrefs", {})
    ids = []
    for x in record.get("xref", ()):
        if isinstance(x, str):
            x = rel.get(x, {})
        if isinstance(x, dict) and x.get("DB_NAME") == db and x.get("DB_ID"):
            ids.append(x["DB_ID"])
    return sorted(set(ids))


def extract_variant_entities(parser) -> dict[str, VariantEntity]:
    """Protein entities that carry a disease variant, keyed by entity ID.

    A protein qualifies if its name has a protein-change token or it has a
    residue-removal ModificationFeature. Name tokens supply the replacement
    residue; removal features supply / confirm the position.
    """
    found: dict[str, VariantEntity] = {}
    for eid, rec in parser.proteins.items():
        if rec.get("members"):
            continue  # sets are resolved through their members
        uniprot = normalise_uniprot(rec.get("uniprot_id"))
        named = parse_change_tokens(uniprot, rec.get("name", ""))
        removed = _removed_residues(rec)
        if not named and not removed:
            continue
        variants = list(named)
        named_pos = {v.position for v in named}
        for ref, pos in removed:
            if pos not in named_pos:
                variants.append(
                    Variant(uniprot, pos, ref, None, "residue_removal",
                            f"{ref}{pos if pos is not None else ''}?")
                )
        found[eid] = VariantEntity(
            entity_id=eid,
            name=rec.get("name", ""),
            uniprot=uniprot,
            variants=variants,
            cosmic=_xref_ids(parser, rec, COSMIC),
            clingen=_xref_ids(parser, rec, CLINGEN),
            clinvar=_xref_ids(parser, rec, CLINVAR),
        )
    return found


# ─────────────────────────────────────────────────────────────────────────
# Reactome Content Service: FailedReaction status + normalReaction link
# ─────────────────────────────────────────────────────────────────────────

CONTENT_SERVICE = "https://reactome.org/ContentService/data/query/ids"


def _disease_terms(obj: dict) -> list[dict]:
    """Reactome's ``disease`` annotation -> ``[{"db", "id", "name"}, ...]``."""
    terms = []
    for d in obj.get("disease") or []:
        if not isinstance(d, dict):
            continue
        terms.append({"db": d.get("databaseName"), "id": d.get("identifier"),
                      "name": d.get("displayName")})
    return terms


def fetch_reaction_info(
    stable_ids: Iterable[str],
    cache_path: str | Path | None = None,
    batch_size: int = 20,
    timeout: float = 60.0,
) -> dict[str, dict]:
    """{stable_id: {"schema_class", "category", "normal_reaction", "disease"}}.

    ``disease`` is the list of Disease Ontology terms Reactome annotates the
    reaction with, ``[{"db", "id", "name"}, ...]`` -- the BioPAX export drops
    these, so the Content Service is the only route to them. Non-cancer
    reactions get specific terms ("maple syrup urine disease"); cancer ones
    usually collapse to the single term DOID:162.

    Results are cached in ``cache_path`` (JSON) so each ID is fetched once.
    """
    cache: dict[str, dict] = {}
    path = Path(cache_path) if cache_path else None
    if path and path.exists():
        cache = json.loads(path.read_text())
    # Entries cached before ``disease`` was collected lack the key, so they
    # are fetched again rather than silently reported as having no disease.
    todo = [s for s in dict.fromkeys(stable_ids)
            if s and (s not in cache or "disease" not in cache[s])]
    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        req = urllib.request.Request(
            CONTENT_SERVICE,
            data=",".join(chunk).encode(),
            # the service rejects urllib's default User-Agent with 403
            headers={"Content-Type": "text/plain", "User-Agent": "reactome-graphs"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for obj in json.loads(resp.read()):
                normal = obj.get("normalReaction")
                if isinstance(normal, dict):
                    normal = normal.get("stId")
                elif isinstance(normal, list):
                    normal = [n.get("stId") if isinstance(n, dict) else n for n in normal]
                cache[obj["stId"]] = {
                    "schema_class": obj.get("schemaClass"),
                    "category": obj.get("category"),
                    "normal_reaction": normal,
                    "disease": _disease_terms(obj),
                }
        for s in chunk:
            cache.setdefault(s, {"schema_class": None, "category": None,
                                 "normal_reaction": None, "disease": []})
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache, indent=1))
    return {s: cache[s] for s in dict.fromkeys(stable_ids) if s in cache}


# ─────────────────────────────────────────────────────────────────────────
# Leaves, disease-reaction table, residue usage
# ─────────────────────────────────────────────────────────────────────────


def _stores(parser):
    return (parser.proteins, parser.molecules, parser.dna, parser.rna,
            parser.physical_entity, parser.complexes)


def protein_leaves(parser, eid: str, seen: frozenset = frozenset()) -> list[str]:
    """Protein entity IDs inside ``eid`` (through complexes and sets)."""
    if eid in seen:
        return []
    seen = seen | {eid}
    if eid in parser.complexes:
        c = parser.complexes[eid]
        kids = c.get("members") or c.get("components", [])
        return [x for k in kids for x in protein_leaves(parser, k, seen)]
    for store in _stores(parser):
        if eid in store:
            members = store[eid].get("members", [])
            if members:
                return [x for m in members for x in protein_leaves(parser, m, seen)]
            return [eid] if store is parser.proteins else []
    return []


def disease_reaction_table(
    parser, info: dict[str, dict], variants: dict[str, VariantEntity] | None = None
) -> list[dict]:
    """One row per disease-file reaction: failed?, normal counterpart, variants."""
    variants = variants if variants is not None else extract_variant_entities(parser)
    rows = []
    for rid, (left, right, _) in parser.reactions.items():
        meta = parser.reaction_meta.get(rid, {})
        sid = meta.get("stable_id")
        ri = info.get(sid, {})
        involved = list(left)
        cat = parser.catalysis_dets.get(rid)
        if cat:
            involved.append(cat["controller"])
        involved += [c["controller"] for c in parser.control_dets.get(rid, ())]
        ves = {
            leaf: variants[leaf]
            for e in involved
            for leaf in protein_leaves(parser, e)
            if leaf in variants
        }
        normal = ri.get("normal_reaction")
        rows.append(
            {
                "reaction_id": rid,
                "stable_id": sid,
                "name": meta.get("name", ""),
                "failed": ri.get("schema_class") == "FailedReaction",
                "no_outputs": not right,
                "category": ri.get("category"),
                "normal_reaction": normal,
                "variant_entities": sorted(ves),
                "variants": sorted({(v.uniprot, v.position, v.label) for ve in ves.values() for v in ve.variants},
                                   key=lambda t: (t[0], t[1] or 0, t[2])),
            }
        )
    return rows


def residue_usage(parser) -> dict[tuple[str, int], dict[str, set[str]]]:
    """{(uniprot, position): {reaction stable ID: {"creates", "requires"}}}.

    creates   — the modified residue appears on the right but not the left
    requires  — the modified residue is on the left or on the catalyst
    Only typed, non-removal modifications with a position count.
    """
    def mod_sites(entity_ids):
        sites = set()
        for e in entity_ids:
            for leaf in protein_leaves(parser, e):
                rec = parser.proteins[leaf]
                u = normalise_uniprot(rec.get("uniprot_id"))
                for term, pos in rec.get("modification_sites", ()):
                    if u and pos is not None and term and not _REMOVAL.match(term):
                        sites.add((u, pos))
        return sites

    usage: dict = defaultdict(lambda: defaultdict(set))
    for rid, (left, right, _) in parser.reactions.items():
        sid = parser.reaction_meta.get(rid, {}).get("stable_id") or rid
        cat = parser.catalysis_dets.get(rid)
        required = mod_sites(list(left) + ([cat["controller"]] if cat else []))
        created = mod_sites(right) - mod_sites(left)
        for site in required:
            usage[site][sid].add("requires")
        for site in created:
            usage[site][sid].add("creates")
    return {k: dict(v) for k, v in usage.items()}


__all__ = [
    "Variant",
    "VariantEntity",
    "parse_change_tokens",
    "extract_variant_entities",
    "fetch_reaction_info",
    "disease_reaction_table",
    "residue_usage",
    "protein_leaves",
]
