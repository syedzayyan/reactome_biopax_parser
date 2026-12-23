"""
Reaction event-type labelling for Reactome BioPAX.

Reactome exports every event as a plain ``BiochemicalReaction`` — there is no
ComplexAssembly / Transport / Degradation subclass and no "phosphorylation"
flag. The type has to be recovered from two independent sources:

Structure (what actually changes between left and right)
    translocation  same entity, different compartment (parser already flags)
    expression     gene -> products (parser's "broadcast" reactions)
    degradation    inputs with no outputs
    <modification> a PSI-MOD term gained on a protein present on both sides
                   (e.g. O-phospho-L-serine -> phosphorylation); a lost term
                   gives the reverse (dephosphorylation)
    binding        an output entity is built from >= 2 input entities
    dissociation   an input entity is split across >= 2 output entities
    exchange       both of the above (e.g. GDP -> GTP swap on a GTPase)

Text (Reactome curators write "X phosphorylates Y", "A binds B")
    keyword patterns over the reaction displayName, then over the summation
    comment as a last resort.

Precedence for the primary ``event_type``: strong structural evidence
(translocation / expression / degradation / modification) > displayName
keywords > weak structural evidence (binding / dissociation / exchange,
which also fire on cleavage and re-arrangements) > summation-comment
keywords > "transition" (Reactome's own catch-all term).
Every signal that fired is kept in ``event_tags`` so the sources can be
compared.
"""

import re
from collections import Counter

# PSI-MOD term -> modification class. Order matters: lipid/glycan terms can
# contain "methyl"/"acetyl" substrings (e.g. N-acetylglucosamine).
_MOD_CLASSES = [
    ("lipidation", r"palmitoyl|myristoyl|farnesyl|geranylgeranyl|prenyl"),
    ("glycosylation", r"glyco|glucosyl|galactosyl|mannosyl|fucosyl|glucosamin|sialyl"),
    ("ADP-ribosylation", r"adp-ribosyl"),
    ("phosphorylation", r"phospho"),
    ("ubiquitination", r"ubiquitin"),
    ("sumoylation", r"sumoyl"),
    ("acetylation", r"acetyl"),
    ("methylation", r"methyl"),
    ("hydroxylation", r"hydroxy"),
]
_MOD_CLASSES = [(label, re.compile(p, re.I)) for label, p in _MOD_CLASSES]

# Keyword patterns over lower-cased reaction text. Order sets the primary
# label when several match (specific chemistry before generic binding).
_TEXT_PATTERNS = [
    ("dephosphorylation", r"dephosphorylat"),
    ("phosphorylation", r"(?<!de)phosphorylat"),
    ("deubiquitination", r"deubiquitin"),
    ("ubiquitination", r"(?<!de)ubiquitin(?:at|yl)"),
    ("sumoylation", r"sumoylat"),
    ("deacetylation", r"deacetylat"),
    ("acetylation", r"(?<!de)acetylat"),
    ("demethylation", r"demethylat"),
    ("methylation", r"(?<!de)methylat"),
    ("glycosylation", r"glycosylat|glcnac|fucosylat|mannosylat|sialylat"),
    ("lipidation", r"palmitoylat|myristoylat|prenylat|farnesylat|geranylgeranylat"),
    ("cleavage", r"cleav|proteoly"),
    ("hydrolysis", r"hydroly"),
    ("degradation", r"degrad"),
    ("expression", r"transcri|express|translat(?!ocat)"),
    (
        "translocation",
        r"transloc|transport|\bimport|\bexport|\benters?\b|secret|endocyt|internali",
    ),
    ("exchange", r"exchange"),
    ("dissociation", r"dissociat|releas|displac"),
    (
        "binding",
        r"\bbind|\bbound|(?<!dis)associat|assembl|recruit|dimeri[sz]|oligomeri[sz]"
        r"|interact|forms? (?:a )?complex",
    ),
    ("conformational_change", r"isomeri[sz]|conformation"),
]
_TEXT_PATTERNS = [(label, re.compile(p)) for label, p in _TEXT_PATTERNS]

_STRONG = ("translocation", "expression", "degradation")
_WEAK = ("exchange", "binding", "dissociation")


def modification_class(term: str) -> str:
    for label, pat in _MOD_CLASSES:
        if pat.search(term):
            return label
    return "modification"


def _removal(mod_class: str) -> str:
    return "modification_removal" if mod_class == "modification" else f"de{mod_class}"


def text_event_types(text: str) -> list[str]:
    """All keyword labels matching ``text``, in precedence order."""
    text = text.lower()
    return [label for label, pat in _TEXT_PATTERNS if pat.search(text)]


# ─────────────────────────────────────────────────────────────────────────
# Structural helpers
# ─────────────────────────────────────────────────────────────────────────


def _leaf_records(parser, eid: str, visiting: frozenset = frozenset()) -> list:
    """Flatten complexes (components) and sets (members) to leaf records."""
    if eid in visiting:
        return []
    visiting = visiting | {eid}
    if eid in parser.complexes:
        cdata = parser.complexes[eid]
        children = cdata.get("members") or cdata.get("components", [])
        return [r for c in children for r in _leaf_records(parser, c, visiting)]
    for store in (parser.proteins, parser.dna, parser.rna, parser.molecules):
        if eid in store:
            rec = store[eid]
            if rec.get("members"):
                return [
                    r for m in rec["members"] for r in _leaf_records(parser, m, visiting)
                ]
            return [rec]
    if eid in parser.physical_entity:
        rec = parser.physical_entity[eid]
        if rec.get("members"):
            return [
                r for m in rec["members"] for r in _leaf_records(parser, m, visiting)
            ]
        return [rec]
    return []


def _leaf_key(rec: dict) -> str:
    """Identity of a molecule independent of state/compartment."""
    return rec.get("entity_ref_key") or rec.get("entityRef") or rec.get("name") or ""


def _side(parser, entities: list):
    """Per top-level entity leaf-key sets, plus (key, mod-term) counts."""
    key_sets, mods = [], Counter()
    for eid in entities:
        leaves = _leaf_records(parser, eid)
        key_sets.append({_leaf_key(r) for r in leaves})
        for r in leaves:
            for term in r.get("modifications", ()):
                mods[(_leaf_key(r), term)] += 1
    return key_sets, mods


def _builds_from_many(outputs: list[set], inputs: list[set]) -> bool:
    """True if some output entity contains keys from >= 2 distinct inputs."""
    return any(
        sum(1 for inp in inputs if out & inp) >= 2 for out in outputs if out
    )


def structural_event_types(parser, left: list, right: list, reaction_type: str):
    """Return (labels, gained_terms, lost_terms) from left/right structure."""
    labels: list[str] = []
    if reaction_type == "translocation":
        labels.append("translocation")
    elif reaction_type == "broadcast":
        labels.append("expression")
    if left and not right:
        labels.append("degradation")

    left_sets, left_mods = _side(parser, left)
    right_sets, right_mods = _side(parser, right)

    shared = set().union(*left_sets) & set().union(*right_sets) if left_sets and right_sets else set()
    gained = sorted(
        term for (key, term) in (right_mods - left_mods) if key in shared
    )
    lost = sorted(term for (key, term) in (left_mods - right_mods) if key in shared)
    # Most frequent class first so the primary label is the dominant change
    for cls, _ in Counter(modification_class(t) for t in gained).most_common():
        labels.append(cls)
    for cls, _ in Counter(modification_class(t) for t in lost).most_common():
        labels.append(_removal(cls))

    binds = _builds_from_many(right_sets, left_sets)
    splits = _builds_from_many(left_sets, right_sets)
    if binds and splits:
        labels.append("exchange")
    elif binds:
        labels.append("binding")
    elif splits:
        labels.append("dissociation")

    return labels, gained, lost


def classify_reaction(parser, reaction_id: str) -> dict:
    left, right, reaction_type = parser.reactions[reaction_id]
    meta = parser.reaction_meta.get(reaction_id, {})

    struct, gained, lost = structural_event_types(parser, left, right, reaction_type)
    name_hits = text_event_types(meta.get("name", ""))
    desc_hits = text_event_types(meta.get("description", ""))

    strong = [lbl for lbl in struct if lbl not in _WEAK]
    weak = [lbl for lbl in struct if lbl in _WEAK]

    if strong:
        # translocation/expression/degradation outrank a modification that
        # happens to ride along; otherwise the dominant modification wins.
        primary = next((lbl for lbl in strong if lbl in _STRONG), strong[0])
        source = "structure"
    elif name_hits:
        primary, source = name_hits[0], "name"
    elif weak:
        primary, source = weak[0], "structure"
    elif desc_hits:
        primary, source = desc_hits[0], "description"
    else:
        primary, source = "transition", "default"

    return {
        "event_type": primary,
        "event_source": source,
        "event_tags": sorted(set(struct) | set(name_hits)),
        "structural_types": struct,
        "name_types": name_hits,
        "modifications_gained": gained,
        "modifications_lost": lost,
        "ec_numbers": meta.get("ec_numbers", []),
    }


def classify_reactions(parser) -> dict:
    """{reaction_id: classification dict} for every parsed reaction."""
    return {rid: classify_reaction(parser, rid) for rid in parser.reactions}
