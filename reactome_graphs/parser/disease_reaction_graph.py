"""
Disease reactions on the reaction graph.

Reactome curates disease as separate reactions in the Disease top-level
pathway, each (usually) linked to the normal reaction it corrupts. On the
reaction graph a disease reaction is just another reaction node, wired to
the same kind of entity nodes:

    reaction node       disease=True, failed (Reactome FailedReaction: the
                        variant stops the normal reaction), effect
                        loss_of_function / gain_of_function, ``diseases``
                        (the Disease Ontology terms Reactome annotates it
                        with), the normal reactions it corrupts, time = its
                        normal reaction's
    variant_of edge     disease reaction -> each normal reaction in the graph
    entity nodes        reused when the healthy graph has the same entity
                        state (``state_key``: same protein, residues,
                        compartment, composition); otherwise added with
                        disease=True. Mutant proteins carry ``variants``
                        (protein changes), ``cosmic``, ``clinvar``,
                        ``clingen``; complexes and sets containing one get
                        ``contains_variant``.

The healthy reactions are untouched, so the graph holds the normal and the
disease version side by side; a FailedReaction has no outputs.

FailedReaction status, the normal-reaction link and the disease terms are
not in BioPAX; they come from the Reactome Content Service (``variants.fetch_reaction_info``,
cached as JSON).

    R = ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_reaction_graph("R-HSA-168898.xml")
    summary = overlay_disease(R, "R-HSA-5260271.xml",
                              reaction_info_cache="data/reactome_reaction_info.json")
"""

from __future__ import annotations

import collections
import typing
from dataclasses import asdict
from pathlib import Path

import networkx as nx

from ..variants import extract_variant_entities, fetch_reaction_info, protein_leaves
from .entity_states import _stable_id
from .reaction_graph import EntityAdder, add_reaction_edges

LOF, GOF = "loss_of_function", "gain_of_function"


def overlay_disease(
    G: nx.MultiDiGraph,
    disease,
    reaction_info: typing.Optional[dict] = None,
    reaction_info_cache: typing.Optional[str | Path] = "data/reactome_reaction_info.json",
    linked_only: bool = False,
    include_regulation: bool = True,
) -> dict:
    """Add the disease reactions of ``disease`` (a BioPAX file, or a parser
    that already parsed one) to reaction graph ``G`` in place.

    A disease reaction is added when it is linked to a normal reaction in
    ``G`` or shares an entity state with ``G`` (``linked_only=True`` keeps
    only the linked ones). Reactions already in ``G`` (same stable ID) are
    skipped. ``reaction_info`` is {stable ID: {"schema_class",
    "normal_reaction"}}; if None it is fetched (and cached in
    ``reaction_info_cache``).

    Returns counts: reactions added / linked / failed, entities reused /
    added, variant entities.
    """
    if isinstance(disease, (str, Path)):
        from . import ReactomeBioPAX

        dp = ReactomeBioPAX(uniprot_accession_num=True)
        dp.parse_biopax3_file(str(disease))
    else:
        dp = disease
    sids = {rid: dp.reaction_meta.get(rid, {}).get("stable_id") for rid in dp.reactions}
    if reaction_info is None:
        reaction_info = fetch_reaction_info([s for s in sids.values() if s], cache_path=reaction_info_cache)

    variants = extract_variant_entities(dp)
    has_variant: dict[str, bool] = {}

    def carries_variant(eid: str) -> bool:
        if eid not in has_variant:
            has_variant[eid] = eid in variants or any(leaf in variants for leaf in protein_leaves(dp, eid))
        return has_variant[eid]

    healthy: dict[str, str] = {}
    for n, d in G.nodes(data=True):
        if d["kind"] == "entity" and d.get("state_key") and not d.get("disease"):
            healthy.setdefault(d["state_key"], n)
    reused, added = set(), set()

    def anchor(eid, rec):
        if carries_variant(eid):          # never merge a mutant into the wild type
            return None
        hit = healthy.get(rec.get("state_key"))
        if hit is not None:
            reused.add(hit)
        return hit

    def rename(eid, rec, label):
        return f"{label} #{_stable_id(rec, eid)}"

    def extra(eid, rec):
        out: dict = {"disease": True}
        if eid in variants:
            v = variants[eid]
            out |= {"variants": [asdict(x) for x in v.variants], "cosmic": v.cosmic,
                    "clinvar": v.clinvar, "clingen": v.clingen}
        elif carries_variant(eid):
            out["contains_variant"] = True
        return out

    entity = EntityAdder(G, dp, anchor=anchor, rename=rename, extra=extra)
    healthy_keys = set(healthy)

    def touches_graph(rid) -> bool:
        left, right, _ = dp.reactions[rid]
        cat = dp.catalysis_dets.get(rid, {}).get("controller")
        ents = [*left, *right, *([cat] if cat else [])]
        return any(_record(dp, e).get("state_key") in healthy_keys for e in ents)

    counts = collections.Counter()
    for rid, (left, right, reaction_type) in dp.reactions.items():
        sid = sids[rid]
        node = sid or f"disease:{rid}"
        if node in G:
            counts["already_in_graph"] += 1
            continue
        info = reaction_info.get(sid, {}) if sid else {}
        normal = info.get("normal_reaction")
        normal = [normal] if isinstance(normal, str) else list(normal or [])
        linked = [n for n in normal if n in G and G.nodes[n]["kind"] == "reaction"]
        if not linked and (linked_only or not touches_graph(rid)):
            continue
        meta = dp.reaction_meta.get(rid, {})
        failed = info.get("schema_class") == "FailedReaction"
        involves_variant = any(carries_variant(e) for e in _participants(dp, rid))
        effect = LOF if failed else GOF if involves_variant else None
        # its normal reaction's position: time (file graphs) or step (cascades)
        when = {a: min((G.nodes[n][a] for n in linked if G.nodes[n].get(a) is not None), default=None)
                for a in ("time", "step")}
        G.add_node(
            node, kind="reaction", logic="AND", reaction_id=rid, stable_id=sid, name=meta.get("name", ""),
            reaction_type=reaction_type, event_type=dp.reaction_events.get(rid, {}).get("event_type"),
            pathway=dp.reaction_to_pathway.get(rid), disease=True, failed=failed, effect=effect,
            # Which disease, not just that there is one: Disease Ontology
            # terms from the Content Service (the BioPAX export omits them).
            diseases=info.get("disease") or [],
            normal_reactions=normal, release_date=meta.get("release_date"),
            **{a: v for a, v in when.items() if v is not None or a == "time"},
        )
        add_reaction_edges(G, dp, rid, node, entity, include_regulation)
        for n in linked:
            G.add_edge(node, n, key="variant_of", type="variant_of", effect=effect, failed=failed)
            G.nodes[n].setdefault("disease_reactions", []).append(node)
        counts["reactions_added"] += 1
        counts["linked"] += bool(linked)
        counts["failed"] += failed
        counts["with_variant"] += involves_variant
    added = {n for n, d in G.nodes(data=True) if d.get("disease") and d["kind"] == "entity"}
    counts["entities_reused"] = len(reused)
    counts["entities_added"] = len(added)
    counts["variant_entities"] = sum(1 for n in added if G.nodes[n].get("variants"))
    return dict(counts)


def _record(p, eid) -> dict:
    for store in (p.proteins, p.molecules, p.dna, p.rna, p.physical_entity, p.complexes):
        if eid in store:
            return store[eid]
    return {}


def _participants(p, rid) -> list:
    left, _, _ = p.reactions[rid]
    out = list(left)
    cat = p.catalysis_dets.get(rid)
    if cat:
        out.append(cat["controller"])
    out += [c["controller"] for c in p.control_dets.get(rid, ())]
    return out


__all__ = ["overlay_disease", "LOF", "GOF"]
