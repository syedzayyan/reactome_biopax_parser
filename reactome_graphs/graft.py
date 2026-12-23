"""
Grafts: entities and reactions that Reactome lacks, added to a parsed file.

Some biology the user needs is not in Reactome: oncogenic fusions such as
BCR-ABL1 (only BCR-FGFR1 is curated), drugs acting on their targets,
engineered constructs. A ``Graft`` describes the missing pieces and wires
them to existing Reactome entities, so its products feed the normal network
in the graph builders like any curated reaction.

    from reactome_graphs import ReactomeBioPAX
    from reactome_graphs.graft import Graft, GraftEntity, GraftReaction

    fusion = Graft(
        name="BCR-ABL1",
        refs={"SHC1": "R-HSA-74680", "p-SHC1": "R-HSA-912321",
              "ATP": ("ATP", "cytosol"), "ADP": ("ADP", "cytosol")},
        entities=[GraftEntity("BCR-ABL1", "BCR-ABL1 (p210)", uniprot="BCRABL1")],
        reactions=[GraftReaction("BCR-ABL1 phosphorylates SHC1",
                                 left=["SHC1", "ATP"], right=["p-SHC1", "ADP"],
                                 catalyst="BCR-ABL1", event_type="phosphorylation")],
    )
    G = ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_networkx(
        "R-HSA-162582.xml", grafts=[fusion])

``refs`` maps the names used in the graft to existing entities: a Reactome
stable ID, or ``(name, compartment)`` for small molecules (which carry no
stable ID in BioPAX). Grafted entities get IDs ``graft:<id>``, reactions
``graft:<graft name>:<i>``; every grafted record has ``graft=<graft name>``,
and grafted reactions belong to the pseudo-pathway ``[graft] <name>``.

A grafted protein's ``uniprot`` may be a pseudo-accession (no hyphen, so
isoform-stripping leaves it intact), e.g. for a fusion absent from every
cell line but one.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class GraftEntity:
    id: str
    name: str
    uniprot: str | None = None            # proteins
    components: tuple[str, ...] = ()      # complexes: graft or ref names
    location: str = "cytosol"
    modification_sites: tuple = ()        # ((term, position), ...)


@dataclass(frozen=True)
class GraftReaction:
    name: str
    left: list
    right: list
    catalyst: str | None = None
    event_type: str | None = None         # None: classify like any parsed reaction


@dataclass
class Graft:
    name: str
    entities: list[GraftEntity] = field(default_factory=list)
    reactions: list[GraftReaction] = field(default_factory=list)
    refs: dict = field(default_factory=dict)

    def resolve(self, parser) -> dict[str, str]:
        """Names used in the graft -> parser entity IDs."""
        stores = (parser.proteins, parser.molecules, parser.dna, parser.rna,
                  parser.physical_entity, parser.complexes)
        by_stid = {}
        for d in stores:
            for e, rec in d.items():
                for x in rec.get("xref") or ():
                    if isinstance(x, dict) and x.get("DB_NAME") == "Reactome":
                        by_stid[x["DB_ID"]] = e
        used = {e for l, r, _ in parser.reactions.values() for e in (*l, *r)}
        out = {}
        for key, ref in self.refs.items():
            if isinstance(ref, str):
                if ref not in by_stid:
                    raise LookupError(f"graft {self.name}: {key} = {ref} not in this file")
                out[key] = by_stid[ref]
            else:
                name, loc = ref
                hits = [e for e, rec in parser.molecules.items() if e in used and rec.get("name") == name
                        and (rec.get("cellularLocation") or {}).get("common_name") == loc]
                if len(hits) != 1:
                    raise LookupError(f"graft {self.name}: {name} in {loc} matches {hits}")
                out[key] = hits[0]
        for ent in self.entities:
            out[ent.id] = f"graft:{ent.id}"
        return out

    def apply(self, parser) -> set[str]:
        """Add the graft to ``parser`` in place; returns the new reaction IDs."""
        from .parser.entity_states import assign_state_labels
        from .parser.event_types import classify_reaction

        ids = self.resolve(parser)
        for ent in self.entities:
            rec = {"name": ent.name, "aliases": [ent.name], "cellularLocation": {"common_name": ent.location},
                   "xref": [], "members": [], "modifications": sorted(t for t, _ in ent.modification_sites),
                   "modification_sites": list(ent.modification_sites), "fragments": [], "graft": self.name}
            if ent.components:
                parser.complexes[ids[ent.id]] = rec | {"components": [ids[c] for c in ent.components]}
            else:
                parser.proteins[ids[ent.id]] = rec | {"uniprot_id": f"UniProt:{ent.uniprot}" if ent.uniprot else None}
        pathway = f"[graft] {self.name}"
        new = set()
        for i, rx in enumerate(self.reactions):
            rid = f"graft:{self.name}:{i}"
            parser.reactions[rid] = ([ids[e] for e in rx.left], [ids[e] for e in rx.right], "reaction")
            parser.reaction_meta[rid] = {"name": rx.name, "stable_id": rid, "graft": self.name}
            if rx.catalyst:
                parser.catalysis_dets[rid] = {"controlType": "ACTIVATION", "controller": ids[rx.catalyst]}
            parser.reaction_events[rid] = classify_reaction(parser, rid)
            if rx.event_type:
                parser.reaction_events[rid] |= {"event_type": rx.event_type, "event_source": "graft"}
            parser.reaction_to_pathway[rid] = pathway
            new.add(rid)
        parser.pathway_names[pathway] = pathway
        parser.pathway_components[pathway] = sorted(new)
        assign_state_labels(parser)
        return new


__all__ = ["Graft", "GraftEntity", "GraftReaction"]
