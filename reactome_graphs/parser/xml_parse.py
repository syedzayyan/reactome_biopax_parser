import logging
import re
import typing
import xml.etree.ElementTree as ET

import networkx as nx

from .entity_states import assign_state_labels
from .event_types import classify_reactions
from .order_quality import compute_order_quality, order_report

# Conditional tqdm import
try:
    from tqdm import tqdm

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

    # Fallback: tqdm acts as identity function
    def tqdm(iterable, **kwargs):
        return iterable


namespaces = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "xml_schema": "http://www.w3.org/2001/XMLSchema#",
    "biopax": "http://www.biopax.org/release/biopax-level3.owl#",
}

ID_RDF_STRING = "{%s}ID" % namespaces["rdf"]
_PROVENANCE_COMMENT = re.compile(r"^(Authored|Reviewed|Edited|Revised|Reactome DB_ID):")
RESOUCE_RDF_STRING = "{%s}resource" % namespaces["rdf"]


class _ParserBase:
    def __init__(
        self,
        uniprot_accession_num=False,
        logger: typing.Optional[logging.Logger] = None,
    ):
        self.uniprot_accession_num = uniprot_accession_num
        self.logger = logger

    def _log(self, level: str, message: str):
        """Internal logging helper that only logs if logger is available."""
        if self.logger is not None:
            getattr(self.logger, level)(message)

    def parse_biopax3_file(self, filename, cache_dir: str = "data/biopax3"):
        r"""Parse a BioPAX Level 3 document and populate internal data structures.

        Args:
            filename: a path, a Reactome stable ID ("R-HSA-168256", downloaded
                and cached in ``cache_dir`` if needed), a URL, raw XML bytes,
                or a binary file object. See ``reactome_graphs.sources``.
            cache_dir: where stable-ID downloads are cached.
        """
        from ..sources import resolve_source

        self._log("info", f"Starting parse of BioPAX file: {filename if not isinstance(filename, (bytes, bytearray)) else '<bytes>'}")
        self.tree = ET.parse(resolve_source(filename, cache_dir=cache_dir))
        self._log("debug", "XML tree loaded successfully")

        self._log("debug", "Parsing cellular locations...")
        self.__parse_unixrefs()
        self.__parse_cellular_location()

        self._log("debug", "Parsing modification features...")
        self.__parse_modification_features()

        self._log("debug", "Parsing Proteins...")
        self.proteinRefs = self.__parse_entity_refs("ProteinReference")
        self.protein_genes = self._parse_gene_names("ProteinReference")
        self.dnaRefs = self.__parse_entity_refs("DnaReference")
        self.rnaRefs = self.__parse_entity_refs("RnaReference")
        self.small_mol_refs = self.__parse_entity_refs("SmallMoleculeReference")
        self.proteins = self.__parse_physical_entities(
            "Protein", color="red", ref_store=self.proteinRefs, desc="Parsing proteins"
        )
        self.dna = self.__parse_physical_entities(
            "Dna", color="yellow", ref_store=self.dnaRefs, desc="Parsing DNA"
        )
        self.rna = self.__parse_physical_entities(
            "Rna", color="orange", ref_store=self.rnaRefs, desc="Parsing RNA"
        )

        self._log("debug", "Parsing molecules...")
        self.__parse_molecules()

        self._log("debug", "Parsing physical entities...")
        self.__physical_entity()

        self._log("debug", "Parsing catalysis...")
        self.__parse_catalysis()

        self._log("debug", "Parsing regulation (Control)...")
        self.__parse_controls()

        self._log("debug", "Parsing protein complexes...")
        self.__parse_protein_complexes()

        self._log("debug", "Parsing reactions...")
        self.__parse_reactions()
        self.__parse_pathway_memberships()

        self._log("debug", "Parsing reaction order...")
        self.__parse_reaction_order()

        self._log("debug", "Parsing stoichiometry...")
        self.__parse_stoichometry()
        self._resolve_reaction_stoichiometry()

        self._log("debug", "Classifying reaction event types...")
        self.reaction_events = classify_reactions(self)

        self._log("debug", "Scoring step-order confidence...")
        compute_order_quality(self)

        self._log("debug", "Assigning entity states and node labels...")
        n = assign_state_labels(self)
        self._log("debug", f"{n} labels disambiguated by entity state")

        self._log("info", "BioPAX file parsing complete")

    def __parse_pathway_memberships(self):
        """Map each reaction ID to its most-specific (deepest) parent pathway name.

        In Reactome BioPAX files a large pathway like 'Signalling by GPCR'
        contains many sub-pathways ('GPER1 signaling', 'Beta2 adrenergic', …),
        each owning a distinct set of reactions.  A reaction that is a direct
        component of a sub-pathway should carry *that* sub-pathway name on its
        edges, not the root name — otherwise every edge in the whole GPCR
        super-pathway collapses into a single label.

        Strategy
        --------
        1. Collect every pathway's display name and direct component list.
        2. Compute each pathway's depth (distance from a root pathway).
        3. For each reaction, among all pathways that claim it as a direct
           component, pick the one with the greatest depth — i.e. the most
           specific enclosing context.  Ties are broken arbitrarily (both
           pathways are at equal specificity).
        """
        # --- pass 1: collect names, direct component lists, parent sets ---
        pathway_names: dict[str, str] = {}  # pid -> display name
        pathway_stable_ids: dict[str, str | None] = {}  # pid -> R-HSA-...
        id_to_components: dict[str, list] = {}  # pid -> [component ids]
        raw_parents: dict[str, list] = {}  # component_id -> [parent pids]
        id_to_steps: dict[str, int] = {}  # component_id -> [parent pids]

        for pathway in self.tree.findall("biopax:Pathway", namespaces):
            step_ids = [
                s.get(RESOUCE_RDF_STRING, "").strip("#")
                for s in pathway.findall("biopax:pathwayOrder", namespaces)
            ]
            pid = pathway.get(ID_RDF_STRING)

            id_to_steps[pid] = step_ids

            name_el = pathway.find("biopax:displayName", namespaces)
            pathway_names[pid] = name_el.text.strip() if name_el is not None else pid
            pathway_stable_ids[pid] = next(
                (
                    x["DB_ID"]
                    for x in (
                        self.uniXrefs.get(xr.get(RESOUCE_RDF_STRING, "").strip("#"), {})
                        for xr in pathway.findall("biopax:xref", namespaces)
                    )
                    if str(x.get("DB_ID", "")).startswith("R-")
                ),
                None,
            )
            components = []
            for component in pathway.findall("biopax:pathwayComponent", namespaces):
                cid = component.get(RESOUCE_RDF_STRING, "").strip("#")
                components.append(cid)
                raw_parents.setdefault(cid, []).append(pid)
            id_to_components[pid] = components

        all_pathway_ids = set(pathway_names)

        # --- pass 2: compute depth of each pathway (memoised) ---
        depth_memo: dict[str, int] = {}

        def _depth(pid: str) -> int:
            if pid in depth_memo:
                return depth_memo[pid]
            pathway_parents = [
                p for p in raw_parents.get(pid, []) if p in all_pathway_ids
            ]
            d = (
                0
                if not pathway_parents
                else 1 + max(_depth(p) for p in pathway_parents)
            )
            depth_memo[pid] = d
            return d

        for pid in all_pathway_ids:
            _depth(pid)

        # --- pass 3: assign each reaction to its deepest (most specific) parent ---
        self.reaction_to_pathway = {}
        for reaction_id in self.reactions:
            parents = [
                p for p in raw_parents.get(reaction_id, []) if p in all_pathway_ids
            ]
            if not parents:
                continue
            deepest = max(parents, key=_depth)
            self.reaction_to_pathway[reaction_id] = pathway_names[deepest]

        self.pathway_to_steps = id_to_steps  # pid -> [stepID, ...]
        self.step_to_pathway = {
            sid: pid for pid, sids in id_to_steps.items() for sid in sids
        }
        self.pathway_names = pathway_names  # expose for downstream use
        self.pathway_components = id_to_components  # pid -> [component ids]
        self.pathway_stable_ids = pathway_stable_ids

        self._log(
            "debug",
            f"Mapped {len(self.reaction_to_pathway)} reactions to their most-specific pathway",
        )

    def _parse_gene_names(self, biopax_type: str) -> dict:
        """{reference ID: gene symbol}. Reactome reference entities list
        "UniProt:P01133 EGF" and then the bare symbol "EGF" as names."""
        out = {}
        for ref in self.tree.findall(f"biopax:{biopax_type}", namespaces):
            names = [n.text.strip() for n in ref.findall("biopax:name", namespaces) if n.text]
            symbol = next((n for n in names if ":" not in n and " " not in n), None)
            if symbol:
                out[ref.get(ID_RDF_STRING, None)] = symbol
        return out

    def __parse_entity_refs(self, biopax_type: str) -> dict:
        refs = {}
        for ref in self.tree.findall(f"biopax:{biopax_type}", namespaces):
            ref_id = ref.get(ID_RDF_STRING, None)
            name_el = ref.find("biopax:name", namespaces)
            if name_el is None or name_el.text is None:
                refs[ref_id] = None
                continue
            text = name_el.text.strip()

            # Format 1: "name [DB:ID]" e.g. "ATP(4-) [ChEBI:30616]"
            bracket_match = re.search(r"\[([^:]+):(\S+)\]", text)
            if bracket_match:
                refs[ref_id] = f"{bracket_match.group(1)}:{bracket_match.group(2)}"
                continue

            # Format 2: "DB:ID rest" e.g. "UniProt:P12345"
            colon_match = re.search(r"^(.+?):(\S+)", text)
            if colon_match:
                refs[ref_id] = f"{colon_match.group(1)}:{colon_match.group(2)}"
                continue

            refs[ref_id] = text
        return refs

    def __parse_physical_entities(
        self,
        biopax_type: str,
        color: str,
        ref_store: dict | None = None,
        desc: str = "",
    ) -> dict:
        """
        Generic parser for Protein, Dna, Rna physical entities.

        Args:
            biopax_type: BioPAX element tag (e.g. 'Protein', 'Dna', 'Rna')
            color: Node color string
            ref_store: dict mapping refID → identifier (proteinRefs, dnaRefs, etc.)
                    Pass None to skip ref resolution.
            desc: tqdm description label
        """
        entity_list = list(self.tree.findall(f"biopax:{biopax_type}", namespaces))
        self._log("debug", f"Found {len(entity_list)} {biopax_type} entities")

        results = {}
        iterator = (
            tqdm(entity_list, desc=desc, disable=not TQDM_AVAILABLE)
            if TQDM_AVAILABLE
            else entity_list
        )

        for entity in iterator:
            eid = entity.get(ID_RDF_STRING, None)

            dis_name_el = entity.find("biopax:displayName", namespaces)
            dis_name = dis_name_el.text if dis_name_el is not None else None
            if dis_name is None:
                name_el = entity.find("biopax:name", namespaces)
                dis_name = name_el.text if name_el is not None else eid

            aliases = [nm.text for nm in entity.findall("biopax:name", namespaces)]

            reactome_db_id = None
            for c in entity.findall("biopax:comment", namespaces):
                if c.text and c.text.startswith("Reactome DB_ID:"):
                    reactome_db_id = c.text.replace("Reactome DB_ID:", "").strip()
                    break

            loc_el = entity.find("biopax:cellularLocation", namespaces)
            cellular_location = (
                self.cellularLocations.get(loc_el.get(RESOUCE_RDF_STRING).strip("#"))
                if loc_el is not None
                else None
            )

            xref = [
                self.uniXrefs.get(
                    xre.get(RESOUCE_RDF_STRING, None).strip("#"),
                    xre.get(RESOUCE_RDF_STRING, None).strip("#"),
                )
                for xre in entity.findall("biopax:xref", namespaces)
            ]

            ref_id = None
            ref_key = None
            if ref_store is not None:
                entity_ref_el = entity.find("biopax:entityReference", namespaces)
                if entity_ref_el is not None:
                    ref_key = entity_ref_el.get(RESOUCE_RDF_STRING, None).strip("#")
                    ref_id = ref_store.get(ref_key, None)

            modifications = sorted(
                self.modification_features[fid]
                for fid in (
                    f.get(RESOUCE_RDF_STRING, "").strip("#")
                    for f in entity.findall("biopax:feature", namespaces)
                )
                if fid in self.modification_features
            )
            # (term, residue position) per ModificationFeature, positions
            # needed for variants ("L-leucine removal" at 858 = EGFR L858*)
            modification_sites = [
                (self.modification_feature_sites[fid]["term"],
                 self.modification_feature_sites[fid]["position"])
                for fid in (
                    f.get(RESOUCE_RDF_STRING, "").strip("#")
                    for f in entity.findall("biopax:feature", namespaces)
                )
                if fid in self.modification_feature_sites
            ]

            fragments = sorted(
                self.fragment_features[fid]
                for fid in (
                    f.get(RESOUCE_RDF_STRING, "").strip("#")
                    for f in entity.findall("biopax:feature", namespaces)
                )
                if fid in self.fragment_features
            )

            record = {
                "name": dis_name,
                "aliases": aliases,
                "reactome_db_id": reactome_db_id,
                "cellularLocation": cellular_location,
                "ref_id": ref_id,
                "xref": xref,
                "color": color,
                "entity_ref_key": ref_key,
                "modifications": modifications,
                "modification_sites": modification_sites,
                "fragments": fragments,
            }

            members = [
                m.get(RESOUCE_RDF_STRING, None).strip("#")
                for m in entity.findall("biopax:memberPhysicalEntity", namespaces)
            ]
            record["members"] = members
            # Protein-specific extras
            if biopax_type == "Protein":
                record["ref_id"] = None  # proteins use uniprot_id instead
                record["gene"] = self.protein_genes.get(ref_key)
                if self.uniprot_accession_num:
                    record["uniprot_id"] = ref_id

            results[eid] = record

        self._log("info", f"Parsed {len(results)} {biopax_type} entities")
        return results

    def __parse_molecules(self):
        r"""Parse small molecule entities from the BioPAX file.

        Extracts display names, aliases, and comments for each molecule
        and stores them in a dictionary.
        """
        molecules_list = list(self.tree.findall("biopax:SmallMolecule", namespaces))
        self._log("debug", f"Found {len(molecules_list)} small molecules")

        self.molecules = {}
        iterator = (
            tqdm(molecules_list, desc="Parsing molecules", disable=not TQDM_AVAILABLE)
            if TQDM_AVAILABLE
            else molecules_list
        )

        for compounds in iterator:
            moleculesID = compounds.get(ID_RDF_STRING, None)
            disName = compounds.find("biopax:displayName", namespaces).text
            aliases = [nm.text for nm in compounds.findall("biopax:name", namespaces)]
            comment = compounds.find("biopax:comment", namespaces).text
            entityRef = compounds.find("biopax:entityReference", namespaces)

            ref_id = None
            if entityRef is not None:
                ref_key = entityRef.get(RESOUCE_RDF_STRING, None).strip("#")
                ref_id = self.small_mol_refs.get(ref_key, None)

            cellularLocation = (
                compounds.find("biopax:cellularLocation", namespaces)
                .get(RESOUCE_RDF_STRING, None)
                .strip("#")
            )
            memberORs = compounds.findall("biopax:memberPhysicalEntity", namespaces)
            members = []
            if len(memberORs) > 0:
                for member in memberORs:
                    members.append(member.get(RESOUCE_RDF_STRING, None).strip("#"))

            self.molecules[moleculesID] = {
                "name": disName,
                "aliases": aliases,
                "comment": comment,
                "color": "green",
                "cellularLocation": self.cellularLocations.get(cellularLocation),
                "entityRef": ref_id,
                "members": members,
            }

        self._log("info", f"Parsed {len(self.molecules)} small molecules")

    def __parse_cellular_location(self):
        r"""Parse cellular location vocabularies from the BioPAX file.

        Extracts terms and cross-references for cellular locations
        and stores them in a dictionary.
        """
        locations_list = list(
            self.tree.findall("biopax:CellularLocationVocabulary", namespaces)
        )
        self._log("debug", f"Found {len(locations_list)} cellular locations")

        self.cellularLocations = {}
        iterator = (
            tqdm(
                locations_list,
                desc="Parsing cellular locations",
                disable=not TQDM_AVAILABLE,
            )
            if TQDM_AVAILABLE
            else locations_list
        )

        for locations in iterator:
            term = locations.find("biopax:term", namespaces).text
            xref = self.uniXrefs[
                locations.find("biopax:xref", namespaces)
                .get(RESOUCE_RDF_STRING, None)
                .strip("#")
            ]
            self.cellularLocations[locations.get(ID_RDF_STRING, None)] = {
                "common_name": term,
                **xref,
            }

        self._log("info", f"Parsed {len(self.cellularLocations)} cellular locations")

    def __parse_catalysis(self):
        catalysis_list = list(self.tree.findall("biopax:Catalysis", namespaces))
        self._log("debug", f"Found {len(catalysis_list)} catalysis reactions")

        self.catalysis_dets = {}
        iterator = (
            tqdm(catalysis_list, desc="Parsing catalysis", disable=not TQDM_AVAILABLE)
            if TQDM_AVAILABLE
            else catalysis_list
        )

        for catalysis in iterator:
            ct_el = catalysis.find("biopax:controlType", namespaces)
            controlType = ct_el.text.strip("#") if ct_el is not None else "ACTIVATION"

            controller = (
                catalysis.find("biopax:controller", namespaces)
                .get(RESOUCE_RDF_STRING, None)
                .strip("#")
            )
            controlled = (
                catalysis.find("biopax:controlled", namespaces)
                .get(RESOUCE_RDF_STRING, None)
                .strip("#")
            )

            uniXref = [
                xref.get(RESOUCE_RDF_STRING, None)
                for xref in catalysis.findall("biopax:xref", namespaces)
            ]
            self.catalysis_dets[controlled] = {
                "controlType": controlType,
                "controller": controller,
                "uniXref": uniXref,
            }

        self._log("info", f"Parsed {len(self.catalysis_dets)} catalysis reactions")

    def __parse_controls(self):
        """Parse bp:Control (regulation) elements.

        Reactome encodes positive/negative regulation of a reaction as Control
        (distinct from Catalysis). A reaction can have several, so values are
        lists: {controlled_reaction_id: [{controlType, controller, uniXref}]}.
        """
        self.control_dets = {}
        n = 0
        for control in self.tree.findall("biopax:Control", namespaces):
            controller_el = control.find("biopax:controller", namespaces)
            controlled_el = control.find("biopax:controlled", namespaces)
            if controller_el is None or controlled_el is None:
                continue
            ct_el = control.find("biopax:controlType", namespaces)
            self.control_dets.setdefault(
                controlled_el.get(RESOUCE_RDF_STRING, "").strip("#"), []
            ).append(
                {
                    "controlType": ct_el.text.strip("#")
                    if ct_el is not None
                    else "ACTIVATION",
                    "controller": controller_el.get(RESOUCE_RDF_STRING, "").strip("#"),
                    "uniXref": [
                        xref.get(RESOUCE_RDF_STRING, None)
                        for xref in control.findall("biopax:xref", namespaces)
                    ],
                }
            )
            n += 1

        self._log(
            "info",
            f"Parsed {n} regulation controls on {len(self.control_dets)} reactions",
        )

    def __parse_modification_features(self):
        """Map ModificationFeature ID -> PSI-MOD term (e.g. 'O-phospho-L-serine')."""
        vocab = {}
        for v in self.tree.findall("biopax:SequenceModificationVocabulary", namespaces):
            term_el = v.find("biopax:term", namespaces)
            if term_el is not None and term_el.text:
                vocab[v.get(ID_RDF_STRING)] = term_el.text.strip()

        # SequenceSite / SequenceInterval -> residue position(s)
        site_pos = {}
        for site in self.tree.findall("biopax:SequenceSite", namespaces):
            pos_el = site.find("biopax:sequencePosition", namespaces)
            if pos_el is not None and pos_el.text and pos_el.text.strip().lstrip("-").isdigit():
                site_pos[site.get(ID_RDF_STRING)] = int(pos_el.text)
        interval_pos = {}
        for iv in self.tree.findall("biopax:SequenceInterval", namespaces):
            b = iv.find("biopax:sequenceIntervalBegin", namespaces)
            e = iv.find("biopax:sequenceIntervalEnd", namespaces)
            if b is not None and e is not None:
                interval_pos[iv.get(ID_RDF_STRING)] = (
                    site_pos.get(b.get(RESOUCE_RDF_STRING, "").strip("#")),
                    site_pos.get(e.get(RESOUCE_RDF_STRING, "").strip("#")),
                )

        self.modification_features = {}  # mf ID -> PSI-MOD term (typed only)
        # mf ID -> {"term", "position", "interval"}; includes untyped features,
        # which in disease files often mark the replacement side of a variant
        self.modification_feature_sites = {}
        for mf in self.tree.findall("biopax:ModificationFeature", namespaces):
            mf_id = mf.get(ID_RDF_STRING)
            mt = mf.find("biopax:modificationType", namespaces)
            term = vocab.get(mt.get(RESOUCE_RDF_STRING, "").strip("#")) if mt is not None else None
            if term:
                self.modification_features[mf_id] = term
            loc = mf.find("biopax:featureLocation", namespaces)
            loc_id = loc.get(RESOUCE_RDF_STRING, "").strip("#") if loc is not None else None
            self.modification_feature_sites[mf_id] = {
                "term": term,
                "position": site_pos.get(loc_id),
                "interval": interval_pos.get(loc_id),
            }

        # FragmentFeature ID -> (begin, end): cleavage products, e.g. HBEGF(149-208)
        self.fragment_features = {}
        for ff in self.tree.findall("biopax:FragmentFeature", namespaces):
            loc = ff.find("biopax:featureLocation", namespaces)
            loc_id = loc.get(RESOUCE_RDF_STRING, "").strip("#") if loc is not None else None
            if loc_id in interval_pos:
                self.fragment_features[ff.get(ID_RDF_STRING)] = interval_pos[loc_id]

        self._log(
            "info", f"Parsed {len(self.modification_features)} modification features"
        )

    def __parse_protein_complexes(self):
        r"""Parse protein complex entities from the BioPAX file.

        Extracts components, stoichiometries, cellular locations,
        cross-references, and Reactome DB IDs for complexes.

        Returns:
            dict: A dictionary mapping complex IDs to their associated metadata.
        """
        complexes_list = list(self.tree.findall("biopax:Complex", namespaces))
        self._log("debug", f"Found {len(complexes_list)} protein complexes")

        self.complexes = {}
        iterator = (
            tqdm(complexes_list, desc="Parsing complexes", disable=not TQDM_AVAILABLE)
            if TQDM_AVAILABLE
            else complexes_list
        )

        for complex in iterator:
            complexId = complex.get(ID_RDF_STRING, None)
            disName = complex.find("biopax:displayName", namespaces).text
            if disName is None:
                disName = complex.find("biopax:name", namespaces).text

            component = [
                cmop.get(RESOUCE_RDF_STRING, None).strip("#")
                for cmop in complex.findall("biopax:component", namespaces)
            ]
            componentStoichiometry = [
                compStoicho.attrib.get(RESOUCE_RDF_STRING, None).strip("#")
                for compStoicho in complex.findall(
                    "biopax:componentStoichiometry", namespaces
                )
            ]

            cellularLocation = (
                complex.find("biopax:cellularLocation", namespaces)
                .get(RESOUCE_RDF_STRING, None)
                .strip("#")
            )
            xref = [
                self.uniXrefs.get(
                    xre.get(RESOUCE_RDF_STRING, None).strip("#"),
                    xre.get(RESOUCE_RDF_STRING, None).strip("#"),
                )
                for xre in complex.findall("biopax:xref", namespaces)
            ]
            dataSource = complex.find("biopax:dataSource", namespaces).text

            comments = complex.findall("biopax:comment", namespaces)

            reactome_db_id = None

            members = [
                m.get(RESOUCE_RDF_STRING, None).strip("#")
                for m in complex.findall("biopax:memberPhysicalEntity", namespaces)
            ]

            for c in comments:
                if c.text and c.text.startswith("Reactome DB_ID:"):
                    reactome_db_id = c.text.replace("Reactome DB_ID:", "").strip()
                    break

            self.complexes[complexId] = {
                "name": disName,
                "components": component,
                "members": members,
                "reactome_db_id": reactome_db_id,
                "cellularLocation": self.cellularLocations.get(cellularLocation),
                "xref": xref,
                "componentStoichiometry": componentStoichiometry,
                "dataSource": dataSource,
                "complex_node": True,
            }

        self._log("info", f"Parsed {len(self.complexes)} protein complexes")

    def __physical_entity(self):
        """Parse physical entities from the BioPAX file.

        Extracts display names, cellular locations, and cross-references
        for physical entities.
        """
        entities_list = list(self.tree.findall("biopax:PhysicalEntity", namespaces))
        self._log("debug", f"Found {len(entities_list)} physical entities")

        self.physical_entity = {}
        iterator = (
            tqdm(
                entities_list,
                desc="Parsing physical entities",
                disable=not TQDM_AVAILABLE,
            )
            if TQDM_AVAILABLE
            else entities_list
        )

        for physEntity in iterator:
            ID = physEntity.get("{%s}ID" % namespaces["rdf"], None)
            disName = physEntity.find("biopax:displayName", namespaces).text
            # Some generic entities (e.g. in Developmental Biology) have no
            # cellularLocation; treat it as unknown rather than crashing.
            loc_el = physEntity.find("biopax:cellularLocation", namespaces)
            cellularLocation = (
                loc_el.get(RESOUCE_RDF_STRING, "").strip("#") if loc_el is not None else None
            )
            xref = [
                xre.get(RESOUCE_RDF_STRING, None).strip("#")
                for xre in physEntity.findall("biopax:xref", namespaces)
            ]
            members = [
                m.get(RESOUCE_RDF_STRING).strip("#")
                for m in physEntity.findall("biopax:memberPhysicalEntity", namespaces)
            ]
            self.physical_entity[ID] = {
                "name": disName,
                "cellularLocation": self.cellularLocations.get(cellularLocation),
                "xref": xref,
                "members": members,
            }

        self._log("info", f"Parsed {len(self.physical_entity)} physical entities")

    def __parse_stoichometry(self):
        """Parse stoichiometric coefficients for physical entities.

        Extracts coefficients and corresponding entity references from the BioPAX file.
        """
        stoich_list = list(self.tree.findall("biopax:Stoichiometry", namespaces))
        self._log("debug", f"Found {len(stoich_list)} stoichiometry entries")

        self.stoichometry = {}
        iterator = (
            tqdm(stoich_list, desc="Parsing stoichiometry", disable=not TQDM_AVAILABLE)
            if TQDM_AVAILABLE
            else stoich_list
        )

        for stoichometry in iterator:
            ID = stoichometry.get("{%s}ID" % namespaces["rdf"], None)
            stoichiometricCoefficient = stoichometry.find(
                "biopax:stoichiometricCoefficient", namespaces
            ).text
            physicalEntity = stoichometry.find("biopax:physicalEntity", namespaces).get(
                RESOUCE_RDF_STRING
            )
            self.stoichometry[ID] = {
                "stoichiometricCoefficient": stoichiometricCoefficient,
                "physicalEntity": physicalEntity,
            }

        self._log("info", f"Parsed {len(self.stoichometry)} stoichiometry entries")

    def __parse_unixrefs(self):
        """Parse unification cross-references (UniXrefs) from the BioPAX file.

        Extracts database identifiers and names for external references.
        """
        xrefs_list = list(self.tree.findall("biopax:UnificationXref", namespaces))
        self._log("debug", f"Found {len(xrefs_list)} UniXrefs")

        self.uniXrefs = {}
        iterator = (
            tqdm(xrefs_list, desc="Parsing UniXrefs", disable=not TQDM_AVAILABLE)
            if TQDM_AVAILABLE
            else xrefs_list
        )

        for ex_dblink in iterator:
            xrefID = ex_dblink.get(ID_RDF_STRING)
            db_id = ex_dblink.find("biopax:id", namespaces).text
            db_name = ex_dblink.find("biopax:db", namespaces).text
            self.uniXrefs[xrefID] = {"DB_NAME": db_name, "DB_ID": db_id}

        self._log("info", f"Parsed {len(self.uniXrefs)} UniXrefs")

        # RelationshipXrefs (e.g. COSMIC / ClinGen on disease variants) are kept
        # separately so entity "xref" lists keep their existing contents.
        self.relationship_xrefs = {}
        for rx in self.tree.findall("biopax:RelationshipXref", namespaces):
            db_el = rx.find("biopax:db", namespaces)
            id_el = rx.find("biopax:id", namespaces)
            if db_el is not None and id_el is not None:
                self.relationship_xrefs[rx.get(ID_RDF_STRING)] = {
                    "DB_NAME": db_el.text,
                    "DB_ID": id_el.text,
                }

    def __parse_reaction_order(self):
        r"""Parse the order of biochemical pathway steps.
        Extracts relationships between pathway steps, including
        which biochemical reactions occur and which steps follow.
        """
        steps_list = list(self.tree.findall("biopax:PathwayStep", namespaces))
        self._log("debug", f"Found {len(steps_list)} pathway steps")
        reaction_steps = {}
        iterator = (
            tqdm(steps_list, desc="Parsing pathway steps", disable=not TQDM_AVAILABLE)
            if TQDM_AVAILABLE
            else steps_list
        )
        for pathways in iterator:
            stepID = pathways.get("{%s}ID" % namespaces["rdf"])
            stepDetails = [None, []]
            for stepProcess in pathways.findall("biopax:stepProcess", namespaces):
                stepText = stepProcess.get(RESOUCE_RDF_STRING, None).strip("#")
                if "BiochemicalReaction" in stepText:
                    stepDetails[0] = stepText
                else:
                    stepDetails[1].append(stepText)
            nextStep = [
                steps.get(RESOUCE_RDF_STRING, None).strip("#")
                for steps in pathways.findall("biopax:nextStep", namespaces)
            ]
            reaction_steps[stepID] = (stepDetails, nextStep)
        # ← parse loop ends here

        self.reactionOrder = reaction_steps
        self._log("info", f"Parsed {len(self.reactionOrder)} pathway steps")

        # ---- per-pathway traversal: assign (pathway_id, local_order) to each step ----
        # local_order is the topological depth in the nextStep DAG:
        #   - all roots (no incoming nextStep within this pathway) get depth 0
        #   - each successor gets depth = max(predecessor depths) + 1
        # This means genuinely parallel reactions share the same depth and are
        # never falsely ordered relative to each other, unlike BFS queue order
        # which assigned different positions to parallel roots arbitrarily.
        from collections import defaultdict, deque

        self.step_order = {}  # stepID -> (pathway_id, local_index)

        for pid, step_ids in self.pathway_to_steps.items():
            step_set = set(step_ids)
            if not step_set:
                continue

            # Build next-step adjacency and track in-degree within this pathway.
            successors: dict[str, list[str]] = defaultdict(list)
            in_degree: dict[str, int] = defaultdict(int)
            for sid in step_ids:
                if sid not in self.reactionOrder:
                    continue
                _, next_steps = self.reactionOrder[sid]
                for ns in next_steps:
                    if ns in step_set:
                        successors[sid].append(ns)
                        in_degree[ns] += 1

            roots = [s for s in step_ids if in_degree[s] == 0]

            # Topological depth: propagate max(predecessor depth) + 1.
            # All roots start at depth 0. A node is enqueued only once all its
            # predecessors have been assigned a depth (Kahn's algorithm).
            depth: dict[str, int] = {r: 0 for r in roots}
            remaining_in = dict(in_degree)
            queue = deque(roots)
            while queue:
                sid = queue.popleft()
                for ns in successors[sid]:
                    # Update successor depth to max(current, parent+1).
                    depth[ns] = max(depth.get(ns, 0), depth[sid] + 1)
                    remaining_in[ns] -= 1
                    if remaining_in[ns] == 0:
                        queue.append(ns)

            # Assign step_order from depth; steps unreachable from any root
            # (cycle members) fall back to max_depth + 1 so they sort last.
            max_depth = max(depth.values()) if depth else 0
            for sid in step_ids:
                if sid not in depth:
                    depth[sid] = max_depth + 1
                self.step_order[sid] = (pid, depth[sid])

        # ---- global traversal: depth over the whole nextStep DAG ----
        # nextStep links cross sub-pathway boundaries (e.g. Downstream TCR
        # signaling -> CD28 dependent PI3K/Akt signaling), so the file encodes
        # a pathway-wide order. Depth is computed on the condensation so the
        # rare nextStep cycles collapse to a single depth.
        step_dag = nx.DiGraph()
        step_dag.add_nodes_from(self.reactionOrder)
        for sid, (_, next_steps) in self.reactionOrder.items():
            step_dag.add_edges_from(
                (sid, ns) for ns in next_steps if ns in self.reactionOrder
            )
        condensed = nx.condensation(step_dag)
        scc_depth: dict[int, int] = {}
        for c in nx.topological_sort(condensed):
            preds = list(condensed.predecessors(c))
            scc_depth[c] = 1 + max(scc_depth[p] for p in preds) if preds else 0
        mapping = condensed.graph["mapping"]
        self.global_step_depth = {
            sid: scc_depth[mapping[sid]] for sid in self.reactionOrder
        }

    def order_report(self, verbose: bool = True) -> dict:
        """How far this file's step order can be trusted; see order_quality.py."""
        return order_report(self, verbose=verbose)

    def _step_sort_key(self, step_id: str) -> tuple:
        """Sort key giving a linear extension of the global nextStep DAG.

        Global depth first; ties (genuinely parallel steps) are broken by
        (pathway_id, local_order, step_id) for determinism.
        """
        pid, local = self.step_order.get(step_id, ("~", 10**9))
        return (self.global_step_depth.get(step_id, 10**9), pid, local, step_id)

    def __parse_reactions(self):
        reactions_list = list(
            self.tree.findall("biopax:BiochemicalReaction", namespaces)
        )
        self._log("debug", f"Found {len(reactions_list)} biochemical reactions")

        self.reactions = {}
        self.reaction_meta = {}
        skipped = 0

        for biochemreac in reactions_list:
            if (
                biochemreac.find("biopax:conversionDirection", namespaces).text
                != "LEFT-TO-RIGHT"
            ):
                skipped += 1
                continue

            left = biochemreac.findall("biopax:left", namespaces)
            right = biochemreac.findall("biopax:right", namespaces)
            lefties = [e.get(RESOUCE_RDF_STRING, None).strip("#") for e in left]
            righties = [e.get(RESOUCE_RDF_STRING, None).strip("#") for e in right]

            ID = biochemreac.get("{%s}ID" % namespaces["rdf"])

            # Reactome has no reaction-type class; the hints live in the
            # displayName ("X phosphorylates Y") and free-text summation
            # comments. Curator provenance comments are dropped.
            name_el = biochemreac.find("biopax:displayName", namespaces)
            stable_id = next(
                (
                    x["DB_ID"]
                    for x in (
                        self.uniXrefs.get(xr.get(RESOUCE_RDF_STRING, "").strip("#"), {})
                        for xr in biochemreac.findall("biopax:xref", namespaces)
                    )
                    if str(x.get("DB_ID", "")).startswith("R-")
                ),
                None,
            )
            self.reaction_meta[ID] = {
                "name": name_el.text.strip() if name_el is not None and name_el.text else "",
                "stable_id": stable_id,
                "description": " ".join(
                    c.text.strip()
                    for c in biochemreac.findall("biopax:comment", namespaces)
                    if c.text and not _PROVENANCE_COMMENT.match(c.text)
                ),
                "ec_numbers": [
                    e.text.strip()
                    for e in biochemreac.findall("biopax:eCNumber", namespaces)
                    if e.text
                ],
                # resolved to {entity ID: coefficient} once Stoichiometry is parsed
                "stoichiometry_refs": [
                    s.get(RESOUCE_RDF_STRING, "").strip("#")
                    for s in biochemreac.findall("biopax:participantStoichiometry", namespaces)
                ],
            }

            is_translocation = self._is_translocation(lefties, righties)
            is_broadcast = self._is_broadcast_reaction(lefties, righties)

            if is_translocation:
                paired_left, paired_right = self._pair_translocation(lefties, righties)
                self.reactions[ID] = (paired_left, paired_right, "translocation")
            elif is_broadcast:
                self.reactions[ID] = (lefties, righties, "broadcast")
            else:
                self.reactions[ID] = (lefties, righties, "reaction")

        self._log("info", f"Parsed {len(self.reactions)} reactions ({skipped} skipped)")

    def _resolve_reaction_stoichiometry(self) -> None:
        """``reaction_meta[r]["stoichiometry"]`` = {entity ID: coefficient}.
        Reactome lists participantStoichiometry only where it isn't 1, so a
        missing entity means 1."""
        for meta in self.reaction_meta.values():
            out = {}
            for sid in meta.pop("stoichiometry_refs", ()):
                st = self.stoichometry.get(sid)
                if not st:
                    continue
                try:
                    out[st["physicalEntity"].lstrip("#")] = float(st["stoichiometricCoefficient"])
                except (TypeError, ValueError):
                    pass
            meta["stoichiometry"] = out

    def _is_broadcast_reaction(self, lefties: list, righties: list) -> bool:
        """
        A broadcast reaction produces each right-side entity independently
        from the left — not a single combined product.

        True transcription/expression events have:
        - A small left side (1–3 entities) dominated by DNA
        - A large right side (mostly proteins/complexes) that dwarfs the left

        Returns True if this should emit L→each(R) edges rather than
        cartesian(L) × cartesian(R).
        """
        if len(lefties) > 3:
            return False

        def _is_dna_entity(eid: str) -> bool:
            if eid in self.dna:
                return True
            if eid in self.physical_entity:
                members = self.physical_entity[eid].get("members", [])
                return bool(members) and all(mid in self.dna for mid in members)
            return False

        dna_count = sum(1 for eid in lefties if _is_dna_entity(eid))
        if dna_count / max(len(lefties), 1) <= 0.5:
            return False

        right_protein_count = sum(
            1 for eid in righties if eid in self.proteins or eid in self.complexes
        )
        right_mostly_proteins = right_protein_count / max(len(righties), 1) > 0.8

        # Right side must massively outnumber left (gene → many products)
        fan_out = len(righties) >= len(lefties) * 5 and len(righties) > 5

        return right_mostly_proteins and fan_out

    def _pair_translocation(self, lefties: list, righties: list):
        """
        For bulk secretion/exocytosis, pair each left entity with its
        name-matched right entity. PhysicalEntity placeholders (no name match)
        are dropped entirely.
        """

        def name_of(eid):
            for store in (self.proteins, self.molecules, self.dna, self.rna):
                if eid in store:
                    return store[eid]["name"]
            return None  # PhysicalEntity placeholder — no match possible

        right_by_name = {}
        for e in righties:
            n = name_of(e)
            if n:
                right_by_name[n] = e

        paired_left, paired_right = [], []
        for left_entity in lefties:
            name = name_of(left_entity)
            if name and name in right_by_name:
                paired_left.append(left_entity)
                paired_right.append(right_by_name[name])

        return paired_left, paired_right

    def _is_translocation(self, lefties: list, righties: list) -> bool:
        all_stores = (self.proteins, self.molecules, self.dna, self.rna)

        def name_and_loc(eid):
            for store in all_stores:
                if eid in store:
                    return store[eid]["name"], store[eid].get("cellularLocation")
            return None, None

        left_by_name = {}
        for l in lefties:
            name, loc = name_and_loc(l)
            if name:
                left_by_name[name] = loc

        if not left_by_name:
            return False

        translocation_count = 0
        matched_count = 0
        for r in righties:
            name, r_loc = name_and_loc(r)
            if name and name in left_by_name:
                matched_count += 1
                if left_by_name[name] != r_loc:
                    translocation_count += 1

        if matched_count == 0:
            return False

        # Majority of name-matched right entities must come from a different location
        return (translocation_count / matched_count) > 0.5
