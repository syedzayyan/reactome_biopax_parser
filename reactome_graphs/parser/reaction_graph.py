"""
Unflattened graph: reactions and entity sets are nodes, AND / OR explicit.

The flat graph (``parse_biopax_into_networkx``) turns every reaction into
left x right entity edges and dissolves entity sets by copying their edges
onto each member. That suits a GNN, but the logic is gone: a node can't
tell whether its incoming edges are alternatives or all required. This
builder keeps Reactome's structure:

    reaction nodes   one per BiochemicalReaction; logic AND over its inputs
                     and catalyst; carries the step (``time``), pathway,
                     event type, stable ID, release date
    complex nodes    logic AND over their components
    set nodes        logic OR over their members (EntitySet / "[OR] ..."),
                     kept as nodes, never dissolved
    leaf nodes       proteins, small molecules, DNA, RNA, other entities

Edges (``nx.MultiDiGraph``, edge key = edge type, so an entity that is both
input and catalyst of one reaction keeps both):

    input        entity -> reaction      stoichiometry (1 unless Reactome says otherwise)
    output       reaction -> entity      stoichiometry
    catalyst     entity -> reaction      control_type
    regulator    entity -> reaction      control_type (ACTIVATION / INHIBITION)
    component    part -> complex         stoichiometry
    member       member -> set
    next_step    reaction -> reaction    curated PathwayStep nextStep order

``G.graph["pathways"]`` holds the pathway hierarchy: {pathway stable ID:
{"name", "children": [sub-pathway IDs], "reactions": [reaction nodes]}}.

Every edge points from what is needed to what it enables, so "is X
available" flows along edges: a set needs any ``member`` in-edge, a complex
all ``component`` in-edges, a reaction all ``input`` and ``catalyst``
in-edges. ``next_step`` and ``regulator`` edges are annotations, not
requirements.

Entity nodes are keyed by the same state-aware labels as the flat graph
(``name [location]``, disambiguated by ``state_key``), reaction nodes by
stable ID (or the BioPAX ID when there is none). Entities that only occur
inside complexes or sets are included: they are where expression data
attaches.

    G = ReactomeBioPAX(uniprot_accession_num=True).parse_biopax_into_reaction_graph("R-HSA-162582.xml")
    [n for n, d in G.nodes(data=True) if d["logic"] == "OR"]          # sets
    G.in_edges("R-HSA-177934", keys=True)                             # what a reaction needs
"""

from __future__ import annotations

import typing

import networkx as nx

ENTITY_STORES = ("proteins", "molecules", "dna", "rna", "physical_entity", "complexes")
STORE_TYPE = {"proteins": "protein", "molecules": "small_molecule", "dna": "dna", "rna": "rna",
              "physical_entity": "physical_entity", "complexes": "complex"}
REQUIRED_EDGES = frozenset({"input", "catalyst", "component", "member"})

# record fields copied onto entity nodes
_ENTITY_FIELDS = ("name", "gene", "state_key", "modifications", "modification_sites", "fragments",
                  "first_release", "graft")


class EntityAdder:
    """Adds parser entities to ``G`` as nodes, with their set / complex
    structure, on first use; ``adder(eid)`` returns the node.

    ``anchor(eid, rec)`` may return an existing node to use instead (the
    entity is then not added, nor its parts); ``rename(eid, rec, label)``
    picks the key of a new node whose label is already taken (default:
    share the node, i.e. the same state under the same label); ``extra(eid,
    rec)`` returns attributes for new nodes."""

    def __init__(self, G, parser, anchor=None, rename=None, extra=None):
        self.G, self.p = G, parser
        self.anchor, self.rename, self.extra = anchor, rename, extra
        self.memo: dict[str, str] = {}

    def __call__(self, eid: str) -> typing.Optional[str]:
        if eid in self.memo:
            return self.memo[eid]
        store = next((s for s in ENTITY_STORES if eid in getattr(self.p, s)), None)
        if store is None:
            return None
        rec = getattr(self.p, store)[eid]
        if self.anchor is not None and (hit := self.anchor(eid, rec)) is not None:
            self.memo[eid] = hit
            return hit
        G = self.G
        node = self.p._make_label_for_id(eid)
        if node in G and self.rename is not None:
            node = self.rename(eid, rec, node)
        self.memo[eid] = node
        if node in G:
            G.nodes[node]["entity_ids"].append(eid)
            return node
        members = rec.get("members") or []
        components = (rec.get("components") or []) if store == "complexes" else []
        G.add_node(
            node, kind="entity", entity_type=STORE_TYPE[store],
            logic="OR" if members else "AND" if components else None,
            location=(rec.get("cellularLocation") or {}).get("common_name"),
            uniprot=_uniprot(rec), entity_ids=[eid], stable_id=_entity_stable_id(rec),
            **{f: rec[f] for f in _ENTITY_FIELDS if rec.get(f) is not None},
            **(self.extra(eid, rec) if self.extra else {}),
        )
        for m in members:
            child = self(m)
            if child is not None and child != node:
                G.add_edge(child, node, key="member", type="member")
        if components and not members:
            stoich = self.p._component_stoichiometry(rec)
            for c in components:
                child = self(c)
                if child is not None and child != node:
                    G.add_edge(child, node, key="component", type="component", stoichiometry=stoich.get(c))
        return node


def add_reaction_edges(G, parser, rid: str, node, entity, include_regulation: bool = True) -> None:
    """input / output / catalyst / regulator edges of parser reaction ``rid``
    onto reaction node ``node``; ``entity`` maps entity IDs to nodes."""
    left, right, _ = parser.reactions[rid]
    stoich = parser.reaction_meta.get(rid, {}).get("stoichiometry") or {}
    for e in left:
        if (n := entity(e)) is not None:
            G.add_edge(n, node, key="input", type="input", stoichiometry=stoich.get(e, 1.0))
    for e in right:
        if (n := entity(e)) is not None:
            G.add_edge(node, n, key="output", type="output", stoichiometry=stoich.get(e, 1.0))
    cat = parser.catalysis_dets.get(rid)
    if cat and (n := entity(cat["controller"])) is not None:
        G.add_edge(n, node, key="catalyst", type="catalyst", control_type=cat["controlType"])
    if include_regulation:
        for ctrl in parser.control_dets.get(rid, ()):
            if (n := entity(ctrl["controller"])) is not None:
                G.add_edge(n, node, key="regulator", type="regulator", control_type=ctrl["controlType"])


class _ReactionGraphMixin:
    """Adds ``parse_biopax_into_reaction_graph`` to ``ReactomeBioPAX``."""

    def parse_biopax_into_reaction_graph(
        self,
        filename: str,
        include_regulation: bool = True,
        grafts: typing.Iterable = (),
        release_dates: typing.Optional[dict] = None,
    ) -> nx.MultiDiGraph:
        """Parse a BioPAX Level 3 file into the unflattened reaction graph
        (see the module docstring).

        Args:
            filename: BioPAX file path (or anything ``resolve_source`` takes).
            include_regulation: add ``regulator`` edges from bp:Control.
            grafts: ``reactome_graphs.graft.Graft`` objects applied after parsing.
            release_dates: {reaction stable ID: 'YYYY-MM-DD'}; reaction nodes
                get ``release_date``, entity nodes ``first_release``.
        """
        self.parse_biopax3_file(filename)
        for graft in grafts:
            graft.apply(self)
        if release_dates is not None:
            from ..release import annotate_release_dates

            annotate_release_dates(self, release_dates)
        return self.build_reaction_graph(include_regulation=include_regulation)

    def build_reaction_graph(self, include_regulation: bool = True) -> nx.MultiDiGraph:
        """Build the reaction graph from an already parsed file."""
        self._label_cache = {}
        G = nx.MultiDiGraph()
        entity = EntityAdder(G, self)

        # every entity, so structure-only entities (inside complexes / sets) are present
        for store in ENTITY_STORES:
            for eid in getattr(self, store):
                entity(eid)

        rank: dict[str, tuple] = {}
        for step_id in sorted(self.reactionOrder, key=self._step_sort_key):
            rid = self.reactionOrder[step_id][0][0]
            if rid in self.reactions and rid not in rank:
                pathway_id, local = self.step_order.get(step_id, (None, None))
                rank[rid] = (len(rank), local, step_id)
        for rid in self.reactions:           # reactions in no PathwayStep go last
            if rid not in rank:
                rank[rid] = (len(rank), None, None)

        reaction_node: dict[str, str] = {}
        for rid, (left, right, reaction_type) in self.reactions.items():
            meta = self.reaction_meta.get(rid, {})
            node = meta.get("stable_id") or rid
            reaction_node[rid] = node
            events = self.reaction_events.get(rid, {})
            time, local, step_id = rank[rid]
            G.add_node(
                node, kind="reaction", logic="AND", reaction_id=rid, stable_id=meta.get("stable_id"),
                name=meta.get("name", ""), reaction_type=reaction_type,
                event_type=events.get("event_type"), time=time, local_order=local, step_id=step_id,
                pathway=self.reaction_to_pathway.get(rid),
                order_confidence=getattr(self, "reaction_order_confidence", {}).get(rid, "unlinked"),
                release_date=meta.get("release_date"), ec_numbers=meta.get("ec_numbers", []),
                **({"graft": meta["graft"]} if meta.get("graft") else {}),
            )
            add_reaction_edges(G, self, rid, node, entity, include_regulation)

        step_reaction = {sid: d[0][0] for sid, d in self.reactionOrder.items() if d[0] and d[0][0] in self.reactions}
        for sid, (_, next_steps) in self.reactionOrder.items():
            if sid not in step_reaction:
                continue
            for ns in next_steps:
                if ns in step_reaction:
                    a, b = reaction_node[step_reaction[sid]], reaction_node[step_reaction[ns]]
                    if a != b:
                        G.add_edge(a, b, key="next_step", type="next_step")
        G.graph["pathways"] = self._pathway_tree(reaction_node)
        return G

    def _pathway_tree(self, reaction_node: dict) -> dict:
        """{pathway stable ID: {"name", "children": [pathway IDs], "reactions":
        [reaction nodes]}}, direct components only."""
        sid = getattr(self, "pathway_stable_ids", {})
        tree = {}
        for pid, comps in getattr(self, "pathway_components", {}).items():
            if not sid.get(pid):
                continue
            tree[sid[pid]] = {
                "name": self.pathway_names.get(pid, pid),
                "children": [sid[c] for c in comps if sid.get(c)],
                "reactions": [reaction_node[c] for c in comps if c in reaction_node],
            }
        return tree

    def parse_biopax_into_reaction_hypergraph(self, filename: str, **kwargs):
        """The reaction graph as a HyperNetX hypergraph (see ``to_hypergraph``)."""
        return to_hypergraph(self.parse_biopax_into_reaction_graph(filename, **kwargs))

    def _component_stoichiometry(self, rec: dict) -> dict:
        out = {}
        for sid in rec.get("componentStoichiometry") or ():
            s = self.stoichometry.get(sid)
            if not s:
                continue
            try:
                out[s["physicalEntity"].lstrip("#")] = float(s["stoichiometricCoefficient"])
            except (TypeError, ValueError):
                pass
        return out


def _entity_stable_id(rec: dict) -> typing.Optional[str]:
    return next((x["DB_ID"] for x in rec.get("xref") or ()
                 if isinstance(x, dict) and x.get("DB_NAME") == "Reactome"), None)


def _uniprot(rec: dict) -> typing.Optional[str]:
    u = rec.get("uniprot_id")
    return u.removeprefix("UniProt:") if isinstance(u, str) and u else None


_REACTION_EDGE_FIELDS = ("name", "stable_id", "reaction_type", "event_type", "time", "local_order",
                         "pathway", "order_confidence", "release_date", "graft", "disease", "effect",
                         "present", "failed", "normal_reactions", "step", "loop")


def to_hypergraph(G: nx.MultiDiGraph):
    """The unflattened hypergraph of a reaction graph (overlays included).

    Nodes are the entity nodes of ``G`` — complexes and sets too, with their
    attributes. Hyperedges, each with ``tail`` / ``head`` node lists (HyperNetX
    edges are undirected sets, so direction lives in the attributes) and a
    ``logic``:

        reactants_{r}     tail = inputs                 AND   per reaction r
        products_{r}      head = outputs
        catalysis_{r}     tail = catalyst, head = inputs
        regulation_{r}_{i} tail = regulator, head = inputs   control_type
        complex_{c}       tail = components, head = c   AND
        set_{s}           tail = members, head = s      OR

    Reaction hyperedges carry the reaction's attributes (time, pathway,
    event type, ...), ``reaction`` (the reaction node) and
    ``stoichiometry`` [[node, coefficient], ...]; reactants edges also list
    ``next_steps`` (curated nextStep reactions). Empty hyperedges (a failed
    disease reaction has no outputs) are left out. HyperNetX flattens
    dict-valued properties, so every dict attribute (stoichiometry,
    ``present`` / ``expression`` per context) is stored as [[key, value], ...].
    """
    try:
        import hypernetx as hnx
    except ImportError as e:
        raise ImportError("HyperNetX is required: pip install 'reactome-graphs[hypergraph]'") from e

    edges: dict[str, list] = {}
    attrs: dict[str, dict] = {}

    def add(edge, tail, head, /, **a):
        nodes = list(dict.fromkeys([*tail, *head]))
        if nodes:
            edges[edge] = nodes
            attrs[edge] = {"tail": list(tail), "head": list(head), **a}

    for n, d in G.nodes(data=True):
        if d["kind"] == "reaction":
            ins = {k: [] for k in ("input", "output", "catalyst", "regulator", "next_step")}
            stoich = {}
            for u, _, k, ed in G.in_edges(n, keys=True, data=True):
                if k in ins:
                    ins[k].append((u, ed))
            for _, v, k, ed in G.out_edges(n, keys=True, data=True):
                if k in ins:
                    ins[k].append((v, ed))
            inputs = [u for u, _ in ins["input"]]
            outputs = [v for v, _ in ins["output"]]
            for x, ed in ins["input"] + ins["output"]:
                stoich[x] = ed.get("stoichiometry", 1.0)
            base = {f: d[f] for f in _REACTION_EDGE_FIELDS if d.get(f) is not None} | {"reaction": n}
            nxt = [v for v, _ in ins["next_step"] if G.nodes[v]["kind"] == "reaction" and v != n]
            add(f"reactants_{n}", inputs, [], role="reactants", logic="AND", next_steps=nxt,
                stoichiometry=[[x, stoich[x]] for x in inputs], **base)
            add(f"products_{n}", [], outputs, role="products",
                stoichiometry=[[x, stoich[x]] for x in outputs], **base)
            for c, ed in ins["catalyst"]:
                add(f"catalysis_{n}", [c], inputs, role="catalysis", control_type=ed.get("control_type"), **base)
            for i, (c, ed) in enumerate(ins["regulator"]):
                add(f"regulation_{n}_{i}", [c], inputs, role="regulation", control_type=ed.get("control_type"), **base)
        elif d.get("logic") in ("AND", "OR"):
            key = "component" if d["logic"] == "AND" else "member"
            parts = [(u, ed) for u, _, k, ed in G.in_edges(n, keys=True, data=True) if k == key]
            if not parts:
                continue
            if d["logic"] == "AND":
                add(f"complex_{n}", [u for u, _ in parts], [n], role="complex", logic="AND",
                    stoichiometry=[[u, ed.get("stoichiometry")] for u, ed in parts])
            else:
                add(f"set_{n}", [u for u, _ in parts], [n], role="set", logic="OR")

    H = hnx.Hypergraph(edges)
    _set_properties(H.edges.property_store, {e: _pairs(a) for e, a in attrs.items()})
    _set_properties(H.nodes.property_store, {n: _pairs(G.nodes[n]) for n in H.nodes})
    return H


def _pairs(attrs: dict) -> dict:
    """HyperNetX flattens dict-valued properties into their keys; store
    dicts (``present``, ``expression`` per context, ...) as [[key, value], ...]."""
    return {k: [[a, b] for a, b in v.items()] if isinstance(v, dict) else v for k, v in attrs.items()}


def _set_properties(store, props: dict) -> None:
    """Bulk-load {uid: {name: value}} into a HyperNetX PropertyStore. One
    ``set_property`` call per value takes ~10 s on Signal Transduction, so
    write the misc-properties column at once when the store has one."""
    data = getattr(store, "_data", None)
    if data is not None and "misc_properties" in getattr(data, "columns", ()):
        import pandas as pd

        defaults = dict(store.default_properties)
        uids = list(dict.fromkeys([*data.index, *props]))
        rows = []
        for uid in uids:
            row = {**defaults, **(data.loc[uid].to_dict() if uid in data.index else {})}
            row["misc_properties"] = {**(row.get("misc_properties") or {}), **props.get(uid, {})}
            rows.append(row)
        store._data = pd.DataFrame(rows, index=pd.Index(uids, name=data.index.name))[list(data.columns)]
        return
    for uid, p in props.items():
        for k, v in p.items():
            store.set_property(uid, k, v)


def requirements(G: nx.MultiDiGraph, node) -> dict[str, list]:
    """What ``node`` needs, by logic: {"all": [...]} for AND nodes (reaction
    inputs + catalyst, complex components), {"any": [...]} for sets."""
    need = [u for u, _, k in G.in_edges(node, keys=True) if k in REQUIRED_EDGES]
    return {"any": need} if G.nodes[node].get("logic") == "OR" else {"all": need}


__all__ = ["_ReactionGraphMixin", "EntityAdder", "add_reaction_edges", "requirements", "to_hypergraph",
           "REQUIRED_EDGES"]
