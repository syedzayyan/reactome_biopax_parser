"""Turning a cascade and a perturbation into node features.

The vocabulary a model sees -- node types, event types, compartments, edge
relations -- is a property of the corpus, not of any one experiment, so it
lives here and both benchmarks import it. It used to be defined in
``rl/graph_obs.py`` and copied into the learned-propagator dataset, and the
two had already drifted: the agent's graph carries ``inhibits`` / ``activates``
edges to drug nodes that the propagator's does not. That difference is real
and is kept, but as a named distinction rather than an accident:

    EDGE_KINDS        the cascade's own seven edge kinds
    DRUG_EDGE_KINDS   the two added by ``drugs.add_drug_nodes``
    relations(drugs)  both directions of either set, in a fixed order

**What a model is told, and what it is not.** ``perturb_block`` marks only the
*leaf* perturbation -- the protein knocked out, the reaction a variant forces,
the slot an agonist fills. It never marks the consequence. Whether a complex
two steps down is still assembled, and so which reactions still fire, is the
question being asked; handing over ``context.presence`` would be handing over
the answer.

**The wiring never changes between scenarios.** A perturbation is a feature,
never a dropped edge. Dropping the edges of a perturbed node per scenario
leaks: its neighbours lose a message in that scenario only, which is visible
to a model, and an earlier link-prediction head drove its loss to zero by step
1,000 with no node features at all. Where a node genuinely has to be absent
from the graph -- an uncurated gene or drug -- it is unwired in *every*
scenario (``rl.graph_obs``'s ``unwired``), so nothing marks where it used to be.
"""

from __future__ import annotations

import typing

import networkx as nx
import numpy as np

from .propagate import _healthy, agonist_effects, context_absent, knockout, variant_effects

NODE_TYPES = ["reaction", "protein", "complex", "set", "small_molecule", "nucleic_acid",
              "other", "drug"]
EVENT_TYPES = ["binding", "phosphorylation", "expression", "translocation", "transition",
               "dissociation", "hydrolysis", "cleavage", "ubiquitination",
               "dephosphorylation", "exchange", "sumoylation", "glycosylation",
               "degradation", "modification", "other"]
LOCATIONS = ["cytosol", "nucleoplasm", "plasma membrane", "extracellular region",
             "endoplasmic reticulum", "mitochondri", "golgi", "lysosom", "endosom", "other"]
#: the cascade's own edges
EDGE_KINDS = ("input", "output", "catalyst", "regulator", "component", "member", "next_step")
#: added when drugs are put on the graph (``drugs.add_drug_nodes``)
DRUG_EDGE_KINDS = ("inhibits", "activates")
#: the per-scenario feature block, in order
PERTURB = ("absent", "v_blocked", "v_forced", "ag_forced", "supplied")
#: leaf entity types a perturbation can be marked on
LEAF_TYPES = ("protein", "nucleic_acid", "small_molecule", "other")


def relations(drugs: bool = False) -> tuple[str, ...]:
    """Edge kinds in both directions, forward then reverse, in a fixed order."""
    kinds = EDGE_KINDS + (DRUG_EDGE_KINDS if drugs else ())
    return tuple(f"{k}{d}" for k in kinds for d in ("", "_rev"))


def node_type(d: dict) -> str:
    """The node's type for the one-hot: drugs and OR sets before entity type."""
    if d.get("entity_type") == "drug":
        return "drug"
    if d.get("kind") == "reaction":
        return "reaction"
    if d.get("logic") == "OR":
        return "set"
    t = d.get("entity_type")
    if t in ("dna", "rna"):
        return "nucleic_acid"
    return t if t in NODE_TYPES else "other"


def onehot(value, vocab, match=lambda v, x: v == x) -> list[float]:
    """One-hot over ``vocab``; anything unmatched falls in the last slot."""
    out = [0.0] * len(vocab)
    hit = next((i for i, x in enumerate(vocab[:-1]) if value is not None and match(value, x)),
               len(vocab) - 1)
    out[hit] = 1.0
    return out


def static_block(C: nx.MultiDiGraph, nodes: typing.Sequence) -> np.ndarray:
    """Node type / event type / compartment / modified, one row per node.

    Event type is only set on reactions and compartment only on entities, so
    the two blocks never overlap; a reaction's compartment is its
    participants' and would be a sum, not a value.
    """
    rows = []
    for x in nodes:
        d = C.nodes[x]
        row = onehot(node_type(d), NODE_TYPES)
        row += (onehot(d.get("event_type"), EVENT_TYPES) if d.get("kind") == "reaction"
                else [0.0] * len(EVENT_TYPES))
        row += (onehot(str(d.get("location") or "").lower() or None, LOCATIONS,
                       lambda v, x: x.lower() in v)
                if d.get("kind") != "reaction" else [0.0] * len(LOCATIONS))
        row.append(float(bool(d.get("modifications"))))
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def edge_block(C: nx.MultiDiGraph, idx: dict, drugs: bool = False
               ) -> tuple[np.ndarray, np.ndarray]:
    """``(src, dst)`` and a relation id per edge, both directions.

    Only healthy nodes are wired: disease reactions are an overlay used to
    derive a perturbation, never part of the graph a model sees.
    """
    H = _healthy(C)
    rels = relations(drugs)
    rid = {r: i for i, r in enumerate(rels)}
    kinds = EDGE_KINDS + (DRUG_EDGE_KINDS if drugs else ())
    src, dst, rel = [], [], []
    for u, v, k in H.edges(keys=True):
        if k not in kinds or u not in idx or v not in idx:
            continue
        a, b = idx[u], idx[v]
        src.append(a); dst.append(b); rel.append(rid[k])
        src.append(b); dst.append(a); rel.append(rid[k + "_rev"])
    return (np.asarray([src, dst], dtype=np.int64).reshape(2, -1),
            np.asarray(rel, dtype=np.int64))


def perturb_block(C: nx.MultiDiGraph, kwargs: dict, nodes: typing.Sequence,
                  idx: dict) -> np.ndarray:
    """``[N, len(PERTURB)]`` for one perturbation, as ``scenario`` keywords.

    ``kwargs`` is what would be passed to ``propagate.scenario`` -- ``genes``,
    ``context``, ``variants``, ``agonise``. The leaf marks only; see the
    module docstring.
    """
    block = np.zeros((len(nodes), len(PERTURB)), dtype=np.float32)
    genes = set(kwargs.get("genes", ()) or ())
    absent: set = set()
    if kwargs.get("context") is not None:
        absent |= context_absent(C, kwargs["context"])

    H = _healthy(C)
    for x in nodes:
        if x not in H:
            continue
        d = C.nodes[x]
        if (d.get("kind") != "reaction" and node_type(d) in LEAF_TYPES
                and (d.get("gene") in genes or x in absent)):
            block[idx[x], 0] = 1.0

    derived = (knockout(C, genes) if genes else set()) | absent
    if kwargs.get("variants") is not None:
        v = kwargs["variants"]
        eff = variant_effects(C, None if v == "all" else v, derived)
        for r in eff["blocked"]:
            if r in idx:
                block[idx[r], 1] = 1.0
        for r in eff["forced"]:
            if r in idx:
                block[idx[r], 2] = 1.0
    if kwargs.get("agonise"):
        ag = agonist_effects(C, kwargs["agonise"], derived)
        for r in ag["forced"]:
            if r in idx:
                block[idx[r], 3] = 1.0
        for e in ag["supplied"]:
            if e in idx:
                block[idx[e], 4] = 1.0
    return block


__all__ = ["DRUG_EDGE_KINDS", "EDGE_KINDS", "EVENT_TYPES", "LEAF_TYPES", "LOCATIONS",
           "NODE_TYPES", "PERTURB", "edge_block", "node_type", "onehot", "perturb_block",
           "relations", "static_block"]
