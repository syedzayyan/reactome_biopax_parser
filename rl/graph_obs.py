"""
A CascadeEnv state as node features on the cascade graph, for a GNN agent.

Nodes are the env's reactions (indices 0..n-1, same order as the actions)
followed by the healthy entities. Edges are the cascade's own, one relation
per edge kind and direction (input, output, catalyst, regulator,
component, member, next_step; forward and reverse).

Node features: a static block (node type, event type, location,
modified) and a dynamic block that depends on the scenario and on what has
fired:

    reaction   fired, target, variant-blocked, variant-forced
    entity     made (output of a fired reaction), knocked out / absent

Optional ``protein_features`` ({UniProt accession: vector}, e.g. ESM-2):
reduced by PCA to ``n_pca`` dims and appended to the static block of
protein nodes (zeros elsewhere, plus a has-features flag).

Unwired nodes (``env.unwired``, node ids; set by the newgene / drug tasks):
they stay in the graph but every edge touching them is dropped, in every
scenario, as for a gene or drug nobody has curated into the pathway. The
graph is the same in every scenario, so nothing tells the agent where an
unwired node used to be. ``links`` keeps their true neighbours, used for a
link-prediction loss only on ``env.unwired_train``. ``detached(si)`` lists
the unwired nodes (plus any per-scenario ``detach``).

``detach`` in a scenario spec (genes) drops edges in that scenario only
(``edge_mask``). Don't use it for evaluation: the neighbours of a node
detached in one scenario lose a message there, which the agent can spot.

Only the leaf perturbation is given (a knocked-out protein, or one absent
in the cell context), not its consequence: whether a complex or a reaction
downstream is lost, and so whether the target is reachable, is for the
agent to work out. Nothing tells the agent which reactions are enabled.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import torch

from reactome_graphs.features import (
    DRUG_EDGE_KINDS,
    EVENT_TYPES,
    LOCATIONS,
    NODE_TYPES,
    node_type,
    onehot,
    relations,
)
from reactome_graphs.features import EDGE_KINDS as CASCADE_EDGE_KINDS
from reactome_graphs.propagate import _healthy, context_absent, knockout, variant_effects

from .env import CascadeEnv

# The vocabulary is the corpus's, not this experiment's, so it comes from
# reactome_graphs.features. The agent's graph adds drug nodes, so it uses the
# cascade's edge kinds *plus* the two drug ones; the learned propagator
# (sim/) uses the cascade's alone. Keeping that difference named here is why
# the two stopped drifting apart.
EDGE_KINDS = list(CASCADE_EDGE_KINDS + DRUG_EDGE_KINDS)
RELATIONS = list(relations(drugs=True))
# relations each tower may use (see gnn.py): events talk to events, entities to entities
EVENT_RELATIONS = ["next_step", "next_step_rev"]
ENTITY_RELATIONS = ["component", "component_rev", "member", "member_rev", "inhibits", "inhibits_rev",
                    "activates", "activates_rev"]
DYN = ["fired", "target", "v_blocked", "v_forced", "made", "absent", "applied"]
_onehot = onehot                                   # kept: rl.link_prior imports it


def _sparse_mean(dst, src, n) -> torch.Tensor:
    """Row-normalised (mean over in-neighbours) sparse matrix [n, n]."""
    if not dst:
        return torch.sparse_coo_tensor(torch.zeros(2, 0, dtype=torch.long), torch.zeros(0), (n, n)).coalesce()
    idx = torch.tensor([dst, src])
    deg = np.bincount(dst, minlength=n).astype(np.float32)
    val = torch.tensor(1.0 / deg[dst])
    return torch.sparse_coo_tensor(idx, val, (n, n)).coalesce()


class GraphObs:
    """Static graph tensors for ``env`` plus ``features(si, fired)``."""

    def __init__(self, env: CascadeEnv, protein_features: dict | None = None, n_pca: int = 32,
                 drug_features: dict | None = None):
        self.env = env
        C = env.C
        H = _healthy(C)
        ents = sorted((n for n, d in H.nodes(data=True) if d.get("kind") != "reaction"), key=str)
        self.nodes = list(env.reactions) + ents
        self.idx = {x: i for i, x in enumerate(self.nodes)}
        self.n_react = env.n
        self.N = N = len(self.nodes)
        self.types = torch.tensor([NODE_TYPES.index(node_type(C.nodes[x])) for x in self.nodes])

        static = []
        for x in self.nodes:
            d = C.nodes[x]
            row = _onehot(node_type(d), NODE_TYPES)
            row += _onehot(d.get("event_type"), EVENT_TYPES) if d.get("kind") == "reaction" else [0.0] * len(EVENT_TYPES)
            row += (_onehot(str(d.get("location") or "").lower() or None, LOCATIONS, lambda v, x: x.lower() in v)
                    if d.get("kind") != "reaction" else [0.0] * len(LOCATIONS))
            row += [float(bool(d.get("modifications")))]
            static.append(row)
        self.static = torch.tensor(static)
        self.has_pf = protein_features is not None
        if self.has_pf:
            acc = [str(C.nodes[x].get("uniprot") or "").split("-")[0] if C.nodes[x].get("entity_type") == "protein"
                   else "" for x in self.nodes]
            self.static = torch.cat([self.static, self._feature_block(acc, protein_features, n_pca)], dim=1)
        if drug_features is not None:
            keys = [str(x) if C.nodes[x].get("entity_type") == "drug" else "" for x in self.nodes]
            self.static = torch.cat([self.static, self._feature_block(keys, drug_features, n_pca)], dim=1)
        self.n_static = self.static.shape[1]
        self.n_features = self.n_static + len(DYN)

        unwired = set(getattr(env, "unwired", ()))
        self.unwired = torch.tensor(sorted(self.idx[x] for x in unwired if x in self.idx), dtype=torch.long)
        self.link_ok = torch.zeros(N, dtype=torch.bool)
        for x in getattr(env, "unwired_train", ()):
            if x in self.idx:
                self.link_ok[self.idx[x]] = True
        edges = {r: ([], []) for r in RELATIONS}
        for u, v, k in H.edges(keys=True):
            if k not in EDGE_KINDS or u not in self.idx or v not in self.idx or u in unwired or v in unwired:
                continue
            a, b = self.idx[u], self.idx[v]
            edges[k][0].append(b); edges[k][1].append(a)                 # message u -> v
            edges[k + "_rev"][0].append(a); edges[k + "_rev"][1].append(b)
        self.adj = {r: _sparse_mean(*edges[r], N) for r in RELATIONS}
        # flat edge list for gather / scatter message passing (gnn.RelLayer)
        el = [(r, *self.adj[R]._indices().tolist(), self.adj[R]._values().tolist()) for r, R in enumerate(RELATIONS)]
        self._edges = {r: (torch.tensor(s, dtype=torch.long), torch.tensor(d_, dtype=torch.long),
                           torch.tensor(v, dtype=torch.float32)) for r, (d_, s), v in
                       ((r, (ix[0], ix[1]), v) for r, *ix, v in ((e[0], e[1], e[2], e[3]) for e in el))}
        self._edge_cache = {}

        # reaction -> entity role matrices (row-normalised), for pooling participants
        def role(kinds, outgoing):
            M = torch.zeros(self.n_react, N)
            for i, r in enumerate(env.reactions):
                es = H.out_edges(r, keys=True) if outgoing else H.in_edges(r, keys=True)
                for u, v, k in es:
                    e = v if outgoing else u
                    if k in kinds and e in self.idx and e not in unwired:
                        M[i, self.idx[e]] = 1.0
            return M / M.sum(1, keepdim=True).clamp(min=1)
        self.role_in = role({"input"}, False)
        self.role_out = role({"output"}, True)
        self.role_cat = role({"catalyst", "regulator"}, False)
        self.produces = (self.role_out > 0).float()                      # [n_react, N]

        # true neighbours of each node over the cascade's own edges (either direction)
        nb = [set() for _ in range(N)]
        for u, v, k in H.edges(keys=True):
            if k in EDGE_KINDS and k != "next_step" and u in self.idx and v in self.idx:
                nb[self.idx[u]].add(self.idx[v]); nb[self.idx[v]].add(self.idx[u])
        self.links = [sorted(x) for x in nb]
        # per scenario: leaf-absent entities and variant flags on reactions; detached nodes
        self._scen = [self._scenario_block(sc.spec) for sc in env.scenarios]
        self._detach = [self._detach_nodes(sc.spec) for sc in env.scenarios]
        self.max_detach = max([len(x) for x in self._detach] + [0]) + len(self.unwired) or 1

    def _feature_block(self, acc: list, pf: dict, n_pca: int) -> torch.Tensor:
        """PCA (over the nodes that have one) of each node's vector ``pf[acc[i]]``, + a has-vector flag."""
        keys = sorted({a for a in acc if a in pf})
        out = torch.zeros(self.N, n_pca + 1)
        if not keys:
            return out
        Xp = torch.stack([torch.as_tensor(pf[a], dtype=torch.float32) for a in keys])
        Xp = Xp - Xp.mean(0)
        U, S, V = torch.pca_lowrank(Xp, q=min(n_pca, *Xp.shape))
        Z = Xp @ V
        Z = Z / Z.std(0).clamp(min=1e-6)
        row = {a: i for i, a in enumerate(keys)}
        for i, a in enumerate(acc):
            if a in row:
                out[i, :Z.shape[1]] = Z[row[a]]
                out[i, -1] = 1.0
        return out

    def _detach_nodes(self, spec: dict) -> torch.Tensor:
        genes = set(spec.get("detach", ()))
        C = self.env.C
        out = [i for x, i in self.idx.items()
               if C.nodes[x].get("entity_type") == "protein" and C.nodes[x].get("gene") in genes]
        out += [self.idx[x] for x in spec.get("detach_drugs", ()) if x in self.idx]
        return torch.tensor(sorted(out), dtype=torch.long)

    def detached(self, si: torch.Tensor):
        """-> (D [B, Dmax] node indices, valid [B, Dmax] bool)."""
        B = len(si)
        D = torch.zeros(B, self.max_detach, dtype=torch.long)
        ok = torch.zeros(B, self.max_detach, dtype=torch.bool)
        for b, s in enumerate(si.tolist()):
            d = torch.cat([self.unwired, self._detach[s]]) if len(self._detach[s]) else self.unwired
            D[b, :len(d)] = d
            ok[b, :len(d)] = True
        return D, ok

    def edge_mask(self, si: torch.Tensor, rels: list[int]) -> torch.Tensor | None:
        """[B, E] 0/1 over ``edges_for(rels)``: 0 where an edge touches a
        detached node of that scenario; None if no scenario in ``si`` detaches."""
        if all(len(self._detach[s]) == 0 for s in si.tolist()):
            return None
        src, dst, _, _ = self.edges_for(rels)
        out = torch.ones(len(si), len(src))
        for b, s in enumerate(si.tolist()):
            d = self._detach[s]
            if len(d):
                out[b] = (~(torch.isin(src, d) | torch.isin(dst, d))).float()
        return out

    def edges_for(self, rels: list[int]):
        """(src, dst, local relation index, weight) over the relations ``rels``."""
        key = tuple(rels)
        if key not in self._edge_cache:
            parts = [(self._edges[r][0], self._edges[r][1], torch.full_like(self._edges[r][0], j), self._edges[r][2])
                     for j, r in enumerate(rels)]
            self._edge_cache[key] = tuple(torch.cat(x) for x in zip(*parts))
        return self._edge_cache[key]

    def _scenario_block(self, spec: dict) -> torch.Tensor:
        C = self.env.C
        block = torch.zeros(self.N, 4)                                   # v_blocked, v_forced, absent, applied (drug)
        for x in spec.get("drugs", ()):
            if x in self.idx:
                block[self.idx[x], 3] = 1.0
        genes = set(spec.get("genes", ()))
        absent = context_absent(C, spec["context"]) if spec.get("context") is not None else set()
        for x, i in self.idx.items():
            d = C.nodes[x]
            leaf = d.get("kind") != "reaction" and node_type(d) in ("protein", "nucleic_acid", "small_molecule", "other")
            if leaf and (d.get("gene") in genes or x in absent):
                block[i, 2] = 1.0
        if spec.get("variants") is not None:
            v = spec["variants"]
            vabs = knockout(C, genes) if genes else set()
            vabs |= absent
            eff = variant_effects(C, None if v == "all" else v, vabs)
            for r in eff["blocked"]:
                if r in self.idx:
                    block[self.idx[r], 0] = 1.0
            for r in eff["forced"]:
                if r in self.idx:
                    block[self.idx[r], 1] = 1.0
        for r in spec.get("blocked", ()):
            if r in self.idx:
                block[self.idx[r], 0] = 1.0
        for r in spec.get("forced", ()):
            if r in self.idx:
                block[self.idx[r], 1] = 1.0
        return block

    def add_scenario(self, spec: dict) -> int:
        """Register a scenario not in ``env.scenarios`` (held-out); returns its index here."""
        self._scen.append(self._scenario_block(spec))
        self._detach.append(self._detach_nodes(spec))
        self.max_detach = max(self.max_detach, len(self._detach[-1]) + len(self.unwired))
        return len(self._scen) - 1

    def features(self, si: torch.Tensor, ti: torch.Tensor, fired: torch.Tensor) -> torch.Tensor:
        """``si``, ``ti`` [B] scenario / target-action indices, ``fired`` [B, n_react]
        float -> node features [B, N, n_features]."""
        B = fired.shape[0]
        made = (fired @ self.produces).clamp(max=1.0)                    # [B, N]
        for b, s in enumerate(si.tolist()):                              # no wiring leak via "made"
            if len(self._detach[s]):
                made[b, self._detach[s]] = 0.0
        dyn = torch.zeros(B, self.N, len(DYN))
        dyn[:, :self.n_react, 0] = fired
        dyn[torch.arange(B), ti, 1] = 1.0
        sc = torch.stack([self._scen[int(s)] for s in si])               # [B, N, 4]
        dyn[:, :, 2] = sc[:, :, 0]
        dyn[:, :, 3] = sc[:, :, 1]
        dyn[:, :, 4] = made
        dyn[:, :, 5] = sc[:, :, 2]
        dyn[:, :, 6] = sc[:, :, 3]
        return torch.cat([self.static.expand(B, -1, -1), dyn], dim=-1)


__all__ = ["GraphObs", "NODE_TYPES", "RELATIONS", "EVENT_RELATIONS", "ENTITY_RELATIONS"]
