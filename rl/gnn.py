"""
GNN encoders and action heads over a GraphObs.

Two encoders, same depth, for the alignment comparison:

    flat     one shared input projection for every node, then message
             passing over all relations: reactions (events) and entities of
             every type are mixed in one space from the first layer.
    towers   a separate input projection per node type (reaction, protein,
             complex, set, small molecule, ...), then ``tower_layers`` in
             which events only talk to events (next_step) and entities only
             to entities (component / member), so the two views are built
             independently. Then ``joint_layers`` over all relations.

With ``towers``, an alignment loss can be added (``alignment_loss``): each
reaction's event-tower embedding is projected (MLP) into the entity space
and should match the pooled entity-tower embeddings of its own
participants (inputs / outputs / catalysts) better than any other
reaction's, by a margin: the N-pairs margin loss of Yadav & McMillan
(arXiv 2410.23437), with the entity side detached (their frozen space A).
The views are independent before the joint layers, so the alignment isn't
trivially satisfied. ``towers`` with weight 0 is the unaligned control.

Soft links (``soft=True``, for detached "new" genes, see graph_obs): after
the towers, each detached node attends over every other node (query from
its own tower embedding, which without edges is its input features, e.g.
ESM-2; keys from the tower embeddings), and the joint layers get one more
message channel: to a detached node from what it attends to, and back.
``link_loss`` trains the attention on training genes' true neighbours.
``prior_mode`` "prior" uses frozen pretrained scores (go.link_prior, from
rl/link_prior.py) instead of the learned q/k; "both" adds them.

Heads read the encoder: one output per reaction from [h_r, h_target, g]
(g = mean and max pooled nodes) and one for STOP from [h_target, g].
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_obs import ENTITY_RELATIONS, EVENT_RELATIONS, NODE_TYPES, RELATIONS, GraphObs




class RelLayer(nn.Module):
    """h' = LayerNorm(h + MLP([h, mean_r1(h), ..., mean_rk(h)]))."""

    def __init__(self, d: int, relations: list[str], extra: bool = False):
        super().__init__()
        self.relations = relations
        self.rel_idx = [RELATIONS.index(r) for r in relations]
        self.extra = extra
        self.mlp = nn.Sequential(nn.Linear(d * (len(relations) + 1 + extra), d), nn.ReLU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, H, go: GraphObs, mask=None, extra=None):
        """Mean over in-neighbours per relation, by gather / scatter over
        ``go``'s edge list (src, dst, rel, weight). ``mask`` [B, E] drops
        edges per batch row; ``extra`` [B, N, d] is one more channel."""
        B, N, d = H.shape
        k = len(self.rel_idx)
        src, dst, rel, w = go.edges_for(self.rel_idx)
        W = w[None, :, None] if mask is None else (w[None] * mask)[..., None]
        M = torch.zeros(B, N * k, d)
        M.index_add_(1, dst * k + rel, H[:, src] * W)
        parts = [H, M.reshape(B, N, k * d)]
        if self.extra:
            parts.append(extra if extra is not None else torch.zeros_like(H))
        return self.norm(H + self.mlp(torch.cat(parts, dim=-1)))


class Encoder(nn.Module):
    def __init__(self, go: GraphObs, d: int = 64, arch: str = "towers", tower_layers: int = 2, joint_layers: int = 4,
                 soft: bool = False, prior_mode: str = "learned"):
        super().__init__()
        self.go, self.arch, self.d, self.soft = go, arch, d, soft
        if prior_mode != "learned" and getattr(go, "link_prior", None) is None:
            raise ValueError("prior_mode needs go.link_prior (rl/link_prior.py)")
        self.prior_mode = prior_mode
        F_in = go.n_features
        if arch == "flat":
            self.inp = nn.Linear(F_in, d)
            self.tower = nn.ModuleList()
            self.joint = nn.ModuleList(RelLayer(d, RELATIONS, soft) for _ in range(tower_layers + joint_layers))
        elif arch == "towers":
            self.inp = nn.ModuleList(nn.Linear(F_in, d) for _ in NODE_TYPES)
            self.tower = nn.ModuleList(RelLayer(d, EVENT_RELATIONS + ENTITY_RELATIONS) for _ in range(tower_layers))
            self.joint = nn.ModuleList(RelLayer(d, RELATIONS, soft) for _ in range(joint_layers))
        else:
            raise ValueError(arch)
        if soft:
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
        self.register_buffer("types", go.types)

    def link_scores(self, T, D, ok):
        """Attention logits [B, Dmax, N] from detached nodes D to all others."""
        B, N, d = T.shape
        S = torch.zeros(B, D.shape[1], N)
        if self.prior_mode in ("learned", "both"):
            qd = self.q(T[torch.arange(B)[:, None], D])                   # [B, Dm, d]
            S = qd @ self.k(T).transpose(1, 2) / d ** 0.5                # [B, Dm, N]
        if self.prior_mode in ("prior", "both"):
            S = S + self.go.link_prior[D]                                # frozen pretrained log scores
        bad = torch.zeros(B, N, dtype=torch.bool)
        bad[torch.arange(B)[:, None].expand_as(D)[ok], D[ok]] = True      # don't attend to detached nodes
        return S.masked_fill(bad[:, None, :], -1e9)

    def forward(self, X: torch.Tensor, si: torch.Tensor | None = None, extra_out: dict | None = None):
        """X [B, N, F] -> (H [B, N, d] after all layers, T [B, N, d] after the towers).
        ``si``: scenario indices, for detached-node edge masks and soft links."""
        go = self.go
        masks = {}
        def mask(layer):
            if si is None:
                return None
            key = tuple(layer.rel_idx)
            if key not in masks:
                masks[key] = go.edge_mask(si, layer.rel_idx)
            return masks[key]
        if self.arch == "flat":
            H = self.inp(X)
        else:
            H = torch.zeros(*X.shape[:2], self.d)
            for t, lin in enumerate(self.inp):
                m = self.types == t
                if m.any():
                    H[:, m] = lin(X[:, m])
        H = F.relu(H)
        for layer in self.tower:
            H = layer(H, go, mask(layer))
        T = H
        A = None
        if self.soft and si is not None:
            D, ok = go.detached(si)
            if ok.any():
                S = self.link_scores(T, D, ok)
                A = torch.softmax(S, -1) * ok[..., None]                 # [B, Dm, N]
                if extra_out is not None:
                    extra_out.update(link_scores=S, D=D, ok=ok)
        for layer in self.joint:
            extra = None
            if A is not None:
                B = H.shape[0]
                HD = H[torch.arange(B)[:, None], D]                       # [B, Dm, d]
                extra = A.transpose(1, 2) @ HD                           # to the attended nodes
                to_d = A @ H                                             # to the detached nodes
                extra = extra.index_put((torch.arange(B)[:, None].expand_as(D)[ok], D[ok]), to_d[ok], accumulate=True)
            H = layer(H, go, mask(layer), extra)
        return H, T


class GraphHeads(nn.Module):
    """Encoder + per-reaction and STOP outputs (Q values or policy logits)
    + a scalar value (for PPO)."""

    def __init__(self, go: GraphObs, d: int = 64, arch: str = "towers", **kw):
        super().__init__()
        self.go = go
        self.enc = Encoder(go, d, arch, **kw)
        self.act = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.stop = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.value = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU(), nn.Linear(d, 1))
        # affordance: will this reaction fire if chosen now? (auxiliary; trained
        # on the agent's own outcomes, used to steer exploration, never to mask)
        self.afford = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.align_proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 3 * d))

    def forward(self, si, ti, fired, return_towers: bool = False, return_all: bool = False):
        X = self.go.features(si, ti, fired)
        ex = {}
        H, T = self.enc(X, si, ex)
        B, n = H.shape[0], self.go.n_react
        g = torch.cat([H.mean(1), H.max(1).values], dim=-1)              # [B, 2d]
        ht = H[torch.arange(B), ti]                                      # [B, d]
        hr = H[:, :n]
        ctx = torch.cat([ht, g], dim=-1)
        z = torch.cat([hr, ctx[:, None].expand(-1, n, -1)], -1)
        out = torch.cat([self.act(z).squeeze(-1), self.stop(ctx)], dim=-1)  # [B, n + 1]
        v = self.value(ctx).squeeze(-1)
        if return_all:
            return {"out": out, "value": v, "towers": T, "afford": self.afford(z).squeeze(-1), **ex}
        return (out, v, T) if return_towers else (out, v)

    def link_loss(self, o: dict) -> torch.Tensor | None:
        """Cross-entropy of each unwired training node's attention against
        its true neighbours (``go.link_ok``: training genes / drugs, whose
        wiring is known; test nodes are never supervised)."""
        if "link_scores" not in o:
            return None
        S, D, ok = o["link_scores"], o["D"], o["ok"]
        go = self.go
        if not hasattr(go, "_nb"):
            go._nb = torch.zeros(go.N, go.N, dtype=torch.bool)
            for i, nb in enumerate(go.links):
                go._nb[i, nb] = True
        use = ok & go.link_ok[D]                                         # [B, Dm]
        if not use.any():
            return None
        nb = go._nb[D[use]] & (S[use] > -1e8)                            # [K, N]
        has = nb.any(-1)
        if not has.any():
            return None
        logp = torch.log_softmax(S[use][has], -1)
        return -torch.logsumexp(logp.masked_fill(~nb[has], -1e9), -1).mean()

    @torch.no_grad()
    def link_accuracy(self, o: dict, nodes=None) -> float:
        """Share of detached nodes (optionally only ``nodes``, graph indices)
        whose top-attended node is a true neighbour."""
        if "link_scores" not in o:
            return float("nan")
        S, D, ok = o["link_scores"], o["D"], o["ok"]
        keep = set(nodes) if nodes is not None else None
        hits = [int(S[b, j].argmax()) in self.go.links[int(D[b, j])] for b, j in ok.nonzero().tolist()
                if keep is None or int(D[b, j]) in keep]
        return float(np.mean(hits)) if hits else float("nan")

    def alignment_loss(self, T: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
        """N-pairs margin loss between projected event-tower reaction
        embeddings and their participants' pooled entity-tower embeddings
        (detached), over the reactions of each state."""
        go = self.go
        e = F.normalize(self.align_proj(T[:, :go.n_react]), dim=-1)     # [B, n, 3d]
        Td = T.detach()
        z = torch.cat([go.role_in @ Td, go.role_out @ Td, go.role_cat @ Td], dim=-1)
        z = F.normalize(z, dim=-1)                                       # [B, n, 3d]
        S = e @ z.transpose(1, 2)                                        # [B, n, n] cos(e_i, z_j)
        pos = S.diagonal(dim1=1, dim2=2)                                 # [B, n]
        viol = F.relu(margin - pos[:, :, None] + S)
        n = S.shape[1]
        off = ~torch.eye(n, dtype=torch.bool)
        return viol[:, off].mean()

    @torch.no_grad()
    def alignment_accuracy(self, T: torch.Tensor) -> float:
        """Share of reactions whose nearest entity-side embedding is their own."""
        go = self.go
        e = F.normalize(self.align_proj(T[:, :go.n_react]), dim=-1)
        z = F.normalize(torch.cat([go.role_in @ T, go.role_out @ T, go.role_cat @ T], dim=-1), dim=-1)
        S = e @ z.transpose(1, 2)
        return (S.argmax(-1) == torch.arange(S.shape[1])).float().mean().item()


__all__ = ["Encoder", "GraphHeads"]
