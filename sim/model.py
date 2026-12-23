"""Phase 2/3: a relational GCN over a cascade, fixed-depth or iterated.

The network is deliberately plain -- per-relation linear maps, mean
aggregation over in-neighbours, residual connections, a four-way head on the
reaction nodes. No attention, no gating, no logic-specific inductive bias.
The point is to find out what generic relational message passing can and
cannot recover of the propagator, so building the answer into the
architecture would waste the experiment.

Two things it is expected to struggle with, written down before running:

**AND versus OR.** Mean aggregation cannot distinguish "every component
required" from "any member suffices". That distinction is exactly what the
corpus preserves and what flattening would destroy. Per-relation weights give
the model a chance -- ``component`` edges are AND, ``member`` edges are OR,
and they get different matrices -- which a single shared matrix, as in a
plain GCN, does not. So the relational form is not a naming variant here; it
is the thing that makes the logic representable at all.

**Depth.** Propagation is a transitive closure: on TCR a target sits 36
reactions deep. ``L`` layers see ``L`` hops, so a fixed-depth network is
structurally unable to carry a block from a leaf to a deep sink, and
stacking enough layers oversmooths. ``mode="recurrent"`` applies one shared
layer ``n_steps`` times instead -- weight-tied, so depth costs no parameters,
which is the natural shape for a fixpoint computation. The gap between the
two modes at matched parameter count is the Phase 3 result.

    enc = RGCN(n_features, n_relations, hidden=128, n_layers=2)            # fixed
    enc = RGCN(n_features, n_relations, hidden=128, n_steps=8, mode="recurrent")
    logits = enc(x, edge_index, edge_rel, n_react)        # [B, n_react, 4]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("fixed", "recurrent")
N_STATES = 4


class RelLayer(nn.Module):
    """One relational message-passing step: mean over in-neighbours per relation.

    ``W_self`` keeps a node's own state, so a layer can act as identity and a
    deep stack does not have to relearn it. Degree normalisation is per
    (node, relation): a reaction with eight inputs and one catalyst should not
    drown out the catalyst, which is the participant most likely to decide
    whether it fires.
    """

    def __init__(self, in_dim: int, out_dim: int, n_relations: int, dropout: float = 0.1):
        super().__init__()
        self.n_relations = n_relations
        self.rel = nn.Parameter(torch.empty(n_relations, in_dim, out_dim))
        nn.init.xavier_uniform_(self.rel)
        self.self_loop = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_rel: torch.Tensor) -> torch.Tensor:
        """``x`` [B, N, in_dim] -> [B, N, out_dim]; the graph is shared by the batch."""
        B, N, _ = x.shape
        src, dst = edge_index[0], edge_index[1]
        out = x.new_zeros(B, N, self.rel.shape[-1])
        for r in range(self.n_relations):
            sel = edge_rel == r
            if not bool(sel.any()):
                continue
            s, d = src[sel], dst[sel]
            msg = x[:, s] @ self.rel[r]                       # [B, E_r, out_dim]
            agg = x.new_zeros(B, N, self.rel.shape[-1]).index_add_(1, d, msg)
            deg = x.new_zeros(B, N, 1).index_add_(1, d, x.new_ones(B, d.numel(), 1))
            out = out + agg / deg.clamp(min=1.0)              # mean within the relation
        return self.norm(self.dropout(F.relu(out + self.self_loop(x))))


class RGCN(nn.Module):
    """Relational GCN with a four-way per-reaction head.

    ``mode="fixed"``: ``n_layers`` independent layers.
    ``mode="recurrent"``: one shared layer applied ``n_steps`` times, so depth
    is free in parameters -- the form a fixpoint computation wants.

    Reaction nodes are the first ``n_react`` rows of every graph, as
    ``dataset.build_cascade`` lays them out.
    """

    def __init__(self, in_dim: int, n_relations: int, hidden: int = 128, n_layers: int = 2,
                 n_steps: int = 8, mode: str = "fixed", dropout: float = 0.1):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.mode, self.n_steps = mode, n_steps
        self.inp = nn.Linear(in_dim, hidden)
        if mode == "fixed":
            self.layers = nn.ModuleList(
                [RelLayer(hidden, hidden, n_relations, dropout) for _ in range(n_layers)])
        else:
            self.layers = nn.ModuleList([RelLayer(hidden, hidden, n_relations, dropout)])
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, N_STATES))

    @property
    def depth(self) -> int:
        """Hops of message passing, which is what the two modes trade off."""
        return self.n_steps if self.mode == "recurrent" else len(self.layers)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_rel: torch.Tensor,
                n_react: int) -> torch.Tensor:
        h = self.inp(x)
        if self.mode == "fixed":
            for layer in self.layers:
                h = h + layer(h, edge_index, edge_rel)
        else:
            layer = self.layers[0]
            for _ in range(self.n_steps):
                h = h + layer(h, edge_index, edge_rel)
        return self.head(h[:, :n_react])


def n_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


__all__ = ["MODES", "N_STATES", "RGCN", "RelLayer", "n_parameters"]
