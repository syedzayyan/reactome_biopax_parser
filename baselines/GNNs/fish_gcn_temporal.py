"""
fish_gcn_temporal.py — plain (non-relational) GCN trained in a DTDG
snapshot-recurrent fashion for the FISH benchmark.

Same DTDG scaffold as fish_rgcn_temporal.py (temporal_snapshot.py's
cumulative snapshots + SnapshotRecurrentEncoder), but the per-snapshot
spatial layer is a plain GCNConv with edge type ignored entirely
(relational=False) — message passing treats every edge as belonging to one
homogeneous relation. This is a deliberate baseline: the gap between this
model and fish_rgcn_temporal.py's FISHRGCNTemporal directly measures how
much FISH's typed-edge structure (reaction/catalysis/complex_component/
translocation/expression) is worth over generic message passing, at a given
snapshot granularity.

The edge-type classification TASK (head_type) is unaffected by this choice —
it's a decoder-head question, independent of whether the encoder is
relation-aware.

Directed-graph note: GCNConv's default symmetric degree normalisation
(1/sqrt(deg_i) * 1/sqrt(deg_j)) is derived for undirected graphs. It runs
fine on FISH's directed edge_index (PyG computes degree from whatever
edge_index it's given), but is best understood as a directed random-walk-style
approximation, not classical undirected-GCN semantics. add_self_loops=True
(default) guarantees every node — including isolated ones in near-empty
early snapshots — gets at least a self-loop transform, so there's no deg=0
NaN risk.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

from fish_rgcn import FISHData, build_dataset, evaluate, train  # noqa: F401  (re-exported for runners)
from task_heads import build_task_heads
from temporal_snapshot import SnapshotRecurrentEncoder, build_cumulative_snapshots


class FISHGCNTemporal(nn.Module):
    """DTDG/snapshot-recurrent, fully homogeneous GCN with the FISH 3-task decoder."""

    def __init__(
        self,
        data: FISHData,
        hidden: int = 128,
        n_layers: int = 2,
        dropout: float = 0.2,
        order_mode: str = "regression",
        n_order_bins: int = 20,
        n_negatives: int = 5,
        use_compartment: bool = False,
        smart_negatives: bool = False,
        n_snapshots: int = 20,
        snapshot_mode: str = "uniform_width",
    ):
        super().__init__()
        self.order_mode = order_mode
        self.n_order_bins = n_order_bins
        self.n_negatives = n_negatives
        self.use_compartment = use_compartment
        self.smart_negatives = smart_negatives
        self.n_snapshots = n_snapshots
        self.snapshot_mode = snapshot_mode
        self.dropout = dropout

        compartment_extra = data.compartment_dim if use_compartment else 0
        if use_compartment and data.compartment_dim == 0:
            raise ValueError(
                "use_compartment=True but the dataset has no compartment "
                "features (data.compartment_dim == 0). Pass compartment "
                "embeddings to build_dataset."
            )
        self.input_projs = nn.ModuleDict()
        for ti, tensor in data.feats_by_type.items():
            in_dim = tensor.shape[1] + compartment_extra
            self.input_projs[str(ti)] = nn.Linear(in_dim, hidden)

        self._snapshots = build_cumulative_snapshots(
            data.edge_index, data.edge_type, data.edge_time,
            n_snapshots=n_snapshots, mode=snapshot_mode,
        )

        # cached=False must stay explicit: flipping it would silently reuse
        # the FIRST (smallest) snapshot's normalised adjacency for every
        # later, larger snapshot — a correctness bug that wouldn't crash,
        # just quietly train against the wrong graph from snapshot 2 onward.
        self.encoder = SnapshotRecurrentEncoder(
            hidden=hidden,
            n_conv_layers=n_layers,
            conv_factory=lambda: GCNConv(
                hidden, hidden, cached=False, add_self_loops=True, normalize=True,
            ),
            relational=False,
            dropout=dropout,
        )

        self.head_exist, self.head_type, self.head_order = build_task_heads(
            hidden, data.n_edge_types, order_mode, n_order_bins, dropout,
        )

    # ── encoder ──────────────────────────────────────────────────────────────

    def _project_inputs(self, data: FISHData, device) -> torch.Tensor:
        if self.use_compartment:
            compartment = data.compartment_feat.to(device)
        projected_per_type = []
        for ti in range(data.n_node_types):
            tensor = data.feats_by_type[ti].to(device)
            if self.use_compartment:
                type_node_ids = (data.node_type == ti).nonzero(as_tuple=False).squeeze(1)
                order = data.node_intratype_idx[type_node_ids].argsort()
                type_node_ids = type_node_ids[order]
                comp_block = compartment[type_node_ids]
                tensor = torch.cat([tensor, comp_block], dim=1)
            projected_per_type.append(self.input_projs[str(ti)](tensor))

        h = torch.zeros(
            data.n_nodes,
            projected_per_type[0].shape[1] if projected_per_type else 0,
            device=device,
        )
        for ti in range(data.n_node_types):
            mask = (data.node_type == ti)
            if mask.any():
                idx = data.node_intratype_idx[mask]
                h[mask] = projected_per_type[ti][idx]
        return h

    def encode(self, data: FISHData) -> torch.Tensor:
        device = next(self.parameters()).device
        x0 = self._project_inputs(data, device)
        snapshots = [s.to(device) for s in self._snapshots]
        return self.encoder(x0, snapshots)

    # ── heads ────────────────────────────────────────────────────────────────

    def _pair_repr(self, h, src, dst):
        return torch.cat([h[src], h[dst]], dim=-1)

    def existence_logit(self, h, src, dst):
        return self.head_exist(self._pair_repr(h, src, dst)).squeeze(-1)

    def type_logits(self, h, src, dst):
        return self.head_type(self._pair_repr(h, src, dst))

    def order_output(self, h, src, dst):
        return self.head_order(self._pair_repr(h, src, dst))
