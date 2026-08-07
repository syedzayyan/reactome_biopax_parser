"""
fish_rgcn_temporal.py — RGCN trained in a DTDG (discrete-time dynamic graph)
snapshot-recurrent fashion for the FISH benchmark, as opposed to the
flattened whole-graph fish_rgcn.py.

Encoder: per-type input projection (identical to FISHRGCN) -> cumulative
snapshot sequence (temporal_snapshot.build_cumulative_snapshots) -> a
GRU-over-snapshots recurrent encoder (temporal_snapshot.SnapshotRecurrentEncoder)
using RGCNConv as the per-snapshot spatial layer (relation-aware: each of
the FISH edge types gets its own message-passing weight matrix, same as
FISHRGCN).

Decoder: identical 3-task heads to FISHRGCN (task_heads.build_task_heads).

Because encode(self, data) keeps the exact same signature as
FISHRGCN.encode(data), and this model exposes the same order_mode /
n_order_bins / n_negatives / smart_negatives attributes plus a plain
self.head_exist, the unmodified train()/evaluate() imported from
fish_rgcn.py work against this model with zero changes — temporal
recurrence is a pure encoder-side upgrade.

Directed-graph note: unlike GCNConv/GATConv (see fish_gcn_temporal.py /
fish_gat_temporal.py), RGCNConv has no symmetric-degree normalisation term
(root-weight + per-relation weight only), so it doesn't inherit the
undirected-graph approximation those two carry.

Usage
-----
    from fish_rgcn_temporal import FISHRGCNTemporal
    from fish_rgcn import build_dataset, train, evaluate

    data = build_dataset(G, order_mode="regression")
    model = FISHRGCNTemporal(data, hidden=128, n_layers=2, n_snapshots=20)
    train(model, data, epochs=200, lr=1e-3)
    metrics = evaluate(model, data)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv

from fish_rgcn import FISHData, build_dataset, evaluate, train  # noqa: F401  (re-exported for runners)
from task_heads import build_task_heads
from temporal_snapshot import SnapshotRecurrentEncoder, build_cumulative_snapshots


class FISHRGCNTemporal(nn.Module):
    """DTDG/snapshot-recurrent RGCN with the same 3-task decoder as FISHRGCN."""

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

        # Per-type input projections — identical to FISHRGCN's.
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

        # Cumulative snapshots depend only on the (static) training graph, so
        # build them once here as CPU tensors; encode() moves them to device.
        self._snapshots = build_cumulative_snapshots(
            data.edge_index, data.edge_type, data.edge_time,
            n_snapshots=n_snapshots, mode=snapshot_mode,
        )

        self.encoder = SnapshotRecurrentEncoder(
            hidden=hidden,
            n_conv_layers=n_layers,
            conv_factory=lambda: RGCNConv(hidden, hidden, num_relations=data.n_edge_types),
            relational=True,
            dropout=dropout,
        )

        self.head_exist, self.head_type, self.head_order = build_task_heads(
            hidden, data.n_edge_types, order_mode, n_order_bins, dropout,
        )

    # ── encoder ──────────────────────────────────────────────────────────────

    def _project_inputs(self, data: FISHData, device) -> torch.Tensor:
        """Per-node-type input projection, optionally concatenating the
        per-node compartment embedding first — identical to FISHRGCN's
        projection step (fish_rgcn.py FISHRGCN.encode)."""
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
        """Returns node embeddings of shape (N, hidden)."""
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
