"""
fish_gat_flat.py — plain (non-relational) GAT trained flattened/whole-graph
for the FISH benchmark. Same regime as fish_gcn_flat.py, with GATConv in
place of GCNConv (see fish_gat_temporal.py's docstring for the
dropout=0.0/heads=4/concat=False rationale, mirrored from FISHRGCN's RGAT
settings in fish_rgcn.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from fish_rgcn import FISHData, build_dataset, evaluate, train  # noqa: F401  (re-exported for runners)
from task_heads import build_task_heads


class FISHGATFlat(nn.Module):
    """Flattened (whole-graph), fully homogeneous GAT with the FISH 3-task decoder."""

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
        gat_heads: int = 4,
    ):
        super().__init__()
        self.order_mode = order_mode
        self.n_order_bins = n_order_bins
        self.n_negatives = n_negatives
        self.use_compartment = use_compartment
        self.smart_negatives = smart_negatives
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

        effective_heads = max(gat_heads, 4)
        self.convs = nn.ModuleList([
            GATConv(hidden, hidden, heads=effective_heads, concat=False,
                    add_self_loops=True, dropout=0.0)
            for _ in range(n_layers)
        ])

        self.head_exist, self.head_type, self.head_order = build_task_heads(
            hidden, data.n_edge_types, order_mode, n_order_bins, dropout,
        )

    # ── encoder ──────────────────────────────────────────────────────────────

    def encode(self, data: FISHData) -> torch.Tensor:
        """Returns node embeddings of shape (N, hidden)."""
        device = next(self.parameters()).device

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

        edge_index = data.edge_index.to(device)  # note: no edge_type used
        for conv in self.convs:
            h = conv(h, edge_index)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    # ── heads ────────────────────────────────────────────────────────────────

    def _pair_repr(self, h, src, dst):
        return torch.cat([h[src], h[dst]], dim=-1)

    def existence_logit(self, h, src, dst):
        return self.head_exist(self._pair_repr(h, src, dst)).squeeze(-1)

    def type_logits(self, h, src, dst):
        return self.head_type(self._pair_repr(h, src, dst))

    def order_output(self, h, src, dst):
        return self.head_order(self._pair_repr(h, src, dst))
