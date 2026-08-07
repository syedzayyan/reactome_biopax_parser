"""
temporal_snapshot.py — shared DTDG (discrete-time dynamic graph) machinery:
cumulative snapshot construction + a generic GRU-over-snapshots recurrent
encoder, parametrized by a pluggable per-snapshot conv-layer factory.

Used by fish_rgcn_temporal.py, fish_gcn_temporal.py, fish_gat_temporal.py to
turn a single flattened training graph into a sequence of growing snapshots,
mirroring the DTDG (T-GCN/GCLSTM-style) evaluation in arXiv 2510.07586
Table 6, which shows that snapshot granularity is itself a major factor for
these models. FISH's `time` field is an integer pathway-step rank rather
than wall-clock time, so "granularity" here means steps-per-snapshot bin
width — the direct analogue of that paper's hourly/daily/weekly comparison.

Snapshots are CUMULATIVE: snapshot t's edge set is every training edge with
`time <= boundary_t`, so the graph only grows across the sequence (never
shrinks). The final snapshot's boundary always equals the maximum training
edge time, so it is identical to the full training graph used by the
"flattened" baselines (fish_rgcn.py / fish_gcn_flat.py / fish_gat_flat.py) —
a free parity check between the two training regimes.

Not used by the *_flat.py models, which run a single whole-graph pass.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── snapshot boundaries ─────────────────────────────────────────────────────


def compute_snapshot_boundaries(
    edge_time: np.ndarray,
    n_snapshots: int,
    mode: str = "uniform_width",
) -> np.ndarray:
    """
    Return up to ``n_snapshots`` ascending cumulative cutoff times.

    mode='uniform_width' (default): equal-width bins over the raw step-time
        axis (``np.linspace``) — the FISH analogue of TGM's equal *wall-clock*
        width granularities (hourly/daily/weekly), since `time` is already an
        integer step-rank, not wall-clock time.
    mode='quantile': equal-*count* bins (``np.quantile`` over unique times) —
        offered as an ablation, not the default, since it breaks the
        "granularity = step-width" analogy.

    The final boundary is always exactly ``edge_time.max()`` so the last
    snapshot equals the full training graph. If the requested granularity
    exceeds the number of distinct edge times, boundaries are deduplicated
    and ``n_snapshots`` degrades gracefully (with a warning) rather than
    erroring or producing empty bins.
    """
    if n_snapshots < 1:
        raise ValueError(f"n_snapshots must be >= 1, got {n_snapshots}")
    unique_times = np.unique(edge_time)
    if unique_times.size == 0:
        raise ValueError("edge_time is empty — cannot build snapshots.")

    t_min, t_max = float(unique_times.min()), float(unique_times.max())
    if mode == "uniform_width":
        if t_max == t_min:
            boundaries = np.array([t_max], dtype=np.float64)
        else:
            boundaries = np.linspace(t_min, t_max, n_snapshots + 1)[1:]
    elif mode == "quantile":
        qs = np.linspace(0.0, 1.0, n_snapshots + 1)[1:]
        boundaries = np.quantile(unique_times, qs)
    else:
        raise ValueError(f"mode must be 'uniform_width' or 'quantile', got {mode!r}")

    boundaries = np.unique(boundaries.astype(np.float64))
    boundaries[-1] = t_max  # exact parity with the full training graph
    if boundaries.size < n_snapshots:
        warnings.warn(
            f"Requested n_snapshots={n_snapshots} but only {boundaries.size} "
            f"distinct boundaries are reachable given {unique_times.size} "
            f"unique edge times; using {boundaries.size} snapshots instead.",
            stacklevel=2,
        )
    return boundaries


# ── snapshot construction ───────────────────────────────────────────────────


@dataclass
class SnapshotSpec:
    """One cumulative snapshot's edge set, plus bookkeeping."""

    edge_index: torch.Tensor  # (2, e_t) long
    edge_type: torch.Tensor   # (e_t,) long — unused (but present) for non-relational convs
    boundary: float           # cumulative cutoff time for this snapshot
    n_edges: int              # e_t, for logging/diagnostics

    def to(self, device) -> "SnapshotSpec":
        return SnapshotSpec(
            edge_index=self.edge_index.to(device),
            edge_type=self.edge_type.to(device),
            boundary=self.boundary,
            n_edges=self.n_edges,
        )


def build_cumulative_snapshots(
    edge_index: torch.Tensor,
    edge_type: torch.Tensor,
    edge_time: torch.Tensor,
    n_snapshots: int,
    mode: str = "uniform_width",
) -> list[SnapshotSpec]:
    """
    Pure function over tensors (not FISHData), so it's independently
    testable and reusable by all 3 temporal models. Snapshot t's edge set is
    every edge with ``edge_time <= boundaries[t]`` (cumulative, growing).

    Isolated / zero-in-degree nodes in early, near-empty snapshots are not
    handled here — they fall out naturally at the conv layer: RGCNConv has a
    root-weight term, and GCNConv/GATConv default to add_self_loops=True, so
    every node gets at least a self-loop transform regardless of how sparse
    a given snapshot is.

    Note on granularity vs. distinct edge sets: ``compute_snapshot_boundaries``
    only guards against duplicate *boundary values*. Because `time` is an
    integer step rank, ``mode='uniform_width'`` boundaries are spaced evenly
    over the continuous [min, max] range and are almost always numerically
    distinct even when several of them fall between the same two consecutive
    integer step values — in that case the resulting snapshots have identical
    edge sets (same `n_edges`) despite having different nominal boundaries.
    This is checked here (not in compute_snapshot_boundaries) since it
    depends on the actual edge counts, not just the boundary array.
    """
    edge_time_np = edge_time.detach().cpu().numpy().astype(np.float64)
    boundaries = compute_snapshot_boundaries(edge_time_np, n_snapshots, mode)

    snapshots: list[SnapshotSpec] = []
    for b in boundaries:
        mask = torch.from_numpy(edge_time_np <= b)
        snapshots.append(
            SnapshotSpec(
                edge_index=edge_index[:, mask].clone(),
                edge_type=edge_type[mask].clone(),
                boundary=float(b),
                n_edges=int(mask.sum().item()),
            )
        )

    distinct_edge_counts = len({s.n_edges for s in snapshots})
    if distinct_edge_counts < len(snapshots):
        warnings.warn(
            f"n_snapshots={len(snapshots)} was requested, but only "
            f"{distinct_edge_counts} snapshots have distinct edge sets given "
            f"{np.unique(edge_time_np).size} unique edge times in the data — "
            f"several nominal snapshots are duplicates of their neighbours. "
            f"Consider a smaller --n-snapshots for this pathway, or "
            f"snapshot_mode='quantile' for equal-count (rather than "
            f"equal-width) bins.",
            stacklevel=2,
        )
    return snapshots


# ── snapshot-recurrent encoder ──────────────────────────────────────────────


class SnapshotRecurrentEncoder(nn.Module):
    """
    Generic "spatial conv per snapshot -> GRUCell across snapshots" wrapper
    (T-GCN-style). Conv weights are SHARED across all snapshots, so parameter
    count is independent of n_snapshots — important because n_snapshots is
    swept as a hyperparameter and must not change model capacity.

    Parameters
    ----------
    hidden : int
        Node embedding dimension (input and output).
    n_conv_layers : int
        Number of conv layers applied per snapshot (a small spatial encoder).
    conv_factory : Callable[[], nn.Module]
        Builds one conv layer, e.g. ``lambda: GCNConv(hidden, hidden)`` or
        ``lambda: RGCNConv(hidden, hidden, num_relations=n_edge_types)``.
        Called ``n_conv_layers`` times to build independent (non-tied)
        layers, mirroring FISHRGCN's per-layer conv stack.
    relational : bool
        If True, each conv call passes ``edge_type`` (for RGCNConv-style
        relation-aware convs). If False, only ``edge_index`` is passed
        (plain GCNConv/GATConv — fully homogeneous message passing).
    dropout : float
        Applied after each conv layer's ReLU, matching FISHRGCN's encoder.
    """

    def __init__(
        self,
        hidden: int,
        n_conv_layers: int,
        conv_factory: Callable[[], nn.Module],
        relational: bool,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.convs = nn.ModuleList([conv_factory() for _ in range(n_conv_layers)])
        self.cell = nn.GRUCell(hidden, hidden)
        self.relational = relational
        self.dropout = dropout

    def forward(
        self,
        x0: torch.Tensor,
        snapshots: list[SnapshotSpec],
    ) -> torch.Tensor:
        """
        x0 : (N, hidden) static per-node input projection (identical at
            every snapshot — only the edge set changes).
        snapshots : list of SnapshotSpec, already moved to x0.device by the
            caller (see each model's encode()).

        Returns the final-snapshot node embedding, (N, hidden). The GRU
        hidden state is explicitly zero-initialised (rather than relying on
        GRUCell's implicit hx=None default) for device/dtype clarity.
        """
        h_state = torch.zeros_like(x0)
        for snap in snapshots:
            z = x0
            for conv in self.convs:
                if self.relational:
                    z = conv(z, snap.edge_index, snap.edge_type)
                else:
                    z = conv(z, snap.edge_index)
                z = F.relu(z)
                z = F.dropout(z, p=self.dropout, training=self.training)
            h_state = self.cell(z, h_state)
        return h_state
