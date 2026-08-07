"""
task_heads.py — the 3-task decoder head block (existence / type / order),
factored out so it isn't hand-copied across fish_rgcn_temporal.py,
fish_gcn_temporal.py, fish_gat_temporal.py, fish_gcn_flat.py, and
fish_gat_flat.py. Deliberately NOT added to fish_rgcn.py itself (that file
stays untouched) — this is a new, independent module only the 5 new
baselines import.

Structure is identical to FISHRGCN's head_exist/head_type/head_order in
fish_rgcn.py, so the architecture-agnostic helpers there (train(),
evaluate(), and in particular _hits_at_k(), which calls
``model.head_exist(pair)`` DIRECTLY, bypassing existence_logit) work
unmodified against any model built from this module. Callers must assign
the three returned modules straight to self.head_exist / self.head_type /
self.head_order (not wrapped in another module) to preserve that exact
calling contract.
"""

from __future__ import annotations

import torch.nn as nn


def build_task_heads(
    hidden: int,
    n_edge_types: int,
    order_mode: str,
    n_order_bins: int,
    dropout: float,
) -> tuple[nn.Sequential, nn.Sequential, nn.Sequential]:
    """
    Returns (head_exist, head_type, head_order). Each head consumes
    concat(h_u, h_v) of shape (..., 2 * hidden):

      head_exist : Linear(2h, h) -> ReLU -> Dropout -> Linear(h, 1)
                   binary existence logit.
      head_type  : Linear(2h, h) -> ReLU -> Dropout -> Linear(h, n_edge_types)
                   k-way edge-type classification logits.
      head_order : Linear(2h, h) -> ReLU -> Dropout -> Linear(h, out_dim)
                   out_dim = 1 for order_mode='regression' (MSE target),
                   out_dim = n_order_bins - 1 for 'corn'/'coral' (ordinal
                   binary outputs, per the CORN/CORAL formulation).
    """
    head_in = 2 * hidden
    head_exist = nn.Sequential(
        nn.Linear(head_in, hidden), nn.ReLU(),
        nn.Dropout(dropout), nn.Linear(hidden, 1),
    )
    head_type = nn.Sequential(
        nn.Linear(head_in, hidden), nn.ReLU(),
        nn.Dropout(dropout), nn.Linear(hidden, n_edge_types),
    )
    if order_mode == "regression":
        order_out_dim = 1
    elif order_mode in ("corn", "coral"):
        order_out_dim = n_order_bins - 1
    else:
        raise ValueError(
            f"order_mode must be 'regression', 'corn', or 'coral', not {order_mode!r}"
        )
    head_order = nn.Sequential(
        nn.Linear(head_in, hidden), nn.ReLU(),
        nn.Dropout(dropout), nn.Linear(hidden, order_out_dim),
    )
    return head_exist, head_type, head_order
