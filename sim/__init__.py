"""Learning the propagator: can a GNN simulate a pathway instead of solving it?

The boolean propagator (``reactome_graphs.propagate``) answers "gene X is
broken / drugged / agonised, what happens downstream" by walking the cascade
in step order. This package asks whether a graph network can learn that map
from data, which is the step towards the quantities the boolean form cannot
hold (graded occupancy, partial agonism, rates).

    feasibility   Phase 0 -- the trivial baselines, measured before any model
    dataset       Phase 1 -- (cascade, scenario) -> per-reaction state labels
    model         Phase 2/3 -- relational GCN, fixed-depth and recurrent
    train         training and evaluation over the splits in ``dataset``

The corpus side is not here: the perturbation classes are
``reactome_graphs.scenarios``, the node and edge vocabulary is
``reactome_graphs.features``, and the pickles are loaded through
``reactome_graphs.corpus``. This package holds only what belongs to the
benchmark -- how examples are assembled into splits, the network, and the
metrics.

The experiment is only meaningful through its splits. Fitting ``scenario()``
on cascades the model has already seen is circular -- it rediscovers the
simulator it was fitted to, as the round-1 rule bandit did at F1 1.0. What is
not circular is generalisation to held-out cascades and held-out genes, where
the logic was never observed.
"""
