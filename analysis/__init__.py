"""Measuring the corpus: one script per claim, each writing its own table.

Every number quoted in `paper_files/database.md` and `paper_files/rl.md` comes
from a script here, and each is named in the section it supports, so a claim
can be re-derived rather than taken on trust. The scripts read `data/` and
write to `results/` (tables) and `paper_files/figures/` (figures); both of
those are generated and neither is committed.

Nothing here is imported by the library or by either benchmark -- the
dependency runs one way, from analysis onto `reactome_graphs`, `rl` and `sim`.
A probe may import another probe's loaders (``channel_gof`` reuses
``mechanism_coverage``'s label tables) so that two scripts quoting the same
source cannot disagree about it.

    PYTHONPATH=. python -m analysis.channel_gof
    PYTHONPATH=. python analysis/data_figures.py

``rl_gnn/`` holds the surveys and one-off scripts belonging to the agent runs
rather than to the database write-up.
"""
