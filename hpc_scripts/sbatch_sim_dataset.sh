#!/bin/bash
#SBATCH --job-name=sim_data
#SBATCH --output=logs/sim_data_%A_%a.out
#SBATCH --error=logs/sim_data_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --array=0-15
#
# Phase 1: build the (cascade, perturbation) -> per-reaction state dataset
# (sim/dataset.py). Same cost profile as Phase 0 -- the ``context`` class
# dominates -- plus the cost of writing one compressed .npz per cascade.
#
# Every task writes into the same directory; filenames are the pathway's
# stable id, so the shards cannot collide and no merge step is needed.
#
#   sbatch --array=0-15 hpc_scripts/sbatch_sim_dataset.sh
#
# Shrink the job first if only the cheap classes are wanted:
#   --kinds ko gof inhibit agonise     (~10 min on one core, no array needed)

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs data/sim/full

N_TASKS=${SLURM_ARRAY_TASK_COUNT:-16}
TASK=${SLURM_ARRAY_TASK_ID:-0}

export PYTHONPATH=.
uv run --no-sync python -m sim.dataset \
    --kinds ko gof inhibit agonise context \
    --shard "$TASK" --n-shards "$N_TASKS" \
    --out data/sim/full
