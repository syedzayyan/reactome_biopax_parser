#!/bin/bash
#SBATCH --job-name=sim_feas
#SBATCH --output=logs/sim_feas_%A_%a.out
#SBATCH --error=logs/sim_feas_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --array=0-15
#
# Phase 0: the baselines a learned propagator has to beat (sim/feasibility.py).
#
# The four cheap classes (ko / gof / inhibit / agonise) run in ~10 min on one
# core and do not need this script. The expensive axis is ``context``: a large
# cascade has ~1,200 distinct absent-protein patterns over the 1,206 HPA lines
# and each costs ~1.2 ms per reaction, so Transcriptional Regulation by TP53
# (229 reactions) alone is ~340 s. The cost is heavy-tailed in cascade size,
# which is why this shards by cascade rather than splitting evenly by time.
#
#   sbatch --array=0-15 hpc_scripts/sbatch_sim_feasibility.sh
#
# 16 tasks over 593 cascades; the slowest task holds the largest cascades, so
# size the wall clock off that rather than off the mean.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results/sim_feasibility

N_TASKS=${SLURM_ARRAY_TASK_COUNT:-16}
TASK=${SLURM_ARRAY_TASK_ID:-0}

export PYTHONPATH=.
uv run --no-sync python -m sim.feasibility \
    --kinds ko gof inhibit agonise context \
    --shard "$TASK" --n-shards "$N_TASKS" \
    --out "results/sim_feasibility/shard_${TASK}.csv"
# When every task has finished:
#   PYTHONPATH=. uv run --no-sync python -m sim.feasibility --merge results/sim_feasibility
