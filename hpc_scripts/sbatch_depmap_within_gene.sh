#!/bin/bash
#SBATCH --job-name=within_gene
#SBATCH --output=logs/within_gene_%A_%a.out
#SBATCH --error=logs/within_gene_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-11
#
# The within-gene cell-context test over all 713 HPA x DepMap lines
# (analysis/depmap_within_gene.py). A line costs ~90 s single-threaded, so the
# full set is ~18 h in one process -- hence the array: each task takes a
# contiguous slice of the line list and writes its own CSV, and the slices are
# merged afterwards.
#
#   sbatch --array=0-11 hpc_scripts/sbatch_depmap_within_gene.sh
#
# 12 tasks x ~60 lines x 90 s = ~1.5 h per task.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results/within_gene

N_TASKS=${SLURM_ARRAY_TASK_COUNT:-12}
TASK=${SLURM_ARRAY_TASK_ID:-0}

export PYTHONPATH=.
uv run --no-sync python -m analysis.depmap_within_gene \
    --shard "$TASK" --n-shards "$N_TASKS" \
    --out "results/within_gene/shard_${TASK}.csv"

# When every task has finished:
#   PYTHONPATH=. uv run python -m analysis.depmap_within_gene --merge results/within_gene
