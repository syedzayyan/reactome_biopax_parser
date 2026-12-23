#!/bin/bash
#SBATCH --job-name=sim_train
#SBATCH --output=logs/sim_train_%A_%a.out
#SBATCH --error=logs/sim_train_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-62
#
# Phases 2 and 3: the relational GCN, and the depth ablation that is the
# actual result (sim/train.py).
#
# Phase 2 asks whether generic relational message passing recovers any of the
# propagator at all, against the Phase-0 baseline of echoing the wild-type
# state. Phase 3 asks whether it needs recurrence to do it: propagation is a
# transitive closure tens of reactions deep, so a fixed-depth network sees
# only as many hops as it has layers, while the weight-tied recurrent form
# buys depth for no extra parameters. The comparison is at matched depth, and
# the parameter counts differ by design -- that is the point being made.
#
#   sbatch --array=0-62 hpc_scripts/sbatch_sim_train.sh
#
# 7 architectures x 3 splits x 3 seeds = 63 tasks, one per array index.
# Run Phase 1 first; this reads data/sim/full and writes one JSON per run.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs results/sim

DATA=${DATA:-data/sim/full}
EPOCHS=${EPOCHS:-30}

# architecture, as "<mode>:<depth>"
ARCHS=(fixed:2 fixed:4 fixed:8 recurrent:2 recurrent:4 recurrent:8 recurrent:16)
SPLITS=(cascade gene target)
SEEDS=(0 1 2)

TASK=${SLURM_ARRAY_TASK_ID:-0}
N_SEED=${#SEEDS[@]}
N_SPLIT=${#SPLITS[@]}

seed=${SEEDS[$(( TASK % N_SEED ))]}
split=${SPLITS[$(( (TASK / N_SEED) % N_SPLIT ))]}
arch=${ARCHS[$(( TASK / (N_SEED * N_SPLIT) ))]}
mode=${arch%%:*}
depth=${arch##*:}

if [ "$mode" = "recurrent" ]; then
    DEPTH_ARGS=(--mode recurrent --n-steps "$depth")
else
    DEPTH_ARGS=(--mode fixed --n-layers "$depth")
fi

name="${mode}${depth}_${split}_s${seed}"
echo "task $TASK -> $name"

export PYTHONPATH=.
uv run --no-sync python -m sim.train \
    --data "$DATA" \
    --split "$split" \
    "${DEPTH_ARGS[@]}" \
    --epochs "$EPOCHS" \
    --seed "$seed" \
    --out "results/sim/${name}.json"
