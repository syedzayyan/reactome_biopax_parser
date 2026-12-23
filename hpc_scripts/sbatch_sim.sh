#!/bin/bash
#SBATCH --job-name=sim
#SBATCH --output=logs/sim_%x_%A_%a.out
#SBATCH --error=logs/sim_%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#
# The whole learned-propagator pipeline (sim/), submitted with one command.
#
#   bash hpc_scripts/sbatch_sim.sh
#
# Run it directly, not through sbatch: it submits the three arrays itself with
# the right sizes and dependencies, then exits. SLURM re-runs this same file as
# each array task, which is how one file is both the submitter and the worker --
# $SLURM_ARRAY_TASK_ID is set in a task and empty in the submitter.
#
#   dataset      16 tasks   Phase 1, (cascade, perturbation) -> labels
#   feasibility  16 tasks   Phase 0, the baselines; independent of dataset
#   train        63 tasks   Phases 2/3, after dataset succeeds
#
# dataset and feasibility go at once (both only read data/); train waits on
# dataset with --dependency=afterok, so a failed dataset array cancels it
# rather than training on a half-written one.
#
# One stage alone, or a smoke test before committing the queue:
#   bash hpc_scripts/sbatch_sim.sh dataset
#   sbatch --array=0-0 hpc_scripts/sbatch_sim.sh train
#
# THE ENVIRONMENT -- you do not have to build it yourself. The submitter runs
# `uv sync --extra gnn` first if .venv is missing or has no torch, and it runs
# on the submit host, which is where there is network and where a 2 GB torch
# download belongs. SKIP_SYNC=1 to leave it alone.
#
# It has to happen before the tasks because every stage runs `uv run
# --no-sync`, which does NOT create or update an environment: with no .venv a
# task runs against a bare interpreter and fails on `import networkx`.
# Dropping --no-sync would also work -- concurrent `uv run` is safe, uv locks
# the environment -- but it would have each task reach for the network from a
# compute node, and wait on the one unlucky task building torch while the
# walltime clock runs. Once, up front, is better.
#
# dataset and feasibility need only the base dependencies (networkx, numpy,
# pandas, openpyxl); train needs torch. torch-geometric is NOT needed -- the
# relational layer in sim/model.py is hand-rolled over index_add_.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

N_SHARDS=16
N_TRAIN=63
KINDS=${KINDS:-"ko gof inhibit agonise context"}
EPOCHS=${EPOCHS:-30}
DATA=${DATA:-data/sim/full}

# ---------------------------------------------------------------- submitter
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    want=${1:-all}
    mkdir -p logs
    self="hpc_scripts/sbatch_sim.sh"

    # Build the environment here, on the submit host, before any task needs it.
    if [ "${SKIP_SYNC:-0}" != "1" ]; then
        if [ ! -d .venv ]; then
            echo "no .venv -- building it (uv sync --extra gnn); the tasks run --no-sync and cannot"
            uv sync --extra gnn
        elif ! uv run --no-sync python -c "import torch" >/dev/null 2>&1; then
            echo ".venv has no torch, which the train stage needs -- uv sync --extra gnn"
            uv sync --extra gnn
        fi
    fi
    submit() {                                   # submit <stage> <array> [dep]
        local stage=$1 array=$2 dep=${3:-}
        local args=(--job-name "sim_$stage" --array "$array" --export ALL)
        [ -n "$dep" ] && args+=(--dependency "afterok:$dep")
        # Settings go as arguments after the script name, which sbatch forwards
        # verbatim. They must NOT go through --export: SLURM splits that on
        # commas, so a multi-word KINDS arrives as KINDS=ko plus stray names.
        sbatch --parsable "${args[@]}" "$self" "$stage" "$KINDS" "$EPOCHS" "$DATA"
    }

    case "$want" in
        dataset)     submit dataset "0-$((N_SHARDS - 1))" ;;
        feasibility) submit feasibility "0-$((N_SHARDS - 1))" ;;
        train)       submit train "0-$((N_TRAIN - 1))" ;;
        all)
            data_id=$(submit dataset "0-$((N_SHARDS - 1))")
            feas_id=$(submit feasibility "0-$((N_SHARDS - 1))")
            train_id=$(submit train "0-$((N_TRAIN - 1))" "$data_id")
            cat <<EOF
submitted
  dataset      $data_id   ($N_SHARDS tasks)
  feasibility  $feas_id   ($N_SHARDS tasks)
  train        $train_id   ($N_TRAIN tasks, after dataset)

when they finish:
  PYTHONPATH=. uv run --no-sync python -m sim.feasibility --merge results/sim_feasibility
  PYTHONPATH=. uv run --no-sync python -m sim.train --summarise results/sim
EOF
            ;;
        *) echo "usage: bash $self [all|dataset|feasibility|train]" >&2; exit 2 ;;
    esac
    exit 0
fi

# -------------------------------------------------------------------- worker
TASK=${SLURM_ARRAY_TASK_ID}
STAGE=${1:?no stage argument -- submit with: bash hpc_scripts/sbatch_sim.sh}
KINDS=${2:-$KINDS}
EPOCHS=${3:-$EPOCHS}
DATA=${4:-$DATA}
export PYTHONPATH=.

if [ ! -d .venv ]; then
    echo "no .venv -- 'uv run --no-sync' will not create one. Run 'uv sync --extra gnn'" >&2
    exit 1
fi

echo "stage=$STAGE task=$TASK of ${SLURM_ARRAY_TASK_COUNT:-?}"

case "$STAGE" in
dataset)
    mkdir -p "$DATA"
    # Each task writes one .npz per cascade, named by the pathway's stable id,
    # so shards cannot collide and nothing has to be merged afterwards.
    uv run --no-sync python -m sim.dataset \
        --kinds $KINDS \
        --shard "$TASK" --n-shards "${SLURM_ARRAY_TASK_COUNT:-$N_SHARDS}" \
        --out "$DATA"
    ;;

feasibility)
    mkdir -p results/sim_feasibility
    uv run --no-sync python -m sim.feasibility \
        --kinds $KINDS \
        --shard "$TASK" --n-shards "${SLURM_ARRAY_TASK_COUNT:-$N_SHARDS}" \
        --out "results/sim_feasibility/shard_${TASK}.csv"
    ;;

train)
    mkdir -p results/sim
    # 7 architectures x 3 splits x 3 seeds. Depth is compared at matched hops:
    # a fixed stack sees as many hops as it has layers, while the weight-tied
    # recurrent form buys depth for no extra parameters, which is the shape a
    # fixpoint computation wants. The parameter counts differ by design.
    ARCHS=(fixed:2 fixed:4 fixed:8 recurrent:2 recurrent:4 recurrent:8 recurrent:16)
    SPLITS=(cascade gene target)
    SEEDS=(0 1 2)
    n_seed=${#SEEDS[@]}
    n_split=${#SPLITS[@]}

    seed=${SEEDS[$(( TASK % n_seed ))]}
    split=${SPLITS[$(( (TASK / n_seed) % n_split ))]}
    arch=${ARCHS[$(( TASK / (n_seed * n_split) ))]}
    mode=${arch%%:*}
    depth=${arch##*:}

    if [ "$mode" = "recurrent" ]; then
        depth_args=(--mode recurrent --n-steps "$depth")
    else
        depth_args=(--mode fixed --n-layers "$depth")
    fi

    name="${mode}${depth}_${split}_s${seed}"
    echo "  -> $name"
    uv run --no-sync python -m sim.train \
        --data "$DATA" --split "$split" "${depth_args[@]}" \
        --epochs "$EPOCHS" --seed "$seed" \
        --out "results/sim/${name}.json"
    ;;

*)
    echo "unknown STAGE: $STAGE" >&2
    exit 2
    ;;
esac
