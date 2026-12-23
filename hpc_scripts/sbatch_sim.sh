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
#
# THE CORPUS -- data/ is not in git, so a fresh clone has none of it and the
# first task dies with "data/cascades/cascades.pkl not found". Send the two
# pickles from the machine that built them (28 MB; rebuilding here instead
# would mean shipping the 2.1 GB data/biopax3 to produce the same 28 MB):
#
#   scripts/stage_data.sh user@cluster:/path/to/repo             # 28 MB
#   scripts/stage_data.sh --context user@cluster:/path/to/repo   # + HPA, 195 MB
#
# The HPA table is only needed for the `context` class. Without it, run with
#   KINDS="ko gof inhibit agonise" bash hpc_scripts/sbatch_sim.sh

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
        # The parse is one long serial job, not a sharded one, and wants memory
        # rather than cores; the defaults at the top of this file are sized for
        # training instead.
        [ "$stage" = corpus ] && args+=(--time 08:00:00 --cpus-per-task 2 --mem 96G)
        # Settings go as arguments after the script name, which sbatch forwards
        # verbatim. They must NOT go through --export: SLURM splits that on
        # commas, so a multi-word KINDS arrives as KINDS=ko plus stray names.
        sbatch --parsable "${args[@]}" "$self" "$stage" "$KINDS" "$EPOCHS" "$DATA"
    }

    # require <file> <what needs it> <retry command> <skip command>
    # Refuse to queue when a derived input still is not there after we tried to
    # build it. Queueing anyway just moves the same failure into a job, where it
    # costs the queue wait and is read out of a stack trace instead.
    require() {
        [ -f "$1" ] && return 0
        cat >&2 <<EOF

$1 is still not there, so nothing was queued: $2 would fail inside
the job. Look at the output above, then either:

  $3
  $4 bash hpc_scripts/sbatch_sim.sh
EOF
        exit 1
    }

    # ---- preconditions -------------------------------------------------
    # Every input the chosen classes need, checked in one place and in
    # dependency order. Each of these has already cost a queue wait once by
    # being checked in the wrong branch or not at all, so they are checked on
    # EVERY submit, not only when something else happens to be missing.
    #
    #   data/biopax3/<stId>.xml              the parse, one per top-level pathway
    #   data/cascades/cascades.pkl           everything
    #   data/cascades/cascades_disease.pkl   the `gof` class
    #   data/hpa/rna_celline_cascade_genes.tsv   the `context` class
    #
    # The last two are DERIVED from the first two, so they cannot be built
    # before the parse has run. All fetching and deriving happens here on the
    # submit host, which has the network a compute node may not.
    CORPUS=data/cascades/cascades.pkl
    DISEASE_PKL=data/cascades/cascades_disease.pkl
    HPA_TSV=data/hpa/rna_celline_cascade_genes.tsv
    DISEASE_XML=data/biopax3/R-HSA-1643685.xml

    needs_class() { case " $KINDS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

    need_corpus=0;  [ -f "$CORPUS" ]      || need_corpus=1
    need_disease=0; needs_class gof     && { [ -f "$DISEASE_PKL" ] || need_disease=1; }
    need_hpa=0;     needs_class context && { [ -f "$HPA_TSV" ]     || need_hpa=1; }

    if [ "$need_corpus" = 1 ]; then
        # Prints how many top-level exports are missing, or nothing if the check
        # itself fails. Anything but a clean "0" means fetch: fetching what is
        # already there is cheap and idempotent, while skipping what is absent
        # costs a queue wait and a failed job.
        n_missing=$(uv run --no-sync python -c "
from pathlib import Path
from reactome_graphs.cascades import top_level_pathways, DISEASE
# Disease is included: the parse excludes it, but reactome_graphs.disease_corpus
# reads data/biopax3/R-HSA-1643685.xml, and one biopax3 pass fetches them all.
ids = [p['stId'] for p in top_level_pathways('data/top_level_pathways.json')]
if DISEASE not in ids:
    ids.append(DISEASE)
print(sum(not (Path('data/biopax3')/f'{i}.xml').exists() for i in ids))
" 2>/dev/null | tail -1)
        case "$n_missing" in
            0) echo "all top-level pathway exports already present" ;;
            ''|*[!0-9]*) echo "cannot tell which exports are present -- fetching to be sure"
                         scripts/download_data.sh biopax3 ;;
            *) echo "$n_missing top-level pathway exports missing -- fetching them here"
               scripts/download_data.sh biopax3 ;;
        esac

        # The derived inputs cannot be built yet -- they are keyed on genes and
        # reactions the parse has not produced. Submit the parse alone and say
        # what comes next, rather than queue work that fails inside the job.
        if [ "$want" = all ] && { [ "$need_disease" = 1 ] || [ "$need_hpa" = 1 ]; }; then
            corpus_id=$(submit corpus 0-0)
            cat <<EOF
submitted
  corpus       $corpus_id   (1 task, the parse)

Nothing else is queued yet. These are derived from the parse, so they cannot
exist until it has finished:
EOF
            [ "$need_disease" = 1 ] && echo "  $DISEASE_PKL   (the gof class)"
            [ "$need_hpa" = 1 ]     && echo "  $HPA_TSV   (the context class)"
            cat <<EOF

When that job completes, run the same command again -- it will build them and
queue the rest:

  bash hpc_scripts/sbatch_sim.sh

Or drop those classes and let the whole chain queue now:

  scancel $corpus_id
  KINDS="ko inhibit agonise" bash hpc_scripts/sbatch_sim.sh
EOF
            exit 0
        fi
    else
        # The corpus exists, so anything derived from it can be built now.
        if [ "$need_disease" = 1 ]; then
            echo "the gof class needs $DISEASE_PKL -- building it here"
            # It reads the Disease export, which the parse excludes and which an
            # earlier biopax3 run may predate. Fetching is idempotent: the 28
            # already cached are skipped and only this one is downloaded.
            if [ ! -f "$DISEASE_XML" ]; then
                echo "  $DISEASE_XML is missing -- fetching the exports first"
                scripts/download_data.sh biopax3 || true
                require "$DISEASE_XML" "the gof class" \
                    "scripts/download_data.sh biopax3" \
                    'KINDS="ko inhibit agonise context"'
            fi
            echo "  (overlays the Disease pathway; fetches reaction info if not cached)"
            uv run --no-sync python -m reactome_graphs.disease_corpus || true
            require "$DISEASE_PKL" "the gof class" \
                "uv run --no-sync python -m reactome_graphs.disease_corpus" \
                'KINDS="ko inhibit agonise context"'
        fi
        if [ "$need_hpa" = 1 ]; then
            echo "the context class needs $HPA_TSV -- fetching it here"
            # Check rather than trust the exit code: the hpa target ends in a
            # Python subset step guarded by `|| echo`, so it can exit 0 having
            # written nothing.
            scripts/download_data.sh hpa || true
            require "$HPA_TSV" "the context class" \
                "scripts/download_data.sh hpa" \
                'KINDS="ko gof inhibit agonise"'
        fi
    fi

    case "$want" in
        corpus)      submit corpus 0-0 ;;
        dataset)     submit dataset "0-$((N_SHARDS - 1))" ;;
        feasibility) submit feasibility "0-$((N_SHARDS - 1))" ;;
        train)       submit train "0-$((N_TRAIN - 1))" ;;
        all)
            corpus_id=""
            corpus_line=""
            if [ "$need_corpus" = 1 ]; then
                corpus_id=$(submit corpus 0-0)
                corpus_line="  corpus       $corpus_id   (1 task, the parse)
"
            fi
            data_id=$(submit dataset "0-$((N_SHARDS - 1))" "$corpus_id")
            feas_id=$(submit feasibility "0-$((N_SHARDS - 1))" "$corpus_id")
            train_id=$(submit train "0-$((N_TRAIN - 1))" "$data_id")
            cat <<EOF
submitted
${corpus_line}  dataset      $data_id   ($N_SHARDS tasks${corpus_id:+, after corpus})
  feasibility  $feas_id   ($N_SHARDS tasks${corpus_id:+, after corpus})
  train        $train_id   ($N_TRAIN tasks, after dataset)

when they finish:
  PYTHONPATH=. uv run --no-sync python -m sim.feasibility --merge results/sim_feasibility
  PYTHONPATH=. uv run --no-sync python -m sim.train --summarise results/sim
EOF
            ;;
        *) echo "usage: bash $self [all|corpus|dataset|feasibility|train]" >&2; exit 2 ;;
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
corpus)
    # Parse BioPAX into data/cascades/. Writes cascades.pkl, cascades_disease.pkl,
    # reaction_graph.pkl and cascades.csv. Everything else here depends on it.
    mkdir -p data/cascades
    rel=$(cat data/biopax3/RELEASE 2>/dev/null || echo "unrecorded")
    echo "parsing Reactome release $rel from data/biopax3"
    # Fail here rather than 28 pathways in: the parse opens these paths directly
    # and a compute node may have no network to fetch a missing one. The Disease
    # export is required too when `gof` is in KINDS, because this stage goes on
    # to overlay it -- checking it only after the parse would waste the parse.
    NEED_DISEASE=0
    case " $KINDS " in *" gof "*) NEED_DISEASE=1 ;; esac
    NEED_DISEASE=$NEED_DISEASE uv run --no-sync python -c "
import os, sys
from pathlib import Path
from reactome_graphs.cascades import top_level_pathways, DISEASE
ids = [p['stId'] for p in top_level_pathways('data/top_level_pathways.json')
       if p['stId'] != DISEASE]
if os.environ.get('NEED_DISEASE') == '1':
    ids.append(DISEASE)
missing = [i for i in ids if not (Path('data/biopax3')/f'{i}.xml').exists()]
if missing:
    sys.exit(f'{len(missing)} of {len(ids)} pathway exports missing, e.g. {missing[:3]}.\\n'
             'Fetch them on the submit host:  scripts/download_data.sh biopax3')
print(f'all {len(ids)} pathway exports present')
"
    uv run --no-sync python -m reactome_graphs.cascades data/biopax3 --out data/cascades

    # cascades.pkl alone is not the whole corpus: the `gof` class reads
    # variant_of edges, which only exist once the Disease pathway is overlaid.
    # The parse above excludes Disease deliberately, so this second pass builds
    # cascades_disease.pkl from its output. Without it the dataset stage would
    # fail on load_disease, after this job had already succeeded.
    case " $KINDS " in *" gof "*)
        echo "overlaying the Disease pathway"
        if [ ! -f data/reactome_reaction_info.json ]; then
            echo "  no reaction-info cache; it will be fetched, which needs network"
        fi
        uv run --no-sync python -m reactome_graphs.disease_corpus
        ;;
    esac
    # The HPA cell-line table is a subset keyed on the cascade genes, so it can
    # only be built once the parse above exists. Needed by the `context` class.
    case " $KINDS " in *" context "*)
        if [ ! -f data/hpa/rna_celline_cascade_genes.tsv ]; then
            echo "KINDS includes context but the HPA table is missing."
            echo "It needs network, which a compute node may not have. On the submit host:"
            echo "    scripts/download_data.sh hpa"
            echo "Or drop context: KINDS=\"ko gof inhibit agonise\""
            exit 1
        fi ;;
    esac
    ;;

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
