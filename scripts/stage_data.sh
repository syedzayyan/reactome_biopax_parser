#!/bin/bash
# Copy the built corpus to a cluster, because data/ is not in git.
#
#   scripts/stage_data.sh user@cluster:/path/to/reactome
#   scripts/stage_data.sh --context user@cluster:/path/to/reactome   # + HPA
#
# sim/ reads three files and no others. The pickles are 28 MB together, so
# sending them beats rebuilding on the cluster -- the parse needs data/biopax3,
# which is 2.1 GB, to arrive at the same 28 MB.
#
#   data/cascades/cascades.pkl                  19 MB   always
#   data/cascades/cascades_disease.pkl         8.5 MB   the `gof` class
#   data/hpa/rna_celline_cascade_genes.tsv     167 MB   the `context` class only
#
# The HPA table is six times the rest put together and is needed only for
# `context`, so it is opt-in. Without --context, run the array with
# `KINDS="ko gof inhibit agonise"`.
#
# data/cascades/reaction_graph.pkl (27 MB) is NOT sent: sim/ never loads it.

set -euo pipefail
cd "$(dirname "$0")/.."

want_context=0
[ "${1:-}" = "--context" ] && { want_context=1; shift; }

dest=${1:-}
if [ -z "$dest" ]; then
    echo "usage: scripts/stage_data.sh [--context] user@host:/path/to/repo" >&2
    exit 2
fi

files=(data/cascades/cascades.pkl data/cascades/cascades_disease.pkl)
[ "$want_context" = 1 ] && files+=(data/hpa/rna_celline_cascade_genes.tsv)

missing=0
for f in "${files[@]}"; do
    if [ ! -f "$f" ]; then
        echo "missing locally: $f" >&2
        missing=1
    fi
done
if [ "$missing" = 1 ]; then
    echo >&2
    echo "build the corpus first:" >&2
    echo "  python -m reactome_graphs.cascades data/biopax3 --out data/cascades" >&2
    exit 1
fi

echo "sending to $dest:"
du -ch "${files[@]}" | tail -1
# --relative keeps data/cascades/... intact under the destination root, so the
# default paths in reactome_graphs/corpus.py resolve without any --cascades flag.
rsync -avhP --relative "${files[@]}" "$dest/"

cat <<EOF

done. On the cluster, from the repo root:
  bash hpc_scripts/sbatch_sim.sh$([ "$want_context" = 0 ] && echo '   # with KINDS="ko gof inhibit agonise"')
EOF
