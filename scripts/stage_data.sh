#!/bin/bash
# Copy the built corpus to a cluster, because data/ is not in git.
#
#   scripts/stage_data.sh user@cluster:/path/to/reactome
#   scripts/stage_data.sh --context user@cluster:/path/to/reactome   # + HPA
#
# sim/ reads these files and no others. They are 42 MB together, so sending them
# beats rebuilding on the cluster -- the parse needs data/biopax3, which is
# 2.1 GB, to arrive at the same pickles, and GtoPdb can no longer be fetched.
#
#   data/cascades/cascades.pkl                  19 MB   always
#   data/cascades/cascades_disease.pkl         8.5 MB   the `gof` class
#   data/gtopdb/interactions.csv, ligands.csv   14 MB   inhibit and agonise
#   data/hpa/rna_celline_cascade_genes.tsv     167 MB   the `context` class only
#
# GtoPdb MUST travel this way. Those two files are not in git and can no longer
# be downloaded -- GtoPdb has required a GTP-API-Key header since 2026-11-20 --
# so a new machine gets them from a machine that already has them, or not at all.
#
# The HPA table is six times the rest put together and is needed only for
# `context`, so it is opt-in. Without --context, run the array with
# `KINDS="ko gof inhibit agonise"`.
#
# data/cascades/reaction_graph.pkl (27 MB) is NOT sent: sim/ never loads it.

set -euo pipefail
cd "$(dirname "$0")/.."

want_context=0
groups=""
dest=""
while [ $# -gt 0 ]; do
    case "$1" in
        --context)             want_context=1 ;;
        corpus|gtopdb|hpa)     groups="$groups $1" ;;
        -h|--help)             sed -n '2,30p' "$0"; exit 0 ;;
        *)                     dest="$1" ;;
    esac
    shift
done

if [ -z "$dest" ]; then
    cat >&2 <<'EOF'
usage: scripts/stage_data.sh [groups] [--context] user@host:/path/to/repo

groups: corpus  the two cascade pickles
        gtopdb  interactions.csv and ligands.csv
        hpa     the cell-line table (same as --context)
        none given: corpus and gtopdb

Naming a group matters when the far end built its own corpus: sending
cascades.pkl would replace it, and a cascades_disease.pkl built from a
different release would no longer line up with it. To send only the drug
tables, say so:

  scripts/stage_data.sh gtopdb user@host:/path/to/repo
EOF
    exit 2
fi

[ "$want_context" = 1 ] && groups="$groups hpa"
[ -n "$groups" ] || groups="corpus gtopdb"

files=()
for g in $groups; do
    case "$g" in
        corpus) files+=(data/cascades/cascades.pkl data/cascades/cascades_disease.pkl) ;;
        gtopdb) files+=(data/gtopdb/interactions.csv data/gtopdb/ligands.csv) ;;
        hpa)    files+=(data/hpa/rna_celline_cascade_genes.tsv) ;;
    esac
done
# De-duplicate: --context and an explicit hpa both name the same file.
files=($(printf '%s\n' "${files[@]}" | sort -u))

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
