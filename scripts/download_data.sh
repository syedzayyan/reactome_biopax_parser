#!/usr/bin/env bash
#
# Re-fetch every external source under data/, which is gitignored.
#
# Each source is one function, named after the directory it fills, so a single
# source can be refreshed without the rest:
#
#   scripts/download_data.sh                 # everything scriptable
#   scripts/download_data.sh uniprot gtopdb  # just those two
#   scripts/download_data.sh --list          # what is available
#
# Licences, record counts and per-source provenance are in paper_files/database.md
# §1; this script only fetches. Two of the fifteen sources cannot be scripted
# and are reported at the end:
#
#   depmap   the portal is behind a Cloudflare challenge, so the download
#            index has to be saved from a browser (see the depmap function)
#   tabula   optional alternative to HPA, a large h5ad chosen by hand
#
# COSMIC's Cancer Gene Census and OncoKB are deliberately absent: both are
# licence-gated behind a personal account, and Badonyi (source 9) covers the
# same ground under CC BY.

set -euo pipefail
cd "$(dirname "$0")/.."

UA="reactome-graphs/0.1"
get() { curl -sSL --fail --retry 3 --retry-delay 2 -A "$UA" "$@"; }
say() { printf '\n==> %s\n' "$*"; }

# `curl --fail` is not enough on its own. With -L a 401 or 403 that redirects to
# a login page ends in a 200 carrying HTML, so curl reports success and the HTML
# is written under the name of the data file. GtoPdb did exactly this: an 8.8 KB
# "GtoPdb Login" page arrived as interactions.csv and surfaced much later as a
# pandas tokenizing error deep inside a job. Check what landed, not the exit code.
#   not_html <file> [...]
not_html() {
    local f
    for f in "$@"; do
        [ -f "$f" ] || { echo "$f was not written" >&2; return 1; }
        case "$(head -c 512 "$f" | tr 'A-Z' 'a-z')" in
            *'<!doctype html'*|*'<html'*)
                cat >&2 <<EOF
$f is an HTML page, not data ($(wc -c <"$f" | tr -d ' ') bytes). The server
answered with a login or error page and curl followed a redirect to it, so the
download looked like it worked. The file has been removed rather than left to
fail later as a parse error.
EOF
                head -c 200 "$f" | tr -d '\000' | sed 's/^/  | /' >&2
                echo >&2
                rm -f "$f"
                return 1 ;;
        esac
    done
    return 0
}

# Several sources are subsetted or joined in Python against the parsed corpus,
# so this script needs the project's dependencies. A bare `python` is whatever
# happens to be on PATH -- on a cluster login node that is a system interpreter
# with no networkx, which fails on `import reactome_graphs`. Prefer the project
# environment; --no-sync so this never tries to build one.
if [ -d .venv ] && command -v uv >/dev/null 2>&1; then
    PY=(uv run --no-sync python)
elif [ -x .venv/bin/python ]; then
    PY=(.venv/bin/python)
else
    PY=(python)
fi


biopax3() {
    # RELEASE is pinned, not "current". Reactome ships a release a quarter and
    # /download/current/ silently moves with it, so an unpinned re-download
    # would quietly rebuild the corpus against different biology and shift every
    # count in paper_files/database.md. Every release stays served at
    # /download/<n>/, so a pin is free. Raise it deliberately, and re-measure.
    #   REACTOME_RELEASE=100 scripts/download_data.sh biopax3
    # The pin reaches the bulk file only: Reactome's per-pathway exporter, which
    # fetch_biopax tries first, has no release argument and always answers for
    # the current release.
    local rel=${REACTOME_RELEASE:-99}
    say "Reactome BioPAX3 (source 1) -- release $rel, the 28 top-level pathway exports"
    mkdir -p data/biopax3
    get -o data/ReactomePathways.txt "https://reactome.org/download/$rel/ReactomePathways.txt"
    # What build_cascades actually reads is data/biopax3/<stId>.xml, ONE PER
    # TOP-LEVEL PATHWAY, each holding its whole sub-tree -- not biopax.zip. It
    # opens those paths directly, so a directory holding only the zip makes it
    # fail immediately on the first missing file. fetch_biopax tries Reactome's
    # per-pathway exporter and falls back to extracting the subtree from the
    # species bulk file, downloading that once (~146 MB) if the exporter balks.
    # The Disease pathway is fetched too, though the normal parse excludes it:
    # reactome_graphs.disease_corpus overlays it afterwards to build
    # cascades_disease.pkl, which is what carries the variant_of edges.
    REACTOME_RELEASE="$rel" PYTHONPATH=. "${PY[@]}" -c "
from reactome_graphs.cascades import top_level_pathways, DISEASE
from reactome_graphs.sources import fetch_biopax
ids = [p['stId'] for p in top_level_pathways('data/top_level_pathways.json')]
if DISEASE not in ids:
    ids.append(DISEASE)
print(f'{len(ids)} pathways (28 top-level plus Disease)')
for i, pid in enumerate(ids, 1):
    path = fetch_biopax(pid, 'data/biopax3')
    print(f'  [{i}/{len(ids)}] {pid}  {path.stat().st_size >> 10} KB', flush=True)
"
    echo "$rel" > data/biopax3/RELEASE
    say "release $rel recorded in data/biopax3/RELEASE"
}

reaction_info() {
    say "Reactome Content Service (sources 2, 11) -- FailedReaction, Disease Ontology"
    # Refreshes the existing cache in place; entries missing a key are refetched,
    # so an older cache self-heals rather than needing deletion. ~62 s for 2,537
    # ids over 127 batched POSTs.
    PYTHONPATH=. "${PY[@]}" -c "
import json, pathlib
from reactome_graphs.variants import fetch_reaction_info
p = pathlib.Path('data/reactome_reaction_info.json')
ids = list(json.loads(p.read_text())) if p.exists() else []
if not ids:
    raise SystemExit('no cache to refresh: parse the corpus first, then rerun')
fetch_reaction_info(ids, cache_path=str(p))
print(f'refreshed {len(ids)} reactions')
"
}

hpa() {
    say "Human Protein Atlas (source 3) -- nTPM per gene per cell line"
    mkdir -p data/hpa
    get -o data/hpa/rna_celline.tsv.zip \
        https://www.proteinatlas.org/download/tsv/rna_celline.tsv.zip
    # The full table is ~20k genes x 1,206 lines; everything downstream reads
    # the cascade-gene subset, so build it here rather than in each consumer.
    PYTHONPATH=. "${PY[@]}" -c "
import pickle, pandas as pd
genes = {d['gene'] for C in pickle.load(open('data/cascades/cascades.pkl','rb'))
         for _, d in C.nodes(data=True) if d.get('gene')}
df = pd.read_csv('data/hpa/rna_celline.tsv.zip', sep='\t',
                 usecols=['Gene name', 'Cell line', 'nTPM'])
out = df[df['Gene name'].isin(genes)]
out.to_csv('data/hpa/rna_celline_cascade_genes.tsv', sep='\t', index=False)
print(f'{len(out):,} rows over {out[\"Cell line\"].nunique()} cell lines')
" || echo "   (needs data/cascades/cascades.pkl -- run the corpus parse first)"
}

gtopdb() {
    say "Guide to Pharmacology (source 4) -- NOT fetchable since 2026-11-20"
    # Not in git and not downloadable: since 2026-11-20 GtoPdb requires a
    # GTP-API-Key header on every download and the old /DATA/ paths answer 401,
    # so this target cannot run unattended. Kept for the day a key exists:
    #   curl -H "GTP-API-Key: $KEY" -O \
    #     "https://www.guidetopharmacology.org/gtopdb-downloads?file=ligands.csv"
    # (?file=interactions.csv is implied by the published examples but unverified.)
    if [ -s data/gtopdb/interactions.csv ] && [ -s data/gtopdb/ligands.csv ]; then
        say "already present -- nothing to do (not fetchable; copy from another machine)"
        return 0
    fi
    mkdir -p data/gtopdb
    for f in interactions.csv ligands.csv; do
        get -o "data/gtopdb/$f" "https://www.guidetopharmacology.org/DATA/$f" || true
    done
    # As of 2026-12-23 these paths answer 401 and redirect to a login page, so
    # what arrives is HTML. Catch it here instead of in a job hours later.
    if ! not_html data/gtopdb/interactions.csv data/gtopdb/ligands.csv; then
        cat >&2 <<'EOF'
Guide to Pharmacology did not serve the bulk files. /DATA/ now answers 401 and
redirects to a login page, so these may have moved or gone behind registration.
Check https://www.guidetopharmacology.org/download.jsp for the current path.

The inhibit and agonise classes need them. To run without those two classes:
  KINDS="ko gof context" bash hpc_scripts/sbatch_sim.sh
EOF
        return 1
    fi
    # Both files carry a version banner on line 1, so the real header is line 2.
    # rl/drugs.py passes skiprows=1 for exactly this reason.
}

chembl() {
    say "ChEMBL (source 5) -- binding activities for the drug prior"
    mkdir -p data/chembl
    PYTHONPATH=. "${PY[@]}" -m reactome_graphs.chembl
}

uniprot() {
    say "UniProt (source 6) -- ion channels, disease comments, sequences"
    mkdir -p data/uniprot
    stream() {
        local out=$1; shift
        get --get https://rest.uniprot.org/uniprotkb/stream "$@" \
            --data-urlencode 'format=tsv' -o "$out"
    }
    # the ion-channel gene set (keyword KW-0407, reviewed human): 338 genes
    stream data/uniprot/human_ion_channels.tsv \
        --data-urlencode 'query=(keyword:KW-0407) AND (organism_id:9606) AND (reviewed:true)' \
        --data-urlencode 'fields=accession,gene_primary,protein_name,keyword,cc_subcellular_location'
    # disease comments. Measured a dead end for mechanism direction -- of 5,350
    # entries with one, 20 say "loss of function" and 15 "gain of function" --
    # but kept because it is the denominator that showed it.
    stream data/uniprot/human_disease.tsv \
        --data-urlencode 'query=(organism_id:9606) AND (reviewed:true)' \
        --data-urlencode 'fields=accession,gene_primary,cc_disease'
}

g2p() {
    say "Gene2Phenotype (source 7) -- molecular mechanism as a controlled field"
    mkdir -p data/g2p
    # These seven are the whole set: every other plausible panel name
    # (Neurology, Kidney, Immune, Metabolic, Muscle, Mito, Endocrine) 404s.
    for p in DD Cancer Eye Skin Cardiac Skeletal Ear; do
        get -o "data/g2p/${p}.csv" \
            "https://www.ebi.ac.uk/gene2phenotype/api/panel/${p}/download/"
    done
}

intogen() {
    say "IntOGen (source 8) -- per-cohort mode of action, CC0"
    mkdir -p data/intogen
    local zip=data/intogen/IntOGen-Drivers-20240920.zip
    get -o "$zip" 'https://www.intogen.org/download?file=IntOGen-Drivers-20240920.zip'
    unzip -o -q "$zip" -d data/intogen
    # ROLE is per (gene, cohort), so rows must be collapsed per gene; 274 of 633
    # genes are Act in one tumour type and LoF in another, hence the
    # unconflicted-subset denominator in analysis/mechanism_sources.py.
}

badonyi() {
    say "Badonyi & Marsh (source 9) -- curated gene-level LoF / GoF / DN, OSF ah2uc"
    mkdir -p data/badonyi
    # Walk the OSF storage listing rather than guessing download ids. Do NOT
    # add page[size]: the brackets break the request.
    PYTHONPATH=. "${PY[@]}" -c "
import json, urllib.request, pathlib
want = {'journal.pone.0307312.s003.csv.gz', 'journal.pone.0307312.xlsx',
        'Supplementary_Data_1.xlsx', 'gof_test_pred.tsv.gz',
        'natcom_gene_list.tsv.gz', 'README.txt'}
def fetch(url):
    r = urllib.request.Request(url, headers={'User-Agent': 'reactome-graphs/0.1'})
    return json.load(urllib.request.urlopen(r, timeout=60))
url = 'https://api.osf.io/v2/nodes/ah2uc/files/osfstorage/'
seen = 0
while url:
    page = fetch(url)
    for item in page['data']:
        a = item['attributes']
        if a['kind'] == 'folder':
            continue
        name = a['name'].replace(' ', '_')
        if name not in want:
            continue
        dest = pathlib.Path('data/badonyi') / name
        link = item['links']['download']
        req = urllib.request.Request(link, headers={'User-Agent': 'reactome-graphs/0.1'})
        dest.write_bytes(urllib.request.urlopen(req, timeout=300).read())
        print(f'  {name}')
        seen += 1
    url = page['links'].get('next')
print(f'{seen} files')
"
    echo "   note: the evidence column has non-UTF-8 smart quotes -- decode with errors='replace'"
}

logofunc() {
    say "LoGoFunc (source 10) -- predicted variant-level GoF / LoF / neutral"
    mkdir -p data/logofunc
    get -o data/logofunc/logofunc_clinvar.tsv.gz https://osf.io/wmesg/download
    echo "   note: PREDICTIONS trained on ClinVar/HGMD -- never ground truth for"
    echo "   evaluating a model validated on curated Reactome variants (circularity)"
}

gpcrdb() {
    say "GPCRdb / GproteinDb (source 14) -- coupling, arrestin, mutational landscape"
    mkdir -p data/gpcrdb/gprotein data/gpcrdb/mutants
    local B=https://raw.githubusercontent.com/protwis/gpcrdb_data/master
    for f in GPCR-G_protein_couplings.xlsx iuphar_coupling_data.csv barcode_data.csv \
             CGN_lookup.csv gprotein_orthologs.csv g_protein_display_names.yaml; do
        get -o "data/gpcrdb/gprotein/$f" "$B/g_protein_data/$f"
    done
    for f in 170715_lof_exac.csv 180724_disease_mutations_clinvar.csv; do
        get -o "data/gpcrdb/gprotein/$f" "$B/mutational_landscape/$f"
    done
    echo "   the repository asserts NO licence: cite the per-sheet DOIs from the"
    echo "   workbook's own DOI column, never the repository. Two of the seven"
    echo "   biosensor sheets carry rows marked Unpublished (22 of 41, 8 of 75)."
    echo "   The mutational_landscape files are stale by filename date (2017/2018)."
    # The human receptor list, keyed by UniProt entry name, which is how the
    # coupling workbook keys receptors (ACM3) against the corpus's genes
    # (CHRM3) -- results/gpcr_coupling.receptor_genes joins through it.
    # Walk the twelve leaf class slugs: the parent slug 000 returns empty.
    # Each class response carries the full sequence of every species, so it is
    # filtered to human and stripped to the four fields consumers read.
    PYTHONPATH=. "${PY[@]}" -c "
import json, urllib.request, pathlib
KEEP = ('accession', 'genes', 'receptor_class', 'family')
def api(path):
    r = urllib.request.Request('https://gpcrdb.org/services/' + path,
                               headers={'User-Agent': 'reactome-graphs/0.1'})
    return json.load(urllib.request.urlopen(r, timeout=300))
out = {}
for slug in ['001','002','003','004','005','006','007','008','009','010','011','100']:
    try:
        rows = api(f'proteinfamily/proteins/{slug}/')
    except Exception as e:
        print(f'  class {slug}: {e}')
        continue
    human = [r for r in rows if r['entry_name'].endswith('_human')]
    out.update({r['entry_name']: {k: r[k] for k in KEEP} for r in human})
    print(f'  class {slug}: {len(human)} human of {len(rows)}')
pathlib.Path('data/gpcrdb/human_receptors.json').write_text(json.dumps(out))
print(f'{len(out)} human receptors')
" || echo "   (receptor list failed; the gprotein files above are the part that matters)"
}

hebert() {
    say "Tennakoon et al. 2021 (source 15) -- tables 8 and 10 via E-utilities"
    # PMC serves the article and every /table/T*/ page behind a reCAPTCHA to
    # curl; E-utilities serves the full JATS XML with all ten tables intact.
    PYTHONPATH=. "${PY[@]}" -m analysis.hebert_gbg_tables
}

depmap() {
    say "DepMap (source 12) -- MANUAL STEP"
    cat <<'EOF'
   depmap.org/portal/api/download/files is behind a Cloudflare Turnstile
   challenge, so this cannot be scripted and no attempt is made to work
   around it. In a browser:

     1. open https://depmap.org/portal/download
     2. save the download index as data/depmap/downloads.csv
     3. rerun: scripts/download_data.sh depmap_files

   The index carries signed Google Storage URLs with an Expires= parameter,
   so refetch it when they lapse.
EOF
}

depmap_files() {
    say "DepMap files from a saved index"
    [ -f data/depmap/downloads.csv ] || { depmap; return 1; }
    PYTHONPATH=. "${PY[@]}" -c "
import csv, urllib.request, pathlib
want = {'CRISPRGeneEffect.csv', 'CRISPRGeneDependency.csv', 'Model.csv'}
rows = [r for r in csv.DictReader(open('data/depmap/downloads.csv'))
        if r['filename'] in want]
rows.sort(key=lambda r: r['release_date'], reverse=True)
done = set()
for r in rows:
    if r['filename'] in done:
        continue
    done.add(r['filename'])
    dest = pathlib.Path('data/depmap') / r['filename']
    print(f\"  {r['filename']} ({r['release']})\")
    urllib.request.urlretrieve(r['url'], dest)
" || echo "   signed URLs may have expired -- save a fresh index and retry"
}

tabula() {
    say "Tabula Sapiens (source 13) -- OPTIONAL, MANUAL"
    echo "   An optional pseudobulk alternative to HPA. Pick an h5ad from"
    echo "   https://tabula-sapiens.sf.czbiohub.org and point context.pseudobulk at it."
}

ALL=(biopax3 reaction_info hpa gtopdb chembl uniprot g2p intogen badonyi
     logofunc gpcrdb hebert)
MANUAL=(depmap tabula)

if [ "${1:-}" = "--list" ]; then
    printf 'scriptable: %s\n' "${ALL[*]}"
    printf 'manual:     %s\n' "${MANUAL[*]}"
    printf 'also:       depmap_files (after saving the DepMap index by hand)\n'
    exit 0
fi

mkdir -p data
for target in "${@:-${ALL[@]}}"; do
    if ! declare -F "$target" >/dev/null; then
        echo "unknown source: $target (try --list)" >&2
        exit 2
    fi
    "$target"
done

if [ $# -eq 0 ]; then
    say "Manual sources not fetched"
    for m in "${MANUAL[@]}"; do "$m"; done
fi
