#!/usr/bin/env bash
# DQN on the mutation task (rl/tasks.py) over the cascades with Reactome
# disease variants. Needs data/cascades/cascades_disease.pkl (overlay_disease
# on every cascade; results/rl_gnn/mut/survey.py). Env: OUT, STEPS, SEEDS, P.
OUT=${OUT:-results/rl_gnn/mut}; STEPS=${STEPS:-10000}; SEEDS=${SEEDS:-"0 1"}; P=${P:-4}
mkdir -p "$OUT"
CASCADES=(
  "egfr|R-HSA-177929|SOS1-mediated nucleotide exchange of RAS (EGF:EGFR"
  "erbb2|R-HSA-1227986:0|MATK (CSK homologous kinase) binds phosphorylated"
  "notch1|R-HSA-2122947|NOTCH1 stimulates HES5 transcription"
  "flt3|R-HSA-9607240|SOS1-mediated nucleotide exchange of RAS downstrea"
  "tgfb|R-HSA-170834|MEN1 binds SMAD2/3:SMAD4 heterotrimer"
  "bcat|R-HSA-195253:0|Degradation of ubiquitinated beta catenin by the p"
)
for s in $SEEDS; do for c in "${CASCADES[@]}"; do echo "$c|$s"; done; done |
while IFS='|' read -r name cid target seed; do
  f="$OUT/dqn_${name}_s$seed"
  [ -f "$f.json" ] && continue
  printf '%s\0' "OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -u -W ignore -m rl.dqn --cascades data/cascades/cascades_disease.pkl --cascade '$cid' --target '$target' --task mutation --steps $STEPS --eval-every 1000 --seed $seed --out $f.json > $f.log 2>&1"
done | xargs -0 -n 1 -P "$P" bash -c 'eval "$0"'
