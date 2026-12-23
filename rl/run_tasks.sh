#!/usr/bin/env bash
# DQN runs for the cellline / newgene / drug tasks (rl/tasks.py).
# Env: OUT (default results/rl_gnn/tasks), STEPS, SEEDS, P, ONLY (regex on job names).
OUT=${OUT:-results/rl_gnn/tasks}; STEPS=${STEPS:-10000}; SEEDS=${SEEDS:-"0 1"}; P=${P:-4}
# EXTRA: extra flags for every run, e.g. EXTRA="--all-sinks --goals-per-scenario 2"
EXTRA=${EXTRA:-}
mkdir -p "$OUT"
EGFR="--cascade R-HSA-177929 --target 'SOS1-mediated nucleotide exchange of RAS (EGF:EGFR'"
ERBB2="--cascade R-HSA-1227986:0 --target 'RAS guanyl-nucleotide exchange mediated by SOS1 in complex with GRB2 a'"
INSR="--cascade R-HSA-74752 --target 'GRB2:SOS1:p-Y-IRS1,p-Y-IRS2 mediated nucleotide exchange of RAS'"
ESM="--esm data/uniprot/esm2_35m.pt"
JOBS=(
  "cell_egfr|--task cellline $EGFR"
  "cell_erbb2|--task cellline $ERBB2"
  "cell_insr|--task cellline $INSR"
  "drug_egfr_fp|--task drug --soft --link 1 $EGFR"
  "drug_egfr_nofp|--task drug --soft --link 1 --no-fp $EGFR"
  "drug_erbb2_fp|--task drug --soft --link 1 $ERBB2"
  "drug_erbb2_nofp|--task drug --soft --link 1 --no-fp $ERBB2"
  "drug_insr_fp|--task drug --soft --link 1 $INSR"
  "drug_insr_nofp|--task drug --soft --link 1 --no-fp $INSR"
  "new_tcr_noesm|--task newgene --soft --link 1"
  "new_tcr_esm|--task newgene --soft --link 1 $ESM"
  "new_tcr_esm_align|--task newgene --soft --link 1 --align 0.1 $ESM"
  # frozen pretrained link prior (rl/link_prior.py): drug = Tanimoto kNN over GtoPdb,
  # gene = linker trained over all cascades; held-out drugs / genes excluded from both
  "drug_egfr_prior|--task drug --soft --prior-mode prior $EGFR"
  "drug_erbb2_prior|--task drug --soft --prior-mode prior $ERBB2"
  "drug_insr_prior|--task drug --soft --prior-mode prior $INSR"
  "new_tcr_prior|--task newgene --soft --prior-mode prior $ESM"
  # drug prior with ChEMBL binding data added to the reference set (rl/chembl.py)
  "drug_egfr_chembl|--task drug --soft --prior-mode prior --chembl data/chembl/activities.csv $EGFR"
  "drug_erbb2_chembl|--task drug --soft --prior-mode prior --chembl data/chembl/activities.csv $ERBB2"
  "drug_insr_chembl|--task drug --soft --prior-mode prior --chembl data/chembl/activities.csv $INSR"
)
for s in $SEEDS; do for j in "${JOBS[@]}"; do echo "$j|$s"; done; done |
while IFS='|' read -r name args seed; do
  f="$OUT/dqn_${name}_s$seed"
  [ -f "$f.json" ] && continue
  [ -n "$ONLY" ] && ! [[ "$name" =~ $ONLY ]] && continue
  wait_esm=""
  case "$args" in *--esm*) wait_esm="while [ ! -f data/uniprot/esm2_35m.pt ]; do sleep 60; done;";; esac
  printf '%s\0' "$wait_esm OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -u -W ignore -m rl.dqn $args $EXTRA --steps $STEPS --eval-every 1000 --seed $seed --out $f.json > $f.log 2>&1"
done | xargs -0 -n 1 -P "$P" bash -c 'eval "$0"'
