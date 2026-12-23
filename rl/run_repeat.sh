#!/usr/bin/env bash
# Sweep the repeat penalty (rl/env.py REWARDS["goal"]["repeat"], default -10)
# on two small tasks: held-out knockouts on TCR, and mutations on TGF-beta
# (where a seed looped on invalid actions at -10).
# Env: OUT (default results/rl_gnn/repeat), STEPS, SEEDS, P.
OUT=${OUT:-results/rl_gnn/repeat}; STEPS=${STEPS:-6000}; SEEDS=${SEEDS:-"0 1"}; P=${P:-4}
mkdir -p "$OUT"
TCR="--cascade R-HSA-202403 --target 'Released NF-kB complex'"
TGFB="--cascades data/cascades/cascades_disease.pkl --cascade R-HSA-170834 --target 'MEN1 binds SMAD2/3:SMAD4 heterotrimer'"
JOBS=(
  "ko_tcr|--task heldout $TCR"
  "mut_tgfb|--task mutation $TGFB"
)
for s in $SEEDS; do for r in 1 2 5 10; do for j in "${JOBS[@]}"; do echo "$j|$r|$s"; done; done; done |
while IFS='|' read -r name args rep seed; do
  f="$OUT/dqn_${name}_r${rep}_s$seed"
  [ -f "$f.json" ] && continue
  printf '%s\0' "OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -u -W ignore -m rl.dqn $args --repeat-penalty -$rep --steps $STEPS --eval-every 1000 --seed $seed --out $f.json > $f.log 2>&1"
done | xargs -0 -n 1 -P "$P" bash -c 'eval "$0"'
