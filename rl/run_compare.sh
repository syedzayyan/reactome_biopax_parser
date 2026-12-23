#!/bin/bash
# Alignment comparison: flat vs towers vs towers + alignment (DQN), over
# tasks x seeds, 3 runs at a time, 1 thread each. Skips finished runs.
#   bash rl/run_compare.sh                                   (from the repo root)
#   OUT=results/rl_gnn/compare2 TASKS=heldout STEPS=10000 SEEDS="0 1 2" bash rl/run_compare.sh
# STEPS empty: 4000 for fixed, 6000 for heldout.
set -u
OUT=${OUT:-results/rl_gnn/compare}; TASKS=${TASKS:-"fixed heldout"}; SEEDS=${SEEDS:-"0 1"}; STEPS=${STEPS:-}
# EXTRA: extra flags for every run, e.g. EXTRA="--all-sinks --goals-per-scenario 2"
EXTRA=${EXTRA:-}
mkdir -p $OUT
jobs_=()
for task in $TASKS; do
  steps=${STEPS:-$([ $task = heldout ] && echo 6000 || echo 4000)}
  for seed in $SEEDS; do
    for arm in flat:flat:0 towers:towers:0 aligned:towers:0.1; do
      IFS=: read tag arch align <<< "$arm"
      jobs_+=("$task $steps $seed $tag $arch $align")
    done
  done
done
run() {
  read task steps seed tag arch align <<< "$1"
  name=dqn_${task}_${tag}_s${seed}
  [ -f $OUT/$name.json ] && return
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -u -W ignore -m rl.dqn --task $task --steps $steps \
    --arch $arch --align $align --seed $seed --eval-every 1000 $EXTRA \
    --out $OUT/$name.json --save $OUT/$name.pt > $OUT/$name.log 2>&1
}
export -f run; export OUT EXTRA
printf '%s\n' "${jobs_[@]}" | xargs -P 3 -I{} bash -c 'run "{}"'
