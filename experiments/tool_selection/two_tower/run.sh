#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT="$OUTPUT_ROOT/two_tower"

tower() {
  local dataset=$1 seed=$2 run="tower-$1-$2-eval" training="$R/two_tower/tower-$1-$2-eval/train"
  shift 2
  encode "$dataset" small
  if [[ ! -f "$training/projected.npz" || ! -f "$training/projected.json" ]]; then
    cfts two_tower.train --data "$P/$dataset" --embeddings "$E/$dataset-small.npz" \
      --output "$training" --device "$DEVICE" --seed "$seed"
  fi
  score "$dataset" "$training/projected.npz" "$OUT/$run/evaluation" --history-fractions 1 --seed "$seed" "$@"
}
for dataset in toolbench toollens; do
  for seed in 42 43 44; do tower "$dataset" "$seed"; done
done
tower toolret 42 --item-neighbors 5
