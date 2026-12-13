#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT="$OUTPUT_ROOT/history_size"

for dataset in toolbench toollens; do
  encode "$dataset" small
  score "$dataset" "$E/$dataset-small.npz" "$OUT/$dataset-calibrated" --history-fractions 0.01,0.05,0.2,1
done
score toolbench "$E/toolbench-small.npz" "$OUT/matched-history-toolbench" \
  --history-fractions 0.0009339222877533825,0.004651025920602667,0.01860255488923031,0.09301896961887297
