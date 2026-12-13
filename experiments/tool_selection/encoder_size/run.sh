#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT="$OUTPUT_ROOT/encoder_size"

for dataset in toolbench toollens; do
  encode "$dataset" base
  score "$dataset" "$E/$dataset-base.npz" "$OUT/$dataset-bge-base" --history-fractions 1
done
