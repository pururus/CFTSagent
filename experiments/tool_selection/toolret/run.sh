#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT="$OUTPUT_ROOT/toolret"

encode toolret small
encode toolret base
score toolret "$E/toolret-small.npz" "$OUT/evaluate-toolret-smoothing" --history-fractions 1 --item-neighbors 5
score toolret "$E/toolret-base.npz" "$OUT/evaluate-base-toolret-smoothing" --history-fractions 1 --item-neighbors 5
