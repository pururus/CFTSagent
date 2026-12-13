#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT="$OUTPUT_ROOT/combinations"

encode toolbench small
cfts combinations.prepare --source "$P/toolbench" --output "$P/combinations" \
  --embeddings "$E/toolbench-small.npz" --seed 42
score combinations "$P/combinations/embeddings.npz" "$OUT/combinations-small" --history-fractions 1
