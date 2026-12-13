#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT="$OUTPUT_ROOT/transfer"

transfer() {
  local run=$1 size=$2
  shift 2
  cfts transfer.prepare --source "$P/toolbench" --target "$P/toollens" \
    --source-embeddings "$E/toolbench-$size.npz" --target-embeddings "$E/toollens-$size.npz" \
    --output "$P/$run" "$@"
  score "$run" "$P/$run/embeddings.npz" "$OUT/$run" --history-fractions 1
}
for size in small base; do
  encode toolbench "$size"
  encode toollens "$size"
  transfer "transfer-$size" "$size"
  transfer "full-transfer-$size" "$size" --full-source
done
