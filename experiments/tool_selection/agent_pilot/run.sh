#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT="$OUTPUT_ROOT/agent_pilot"

pilot() { cfts agent_pilot.run "$@" --data "$P/toolbench" --raw "$D/raw/stabletoolbench" --output "$OUT"; }

pilot stage
pilot prepare --count 100
# A full-history A run from history_size can be reused if supplied explicitly.
if [[ -z ${RETRIEVAL_RESULTS:-} ]]; then
  encode toolbench small
  score toolbench "$E/toolbench-small.npz" "$OUT/retrieval" --history-fractions 1
  RETRIEVAL_RESULTS="$OUT/retrieval/results.json"
fi
pilot bind --retrieval-results "$RETRIEVAL_RESULTS" --proof
pilot run --smoke
pilot bind --retrieval-results "$RETRIEVAL_RESULTS"
for condition in {0..11}; do
  for shard in {0..9}; do
    pilot run --condition "$condition" --shard "$shard" --shards 10
  done
done
pilot summarize
cfts agent_pilot.analysis --pilot "$OUT" --output "$OUT/analysis"
