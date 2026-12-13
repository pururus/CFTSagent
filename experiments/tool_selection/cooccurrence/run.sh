#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
OUT="$OUTPUT_ROOT/cooccurrence"

units=(combinations history_size encoder_size two_tower transfer toolret)
if (( $# )); then
  case "$1" in
    combinations|history_size|encoder_size|two_tower|transfer|toolret) units=("$1") ;;
    *) printf 'Unknown experiment: %s\n' "$1" >&2; exit 2 ;;
  esac
fi
for unit in "${units[@]}"; do
  COOCCURRENCE=1 OUTPUT_ROOT="$OUT" bash "experiments/tool_selection/$unit/run.sh"
done
