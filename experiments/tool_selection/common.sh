# Shared cache paths and CLI helpers. Source from an experiment launcher.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
PYTHON=${PYTHON:-python}
D=${D:-data/tool_selection}
P="$D/prepared"
R=${R:-output/tool_selection/reproduction}
E=${E:-$R/embeddings}
DEVICE=${DEVICE:-cuda}
OUTPUT_ROOT=${OUTPUT_ROOT:-$R}

cfts() {
  local module_name=$1
  shift
  "$PYTHON" -m "experiments.tool_selection.$module_name" "$@"
}

encode() {
  local dataset=$1 size=$2 file="$E/$1-$2.npz"
  if [[ -f "$file" && -f "${file%.npz}.json" ]]; then
    return
  fi
  local args=()
  if [[ "$size" == base ]]; then
    args=(--model BAAI/bge-base-en-v1.5 --revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a --batch-size 32)
  fi
  cfts embed --data "$P/$dataset" --output "$file" --device "$DEVICE" "${args[@]}"
}

score() {
  local dataset=$1 embeddings=$2 destination=$3
  shift 3
  local args=()
  if [[ ${COOCCURRENCE:-0} == 1 ]]; then
    args=(--cooccurrence)
  fi
  cfts evaluate --data "$P/$dataset" --embeddings "$embeddings" --output "$destination" \
    --bootstrap 1000 "${args[@]}" "$@"
}
