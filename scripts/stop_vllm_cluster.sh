#!/usr/bin/env bash
set -euo pipefail

# Stop vLLM servers launched by scripts/start_vllm_cluster.sh.
#
# Usage:
#   ./scripts/stop_vllm_cluster.sh --logs ./runs/vllm_logs

LOGS=./runs/vllm_logs

while [[ $# -gt 0 ]]; do
  case "$1" in
    --logs) LOGS="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

if [[ ! -d "$LOGS" ]]; then
  echo "No logs dir: $LOGS" >&2
  exit 0
fi

shopt -s nullglob
PID_FILES=("$LOGS"/*.pid)
if [[ ${#PID_FILES[@]} -eq 0 ]]; then
  echo "No pid files under $LOGS" >&2
  exit 0
fi

for pidf in "${PID_FILES[@]}"; do
  name=$(basename "$pidf" .pid)
  pid=$(cat "$pidf" || true)
  if [[ -z "$pid" ]]; then
    continue
  fi
  if kill -0 "$pid" 2>/dev/null; then
    echo "Stopping $name (pid=$pid)" >&2
    kill "$pid" 2>/dev/null || true
  fi
  rm -f "$pidf"
done

echo "Done. (If any processes remain, check with: ps aux | grep vllm)" >&2
