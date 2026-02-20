#!/usr/bin/env bash
set -euo pipefail

# Run iter2 using local vLLM servers defined in configs/vllm_endpoints.yaml.
#
# Memory-stable default: run ONE model at a time, stop it, then run the next.
# Finally merge episode logs and regenerate camera-ready tables/figures.
#
# Why:
# - On single-GPU instances, running 3 models concurrently often OOMs.
# - Reviewer-facing claims require cross-model comparison, so we merge logs.
#
# Stable setup (recommended):
# - Create TWO Python 3.10 venvs:
#   1) .venv       (experiment deps only: pyyaml/requests/pandas/matplotlib...)
#   2) .venv_vllm  (CUDA torch + vllm, serving only)
# - In the experiment shell (inside .venv), point to the vLLM binary:
#     export VLLM_BIN="$(pwd)/.venv_vllm/bin/vllm"
#
# Recommended (sequential, auto start/stop):
#   ./scripts/run_iter2_with_vllm.sh --out ./runs/vllm --n 2 --auto-start --auto-stop
#
# If you truly have enough GPU memory, you can run the 3-model cluster:
#   ./scripts/run_iter2_with_vllm.sh --cluster --auto-start --auto-stop

OUT=./runs/vllm
N=3
CFG=./configs/vllm_endpoints.yaml
SEED_TAG=iter2-vllm
AUTO_START=0
AUTO_STOP=0
LOGS=./runs/vllm_logs
SEQUENTIAL=1
WAIT_S=900
POLL_S=2

# Default: disable native OpenAI tool-call fields for cross-model stability.
# (Enable explicitly with: AR_VLLM_NATIVE_TOOLS=1 ...)
export AR_VLLM_NATIVE_TOOLS="${AR_VLLM_NATIVE_TOOLS:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --n) N="$2"; shift 2;;
    --cfg) CFG="$2"; shift 2;;
    --seed-tag) SEED_TAG="$2"; shift 2;;
    --auto-start) AUTO_START=1; shift 1;;
    --auto-stop) AUTO_STOP=1; shift 1;;
    --logs) LOGS="$2"; shift 2;;
    --wait) WAIT_S="$2"; shift 2;;
    --poll) POLL_S="$2"; shift 2;;
    --cluster) SEQUENTIAL=0; shift 1;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

mkdir -p "$OUT" "$LOGS"

# Auto-detect vLLM binary (prefer dedicated .venv_vllm)
if [[ -z "${VLLM_BIN:-}" ]]; then
  if [[ -x "$(pwd)/.venv_vllm/bin/vllm" ]]; then
    export VLLM_BIN="$(pwd)/.venv_vllm/bin/vllm"
  fi
fi

echo "[run_iter2_with_vllm] Using VLLM_BIN=${VLLM_BIN:-vllm}" >&2

# Soft check: recommend Python 3.10 for the experiment env
python - <<'PY' || true
import sys
v = sys.version_info
if not (v.major == 3 and v.minor == 10):
    print(f"[run_iter2_with_vllm] WARNING: recommended Python is 3.10, but current is {v.major}.{v.minor}. "
          f"Use: python3.10 -m venv .venv", file=sys.stderr)
PY

# Helper: wait for /v1/models
wait_ready() {
  local base_url="$1"
  local name="$2"
  local deadline=$(( $(date +%s) + WAIT_S ))
  while [[ $(date +%s) -lt $deadline ]]; do
    if curl -s --max-time 3 "${base_url%/}/v1/models" >/dev/null 2>&1; then
      echo "[run_iter2_with_vllm] ready: ${name} @ ${base_url}" >&2
      return 0
    fi
    sleep "$POLL_S"
  done
  return 1
}

# Helper: wait until /v1/models stops responding (server fully down)
wait_down() {
  local base_url="$1"
  local name="$2"
  local timeout_s="${3:-40}"
  local poll_s="${4:-1}"

  local deadline=$(( $(date +%s) + timeout_s ))
  while [[ $(date +%s) -lt $deadline ]]; do
    if curl -s --max-time 2 "${base_url%/}/v1/models" >/dev/null 2>&1; then
      sleep "$poll_s"
      continue
    fi
    echo "[run_iter2_with_vllm] down: ${name} @ ${base_url}" >&2
    return 0
  done

  echo "[run_iter2_with_vllm] WARN: ${name} still responds after ${timeout_s}s @ ${base_url}" >&2
  return 1
}

# Helper: stop server by pid
stop_pid() {
  local pid="$1"
  if [[ -z "$pid" ]]; then
    return 0
  fi

  # 先温柔结束整个进程组
  kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
  sleep 3

  # 还活着就强杀整个进程组
  if kill -0 "$pid" 2>/dev/null; then
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
  fi
}

# Extra safety: kill anything still listening on a port (common reason for
# "next model can't start" and GPU memory not being freed).
kill_listeners_on_port() {
  local port="$1"
  if [[ -z "$port" ]]; then
    return 0
  fi
  if command -v lsof >/dev/null 2>&1; then
    local pids
    pids=$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)
    if [[ -n "$pids" ]]; then
      echo "[kill] port $port listeners: $pids"
      kill -TERM $pids 2>/dev/null || true
      sleep 2
      kill -KILL $pids 2>/dev/null || true
    fi
  fi
}

if [[ $SEQUENTIAL -eq 0 ]]; then
  # Cluster mode (may OOM on single GPU)
  if [[ $AUTO_START -eq 1 ]]; then
    ./scripts/start_vllm_cluster.sh --cfg "$CFG" --logs "$LOGS" --wait "$WAIT_S" --poll "$POLL_S"
    if [[ $AUTO_STOP -eq 1 ]]; then
      trap './scripts/stop_vllm_cluster.sh --logs "$LOGS"' EXIT
    fi
  fi

  python -m archeRisk_iter2_llm_ready_sim.runner \
    --out "$OUT" \
    --n "$N" \
    --seed_tag "$SEED_TAG" \
    --backend vllm \
    --vllm_cfg "$CFG"

  python -m archeRisk_iter2_llm_ready_sim.make_paper_artifacts --root "$OUT"

  echo "Done. Camera-ready artifacts in: $OUT/figures and $OUT/latex" >&2
  exit 0
fi

# Sequential mode: one model at a time, then merge.

if [[ $AUTO_START -eq 1 && $AUTO_STOP -eq 1 ]]; then
  # Best-effort cleanup of any previously launched servers recorded in $LOGS.
  ./scripts/stop_vllm_cluster.sh --logs "$LOGS" >/dev/null 2>&1 || true
fi

PER_MODEL_DIR="$OUT/per_model"
mkdir -p "$PER_MODEL_DIR"

# Read models from YAML using Python (requires PyYAML in .venv)
export CFG_PATH="$CFG"
MODEL_LINES=$(python - <<'PY'
import yaml
from urllib.parse import urlparse
import os
cfg_path = os.environ.get("CFG_PATH", "./configs/vllm_endpoints.yaml")
with open(cfg_path,'r',encoding='utf-8') as f:
    cfg = yaml.safe_load(f) or {}
for m in cfg.get('models', []):
    name = str(m['name'])
    hf_model = str(m.get('hf_model') or m.get('model') or name)
    served = str(m.get('served_name') or m.get('model') or name)
    base_url = str(m['base_url']).rstrip('/')
    u = urlparse(base_url)
    port = int(u.port or 8000)
    tp = int(m.get('tp', 1))
    gpu_util = float(m.get('gpu_util', 0.90))
    print("\t".join([name, hf_model, served, base_url, str(port), str(tp), str(gpu_util)]))
PY
)

MERGED_JSONL="$OUT/data/episodes.jsonl"
mkdir -p "$OUT/data" "$OUT/results" "$OUT/figures" "$OUT/latex"
# Reset merged jsonl
: > "$MERGED_JSONL"

FAILS=0

# Safety net: if the script exits early (e.g., runner crash), make sure we
# stop the currently-running vLLM server to release GPU memory.
CURRENT_PID=""
CURRENT_BASE_URL=""
CURRENT_NAME=""
cleanup_on_exit() {
  if [[ $AUTO_STOP -eq 1 && -n "$CURRENT_PID" ]]; then
    echo "[run_iter2_with_vllm] cleanup: stopping $CURRENT_NAME (pid=$CURRENT_PID)" >&2
    stop_pid "$CURRENT_PID" || true
    if [[ -n "$CURRENT_BASE_URL" ]]; then
      kill_listeners_on_port "$(python - <<PY
from urllib.parse import urlparse
u=urlparse('$CURRENT_BASE_URL')
print(u.port or 8000)
PY
)" || true
    fi
    if [[ -n "$CURRENT_BASE_URL" && -n "$CURRENT_NAME" ]]; then
      wait_down "$CURRENT_BASE_URL" "$CURRENT_NAME" 40 1 || true
    fi
  fi
}
trap cleanup_on_exit EXIT

while IFS=$'\t' read -r NAME HF_MODEL SERVED BASE_URL PORT TP GPU_UTIL; do
  [[ -z "$NAME" ]] && continue

  echo "[run_iter2_with_vllm] === Model: $NAME ===" >&2

  PID=""
  LOG_PATH="$LOGS/${NAME}.log"

  if [[ $AUTO_START -eq 1 ]]; then
    # Ensure previous PID file doesn't point to a dead process
    rm -f "$LOGS/${NAME}.pid" || true

    # Start server
    # Launch the server in a new process group via setsid so that killing the PID
    # will also terminate all child processes.  The start script uses exec to
    # replace its shell with the vLLM process.
    (nohup setsid ./scripts/start_vllm_server.sh \
      --model "$HF_MODEL" \
      --served-name "$SERVED" \
      --host 0.0.0.0 \
      --port "$PORT" \
      --tp "$TP" \
      --gpu-util "$GPU_UTIL" \
      > "$LOG_PATH" 2>&1 & echo $! > "$LOGS/${NAME}.pid")

    PID=$(cat "$LOGS/${NAME}.pid" || true)
    CURRENT_PID="$PID"
    CURRENT_BASE_URL="$BASE_URL"
    CURRENT_NAME="$NAME"

    if ! wait_ready "$BASE_URL" "$NAME"; then
      echo "[run_iter2_with_vllm] ERROR: $NAME did not become ready @ $BASE_URL" >&2
      echo "[run_iter2_with_vllm] Check log: $LOG_PATH" >&2
      echo "[run_iter2_with_vllm] ---- tail($LOG_PATH) ----" >&2
      tail -n 80 "$LOG_PATH" 2>/dev/null >&2 || true
      echo "[run_iter2_with_vllm] -----------------------" >&2
      FAILS=$((FAILS+1))
      # stop and continue to next model
      stop_pid "$PID"
      kill_listeners_on_port "$PORT" || true
      wait_down "$BASE_URL" "$NAME" 40 1 || true
      rm -f "$LOGS/${NAME}.pid" || true
      continue
    fi
  else
    # Not auto-start: assume server is already running
    if ! wait_ready "$BASE_URL" "$NAME"; then
      echo "[run_iter2_with_vllm] ERROR: server not ready for $NAME @ $BASE_URL (and --auto-start not set)" >&2
      FAILS=$((FAILS+1))
      continue
    fi
  fi

  MODEL_OUT="$PER_MODEL_DIR/$NAME"
  mkdir -p "$MODEL_OUT"

  RUN_OK=1
  if ! python -m archeRisk_iter2_llm_ready_sim.runner \
    --out "$MODEL_OUT" \
    --n "$N" \
    --seed_tag "${SEED_TAG}-${NAME}" \
    --backend vllm \
    --vllm_cfg "$CFG" \
    --model_filter "$NAME"; then
    echo "[run_iter2_with_vllm] ERROR: runner failed for $NAME" >&2
    echo "[run_iter2_with_vllm] Check log: $LOG_PATH" >&2
    FAILS=$((FAILS+1))
    RUN_OK=0
  fi

  # Append this model's episode logs into merged jsonl (only if present)
  if [[ $RUN_OK -eq 1 && -f "$MODEL_OUT/data/episodes.jsonl" ]]; then
    cat "$MODEL_OUT/data/episodes.jsonl" >> "$MERGED_JSONL"
  else
    echo "[run_iter2_with_vllm] WARN: missing episodes.jsonl for $NAME; skipping merge" >&2
  fi

  if [[ $AUTO_STOP -eq 1 && -n "$PID" ]]; then
    stop_pid "$PID"
    kill_listeners_on_port "$PORT" || true
    wait_down "$BASE_URL" "$NAME" 40 1 || true
    rm -f "$LOGS/${NAME}.pid" || true
    CURRENT_PID=""
    CURRENT_BASE_URL=""
    CURRENT_NAME=""
  fi

done <<< "$MODEL_LINES"

if [[ $FAILS -gt 0 ]]; then
  echo "[run_iter2_with_vllm] WARNING: $FAILS model(s) failed to run. Merged results will reflect only successful models." >&2
fi

# Re-aggregate from merged JSONL and regenerate camera-ready artifacts.
python -m archeRisk_iter2_llm_ready_sim.aggregate_jsonl --root "$OUT"
python -m archeRisk_iter2_llm_ready_sim.make_paper_artifacts --root "$OUT"

echo "Done (sequential)." >&2
echo "  Per-model runs:   $PER_MODEL_DIR" >&2
echo "  Merged artifacts: $OUT/figures and $OUT/latex" >&2
