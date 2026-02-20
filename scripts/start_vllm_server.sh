#!/usr/bin/env bash
set -euo pipefail

# Start a local vLLM OpenAI-compatible server (one model per process).
#
# IMPORTANT (stable setup):
# - Prefer running vLLM in a dedicated Python 3.10 venv: .venv_vllm
# - Export VLLM_BIN to point to that venv's vllm binary:
#     export VLLM_BIN="$(pwd)/.venv_vllm/bin/vllm"
#
# Usage:
#   ./scripts/start_vllm_server.sh \
#       --model Qwen/Qwen2.5-14B-Instruct \
#       --served-name qwen2.5-14b \
#       --port 8002 \
#       --tp 1
#
# Notes:
# - Serve ONE model per process.
# - For multi-model sweeps, start multiple servers on different ports.

MODEL=""
SERVED_NAME=""
PORT=8001
TP=1
HOST=0.0.0.0
GPU_UTIL=0.90

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2;;
    --served-name) SERVED_NAME="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --tp) TP="$2"; shift 2;;
    --host) HOST="$2"; shift 2;;
    --gpu-util) GPU_UTIL="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

if [[ -z "$MODEL" ]]; then
  echo "ERROR: --model is required" >&2
  exit 1
fi

if [[ -z "$SERVED_NAME" ]]; then
  SERVED_NAME="$MODEL"
fi

VLLM_BIN="${VLLM_BIN:-vllm}"

if [[ "$VLLM_BIN" != "vllm" && ! -x "$VLLM_BIN" ]]; then
  echo "ERROR: VLLM_BIN is set but not executable: $VLLM_BIN" >&2
  exit 2
fi

echo "[start_vllm_server] Starting: model=$MODEL served_name=$SERVED_NAME host=$HOST port=$PORT tp=$TP gpu_util=$GPU_UTIL" >&2
echo "[start_vllm_server] Using vLLM binary: $VLLM_BIN" >&2


# Optional: OpenAI Harmony encoding data (needed for gpt-oss in vLLM>=0.15).
# If you hit: openai_harmony.HarmonyError: invalid tiktoken vocab file: No such file or directory
# then install the missing dependency/data into the vLLM venv (see requirements.vllm.txt),
# or point OPENAI_HARMONY_VOCAB to the vocab file path.
if [[ -n "${OPENAI_HARMONY_VOCAB:-}" ]]; then
  export OPENAI_HARMONY_VOCAB
fi

# Prefer the vLLM CLI (OpenAI-compatible server).
# This avoids importing vllm inside the caller's Python env.
# Use exec so that this script's PID is replaced by the vLLM process.
exec "$VLLM_BIN" serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --disable-log-stats
