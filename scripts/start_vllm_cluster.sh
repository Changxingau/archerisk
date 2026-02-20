#!/usr/bin/env bash
set -euo pipefail

# Launch THREE local vLLM servers (one model per process) using
# scripts/start_vllm_server.sh and configs/vllm_endpoints.yaml.
#
# Why this exists:
# - The runner supports multi-model sweeps via multiple OpenAI-compatible endpoints.
# - ACISP camera-ready setup uses exactly 3 open-source models.
# - This script makes it 1-command to boot all 3 servers.
#
# Usage:
#   ./scripts/start_vllm_cluster.sh \
#       --cfg ./configs/vllm_endpoints.yaml \
#       --logs ./runs/vllm_logs
#
# It writes:
#   <logs>/<name>.log  (server stdout/stderr)
#   <logs>/<name>.pid  (PID)

CFG=./configs/vllm_endpoints.yaml
LOGS=./runs/vllm_logs
WAIT_S=300
POLL_S=2

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cfg) CFG="$2"; shift 2;;
    --logs) LOGS="$2"; shift 2;;
    --wait) WAIT_S="$2"; shift 2;;
    --poll) POLL_S="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

mkdir -p "$LOGS"

# Auto-detect vLLM binary (prefer dedicated .venv_vllm)
if [[ -z "${VLLM_BIN:-}" ]]; then
  if [[ -x "$(pwd)/.venv_vllm/bin/vllm" ]]; then
    export VLLM_BIN="$(pwd)/.venv_vllm/bin/vllm"
  fi
fi

echo "[start_vllm_cluster] Using VLLM_BIN=${VLLM_BIN:-vllm}" >&2


export CFG LOGS WAIT_S POLL_S
python - <<'PY'
import os, sys, time
import yaml
from urllib.parse import urlparse

cfg_path = os.environ.get('CFG')
logs = os.environ.get('LOGS')
wait_s = int(os.environ.get('WAIT_S'))
poll_s = float(os.environ.get('POLL_S'))

with open(cfg_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f) or {}
models = cfg.get('models', [])
if len(models) != 3:
    raise SystemExit(f"Expected exactly 3 models in {cfg_path}, got {len(models)}")

# Start servers
for m in models:
    name = str(m['name'])
    hf_model = str(m.get('hf_model') or m.get('model') or name)
    served = str(m.get('served_name') or m.get('model') or name)
    base_url = str(m['base_url']).rstrip('/')
    u = urlparse(base_url)
    host = u.hostname or '0.0.0.0'
    port = int(u.port or 8000)
    tp = int(m.get('tp', 1))
    gpu_util = float(m.get('gpu_util', 0.90))

    pid_path = os.path.join(logs, f"{name}.pid")
    log_path = os.path.join(logs, f"{name}.log")

    # Skip if already running
    if os.path.exists(pid_path):
        try:
            pid = int(open(pid_path, 'r').read().strip())
            os.kill(pid, 0)
            print(f"[start_vllm_cluster] {name}: already running (pid={pid})")
            continue
        except Exception:
            pass

    cmd = (
        f"./scripts/start_vllm_server.sh "
        f"--model '{hf_model}' "
        f"--served-name '{served}' "
        f"--host 0.0.0.0 "
        f"--port {port} "
        f"--tp {tp} "
        f"--gpu-util {gpu_util}"
    )
    # Start in background and record pid
    sh = f"(cd . && nohup {cmd} > '{log_path}' 2>&1 & echo $! > '{pid_path}')"
    os.system(sh)
    pid = open(pid_path, 'r').read().strip()
    print(f"[start_vllm_cluster] started {name} (pid={pid}) on {base_url}  |  hf_model={hf_model} served={served}")

# Wait for readiness
import requests

def healthy(url: str) -> bool:
    try:
        r = requests.get(url.rstrip('/') + '/v1/models', timeout=3)
        return r.status_code == 200
    except Exception:
        return False

t0 = time.time()
pending = []
for m in models:
    pending.append((m['name'], str(m['base_url']).rstrip('/')))

while pending and (time.time() - t0) < wait_s:
    still = []
    for name, url in pending:
        if healthy(url):
            print(f"[start_vllm_cluster] ready: {name} @ {url}")
        else:
            still.append((name, url))
    pending = still
    if pending:
        time.sleep(poll_s)

if pending:
    print("[start_vllm_cluster] ERROR: some servers did not become ready:")
    for name, url in pending:
        print(f"  - {name} @ {url}")
    print(f"Check logs in: {logs}")
    raise SystemExit(2)

print(f"[start_vllm_cluster] All servers ready. Logs: {logs}")
PY

