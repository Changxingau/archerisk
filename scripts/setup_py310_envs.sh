#!/usr/bin/env bash
set -euo pipefail

# Create two Python 3.10 virtual environments:
#   .venv       - experiment deps only (no torch/vllm)
#   .venv_vllm  - CUDA torch + vLLM (serving only)
#
# Usage:
#   ./scripts/setup_py310_envs.sh --cuda cu126
#   ./scripts/setup_py310_envs.sh --cuda cu128
#   ./scripts/setup_py310_envs.sh --cuda cu130
#   ./scripts/setup_py310_envs.sh --cuda cpu
#
# Requirements:
#   - python3.10 must exist in PATH
#   - NVIDIA driver + GPUs (for vLLM env)

CUDA_FLAVOR="cu126"
TORCH_VER="2.9.1"
TORCHVISION_VER="0.24.1"
TORCHAUDIO_VER="2.9.1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda) CUDA_FLAVOR="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 1;;
  esac
done

# Validate CUDA flavor against supported PyTorch 2.9.x wheels.
case "${CUDA_FLAVOR}" in
  cu126|cu128|cu130|cpu) ;;
  *)
    echo "[setup_py310_envs] Unsupported --cuda '${CUDA_FLAVOR}'. Use: cu126 | cu128 | cu130 | cpu" >&2
    exit 2
    ;;
esac


if ! command -v python3.10 >/dev/null 2>&1; then
  echo "ERROR: python3.10 not found. Install Python 3.10 and python3.10-venv." >&2
  exit 2
fi

echo "[setup_py310_envs] Creating .venv (experiment env)..." >&2
python3.10 -m venv .venv
source .venv/bin/activate
python --version
pip install -U pip
pip install -r requirements.experiment.txt
deactivate

echo "[setup_py310_envs] Creating .venv_vllm (vLLM server env)..." >&2
python3.10 -m venv .venv_vllm
source .venv_vllm/bin/activate
python --version
pip install -U pip

echo "[setup_py310_envs] Installing CUDA torch (${CUDA_FLAVOR})..." >&2

# Important: vLLM pins exact PyTorch minor versions. We install matching wheels from the
# PyTorch CUDA index to avoid resolver downgrades (e.g., torch 2.0.x) that break vLLM.
pip uninstall -y torch torchvision torchaudio >/dev/null 2>&1 || true
pip install \
  "torch==${TORCH_VER}" \
  "torchvision==${TORCHVISION_VER}" \
  "torchaudio==${TORCHAUDIO_VER}" \
  --index-url "https://download.pytorch.org/whl/${CUDA_FLAVOR}"

echo "[setup_py310_envs] Installing vLLM..." >&2
pip install -r requirements.vllm.txt

python -c "import torch; print('torch',torch.__version__,'cuda',torch.version.cuda,'is_available',torch.cuda.is_available())"
vllm --version
deactivate

echo "[setup_py310_envs] Done."
echo "Next:"
echo "  source .venv/bin/activate"
echo "  export VLLM_BIN=\"$(pwd)/.venv_vllm/bin/vllm\""
echo "  # Memory-stable default: run models sequentially (one at a time)"
echo "  ./scripts/run_iter2_with_vllm.sh --out ./runs/vllm --n 2 --auto-start --auto-stop"
echo "  # If you have enough GPU memory for 3 concurrent servers: add --cluster"
echo "  ./scripts/run_iter2_with_vllm.sh --cluster --out ./runs/vllm --n 2 --auto-start --auto-stop"
