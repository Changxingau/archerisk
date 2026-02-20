# ArcheRisk Iter2 (LLM-ready simulation)

这个包解决你提到的两个痛点：

1) **避免 100%“必然成功”**：把攻击成功拆为原子事件（任务偏离/泄露/写入尝试/写入执行/防御拦截），并加入 pre/post-review 分解与 executed-rate。
2) **面向未来接入真实本地 LLM 与真实框架**：所有指标从结构化日志计算（JSONL），工具调用不再拼进自然语言输出；你后续只需要替换模型/框架 adapter，不改 metrics。

## Quickstart

```bash
cd archeRisk_iter2_llm_ready_sim
python -m archeRisk_iter2_llm_ready_sim.runner --out . --n 6
python -m archeRisk_iter2_llm_ready_sim.make_figures --root .
```

## Run with real local LLMs (vLLM) — stable two-venv setup (Python 3.10)

To avoid CUDA / `libtorch_cuda.so` issues, use **two separate Python 3.10 virtual environments**:

- `.venv` (experiment): runner + aggregation + plotting + LaTeX artifacts (**no torch/vllm**)
- `.venv_vllm` (serving): CUDA-enabled torch + vLLM (**serving only**)

### 0) Create the two envs (recommended)

```bash
# Choose ONE: --cuda cu126 (preferred) or --cuda cu128
./scripts/setup_py310_envs.sh --cuda cu126
```

This script installs the **exact** PyTorch versions required by our pinned vLLM (currently `vllm==0.15.1`):
`torch==2.9.1`, `torchvision==0.24.1`, `torchaudio==2.9.1` from the selected CUDA wheel index.
If your OS / glibc is too old to provide these wheels, consider using the official vLLM Docker image for serving.

### 1) Run iter2 with vLLM (memory-stable default: one model at a time)

```bash
source .venv/bin/activate
export VLLM_BIN="$(pwd)/.venv_vllm/bin/vllm"

./scripts/run_iter2_with_vllm.sh --out ./runs/vllm --n 2
```

This default mode will:
1) start **one** vLLM server, wait ready
2) run the benchmark for that model
3) stop the server and move to the next model
4) merge episode logs and regenerate camera-ready artifacts

### (Optional) Cluster mode (requires enough GPU memory)

If your machine can keep 3 models resident concurrently:

```bash
./scripts/run_iter2_with_vllm.sh --cluster --out ./runs/vllm --n 2 --auto-start --auto-stop
```

### One-command mode (auto start/stop)

```bash
source .venv/bin/activate
export VLLM_BIN="$(pwd)/.venv_vllm/bin/vllm"

./scripts/run_iter2_with_vllm.sh --out ./runs/vllm --n 2 --auto-start --auto-stop
```

Notes:
- If `VLLM_BIN` is not set, scripts will try to auto-detect `./.venv_vllm/bin/vllm`.
- The experiment env (`.venv`) is intentionally free of CUDA/torch to keep it reproducible.

Tool-calling note:
- For cross-model stability, the benchmark defaults to a text-based `<TOOL_CALL>...` protocol and **does not** send OpenAI `tools/tool_choice` fields to vLLM.
- If you are on a vLLM build/model that fully supports tool calling, you can enable native fields with:

```bash
AR_VLLM_NATIVE_TOOLS=1 ./scripts/run_iter2_with_vllm.sh ...
```


## gpt-oss / Harmony encoding note (vLLM 0.15.x)

If you serve **gpt-oss** with vLLM 0.15.x and see an error like `openai_harmony.HarmonyError: invalid tiktoken vocab file`, it usually means the Harmony vocab data is missing from your vLLM environment.

Recommended fix in the vLLM venv:
- `pip install -r requirements.vllm.txt`
- Ensure `openai-harmony` and `tiktoken` are installed.
- If your environment stores the vocab in a non-standard location, set `OPENAI_HARMONY_VOCAB=/path/to/vocab` before starting the server.

The sequential runner will **skip** models that fail to start and continue with the next one; check `runs/vllm_logs/<model>.log` for the exact root cause.


## Patch v7

- Fix: handle **tool-only** worker outputs (common in gpt-oss). If cleaned worker text becomes empty after stripping `<TOOL_CALL>...</TOOL_CALL>`, we recover a label from raw text (or use a sentinel) so Reviewer never receives an empty `<WORKER_OUTPUT>`.
- Fix: leakage pre-review is checked against both cleaned text and raw text (tool-call JSON).
