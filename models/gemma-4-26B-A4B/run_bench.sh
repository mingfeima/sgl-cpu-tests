#!/usr/bin/env bash
set -euo pipefail

# Benchmark serving + optional single-request 2048-token prefill latency
# against a running gemma-4-26B-A4B-it-W4A16-AutoRound SGLang CPU server.
# Override any variable via environment, e.g.:
#   PORT=30056 INPUT_LEN=2048 OUTPUT_LEN=2048 CONCURRENCY=3 ./run_bench.sh

export HF_HOME="${HF_HOME:-/localdisk3/mingfeima/huggingface}"
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}localhost,127.0.0.1"
export no_proxy="${no_proxy:+${no_proxy},}localhost,127.0.0.1"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30056}"
MODEL_PATH="${MODEL_PATH:-INCModel4/gemma-4-26B-A4B-it-W4A16-AutoRound}"
INPUT_LEN="${INPUT_LEN:-2048}"
OUTPUT_LEN="${OUTPUT_LEN:-2048}"
CONCURRENCY="${CONCURRENCY:-3}"
WARMUP_REQUESTS="${WARMUP_REQUESTS:-3}"
NUM_PROMPTS="${NUM_PROMPTS:-3}"
SEED="${SEED:-42}"
RUN_PREFILL_PROBE="${RUN_PREFILL_PROBE:-1}"
OUTPUT_FILE="${OUTPUT_FILE:-}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "/home/mingfeima/.venv/bin/python" ]]; then
    PYTHON_BIN="/home/mingfeima/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

cmd=(
  "${PYTHON_BIN}" -m sglang.benchmark.serving
  --backend sglang
  --host "${HOST}"
  --port "${PORT}"
  --model "${MODEL_PATH}"
  --dataset-name random-ids
  --random-input "${INPUT_LEN}"
  --random-output "${OUTPUT_LEN}"
  --random-range-ratio 1.0
  --warmup-requests "${WARMUP_REQUESTS}"
  --num-prompts "${NUM_PROMPTS}"
  --max-concurrency "${CONCURRENCY}"
  --seed "${SEED}"
)

if [[ -n "${OUTPUT_FILE}" ]]; then
  cmd+=(--output-file "${OUTPUT_FILE}")
fi

echo "=== [1] Serving Benchmark (BS=${CONCURRENCY}, IN=${INPUT_LEN}, OUT=${OUTPUT_LEN}) ==="
"${cmd[@]}"

if [[ "${RUN_PREFILL_PROBE}" == "1" ]]; then
  echo ""
  echo "=== [2] Exact ${INPUT_LEN}-token Single-Request Prefill Probe (/generate, max_new_tokens=1) ==="
  "${PYTHON_BIN}" - "${HOST}" "${PORT}" "${INPUT_LEN}" <<'PY'
import json
import sys
import time
import urllib.request

host, port, in_len = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
url = f"http://{host}:{port}/generate"
times = []
for i in range(4):
    payload = {
        "input_ids": [100 + (j % 5000) for j in range(in_len)],
        "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    prompt_tokens = data.get("meta_info", {}).get("prompt_tokens", in_len)
    print(f"  iter {i}: {dt_ms:.1f} ms  ({prompt_tokens / (dt_ms / 1000.0):.1f} tok/s, prompt_tokens={prompt_tokens})")
    if i > 0:
        times.append(dt_ms)
mean_ms = sum(times) / len(times)
print(f"  mean (iters 1..3): {mean_ms:.1f} ms  ({in_len / (mean_ms / 1000.0):.1f} tok/s)")
PY
fi
