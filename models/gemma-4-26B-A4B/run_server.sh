#!/usr/bin/env bash
set -euo pipefail

# Launch SGLang CPU server for INCModel4/gemma-4-26B-A4B-it-W4A16-AutoRound on Intel Xeon (TP=2).
# Model: https://huggingface.co/INCModel4/gemma-4-26B-A4B-it-W4A16-AutoRound
# Override any variable via environment, e.g.:
#   PORT=30056 SGLANG_CPU_OMP_THREADS_BIND="40-79|80-119" ./run_server.sh

export HF_HOME="${HF_HOME:-/localdisk3/mingfeima/huggingface}"
export SGLANG_USE_CPU_ENGINE=1
export TCMALLOC_RELEASE_RATE=0
export NO_PROXY="${NO_PROXY:+${NO_PROXY},}localhost,127.0.0.1"
export no_proxy="${no_proxy:+${no_proxy},}localhost,127.0.0.1"

export KMP_BLOCKTIME="${KMP_BLOCKTIME:-1}"
export KMP_TPAUSE="${KMP_TPAUSE:-0}"
export KMP_FORKJOIN_BARRIER_PATTERN="${KMP_FORKJOIN_BARRIER_PATTERN:-dist,dist}"
export KMP_PLAIN_BARRIER_PATTERN="${KMP_PLAIN_BARRIER_PATTERN:-dist,dist}"
export KMP_REDUCTION_BARRIER_PATTERN="${KMP_REDUCTION_BARRIER_PATTERN:-dist,dist}"

MODEL_PATH="${MODEL_PATH:-INCModel4/gemma-4-26B-A4B-it-W4A16-AutoRound}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30056}"
TP_SIZE="${TP_SIZE:-2}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.5}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-64}"
ENABLE_TORCH_COMPILE="${ENABLE_TORCH_COMPILE:-1}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
DECODE_GRAPH_BS="${DECODE_GRAPH_BS:-[3]}"
PREFILL_GRAPH_BS="${PREFILL_GRAPH_BS:-[2048,4096]}"
export SGLANG_CPU_OMP_THREADS_BIND="${SGLANG_CPU_OMP_THREADS_BIND:-40-79|80-119}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
  if [[ -x "/home/mingfeima/.venv/bin/python" ]]; then
    PYTHON_BIN="/home/mingfeima/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

preloads=()
for p in \
  "${CONDA_PREFIX:-}/lib/libtcmalloc.so.4" \
  "/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4" \
  "/lib/x86_64-linux-gnu/libtcmalloc.so.4"; do
  if [[ -f "${p}" ]]; then
    preloads+=("${p}")
    break
  fi
done
for p in \
  "/home/mingfeima/.venv/lib/libiomp5.so" \
  "${CONDA_PREFIX:-}/lib/libiomp5.so"; do
  if [[ -f "${p}" ]]; then
    preloads+=("${p}")
    break
  fi
done
if [[ ${#preloads[@]} -gt 0 ]]; then
  export LD_PRELOAD="$(IFS=:; echo "${preloads[*]}")${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

GRAPH_CONFIG="{\"decode\":{\"backend\":\"full\",\"bs\":${DECODE_GRAPH_BS}},\"prefill\":{\"backend\":\"full\",\"bs\":${PREFILL_GRAPH_BS}}}"

cmd=(
  "${PYTHON_BIN}" -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --trust-remote-code
  --device cpu
  --dtype bfloat16
  --tp "${TP_SIZE}"
  --host "${HOST}"
  --port "${PORT}"
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --max-running-requests "${MAX_RUNNING_REQUESTS}"
  --disable-radix-cache
  --disable-overlap-schedule
  --attention-backend intel_amx
  --cuda-graph-config "${GRAPH_CONFIG}"
)

if [[ "${ENABLE_TORCH_COMPILE}" == "1" ]]; then
  cmd+=(--enable-torch-compile)
fi

if [[ "${LANGUAGE_MODEL_ONLY}" == "1" ]]; then
  cmd+=(--language-model-only)
fi

if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  extra=( ${EXTRA_ARGS} )
  cmd+=("${extra[@]}")
fi

echo "Launching gemma-4-26B-A4B-it-W4A16-AutoRound CPU server:"
printf '  %q' "${cmd[@]}"
echo ""
exec "${cmd[@]}"
