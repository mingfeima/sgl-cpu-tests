#!/usr/bin/env bash
# Runner wrapper for Xeon CPU Attention benchmarks (extend_attention_cpu & decode_attention_cpu).
#
# Usage:
#   ./run.sh extend [args...]
#   ./run.sh decode [args...]
#   ./run.sh all    [args...]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-/home/mingfeima/sglang-mingfei}"
BUILD_DIR="${BUILD_DIR:-/home/mingfeima/.build-cpu}"
PYTHON_BIN="${PYTHON_BIN:-/home/mingfeima/.venv-cpu/bin/python}"
NTH="${NTH:-40}"
CORES="${CORES:-0-$((NTH - 1))}"

CMD="${1:-all}"
shift || true

export OMP_NUM_THREADS="$NTH"
export MKL_NUM_THREADS="$NTH"

if [[ "${LD_PRELOAD:-}" != *"tcmalloc"* && "${LD_PRELOAD:-}" != *"jemalloc"* ]]; then
    for cand in \
        "$HOME/.local/lib/libtcmalloc.so.4" \
        "/usr/lib64/libtcmalloc.so.4" \
        "/usr/lib64/libtcmalloc_minimal.so.4" \
        "/usr/lib64/libjemalloc.so.2"; do
        if [[ -f "$cand" ]]; then
            export LD_PRELOAD="${cand}${LD_PRELOAD:+:${LD_PRELOAD}}"
            break
        fi
    done
fi
[[ "${LD_PRELOAD:-}" == *"tcmalloc"* ]] && export TCMALLOC_RELEASE_RATE="${TCMALLOC_RELEASE_RATE:-0}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"

PP="$REPO_DIR/python:$REPO_DIR/python/sglang/kernels/aot/python:$BUILD_DIR"
export PYTHONPATH="${PP}${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$CMD" == "extend" ]]; then
    exec taskset -c "$CORES" "$PYTHON_BIN" "$SCRIPT_DIR/bench_extend.py" "$@"
elif [[ "$CMD" == "decode" ]]; then
    exec taskset -c "$CORES" "$PYTHON_BIN" "$SCRIPT_DIR/bench_decode.py" "$@"
elif [[ "$CMD" == "all" ]]; then
    taskset -c "$CORES" "$PYTHON_BIN" "$SCRIPT_DIR/bench_extend.py" "$@"
    taskset -c "$CORES" "$PYTHON_BIN" "$SCRIPT_DIR/bench_decode.py" "$@"
else
    echo "Usage: $0 <extend|decode|all> [args...]"
    exit 1
fi
