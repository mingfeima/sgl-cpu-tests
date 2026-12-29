#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NTH="${NTH:-40}"
CORES="${CORES:-40-79}"

export OMP_NUM_THREADS="$NTH"
export MKL_NUM_THREADS="$NTH"
export KMP_BLOCKTIME="${KMP_BLOCKTIME:-1}"
export KMP_TPAUSE="${KMP_TPAUSE:-0}"
export KMP_FORKJOIN_BARRIER_PATTERN="${KMP_FORKJOIN_BARRIER_PATTERN:-dist,dist}"
export KMP_PLAIN_BARRIER_PATTERN="${KMP_PLAIN_BARRIER_PATTERN:-dist,dist}"
export KMP_REDUCTION_BARRIER_PATTERN="${KMP_REDUCTION_BARRIER_PATTERN:-dist,dist}"
export TCMALLOC_RELEASE_RATE="${TCMALLOC_RELEASE_RATE:-0}"

PYTHON_BIN="${PYTHON_BIN:-/home/mingfeima/.venv/bin/python}"

preloads=()
if [[ "${LD_PRELOAD:-}" != *"tcmalloc"* && "${LD_PRELOAD:-}" != *"jemalloc"* ]]; then
    for cand in \
        "$HOME/.local/lib/libtcmalloc.so.4" \
        "/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4" \
        "/lib/x86_64-linux-gnu/libtcmalloc.so.4" \
        "/usr/lib64/libtcmalloc.so.4"; do
        if [[ -f "$cand" ]]; then
            preloads+=("$cand")
            break
        fi
    done
fi
if [[ "${LD_PRELOAD:-}" != *"libiomp5"* ]]; then
    for cand in "/home/mingfeima/.venv/lib/libiomp5.so"; do
        if [[ -f "$cand" ]]; then
            preloads+=("$cand")
            break
        fi
    done
fi
if [[ ${#preloads[@]} -gt 0 ]]; then
    export LD_PRELOAD="$(IFS=:; echo "${preloads[*]}")${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/bench_small_ops.py" --bind "$CORES" "$@"
