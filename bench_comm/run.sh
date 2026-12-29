#!/usr/bin/env bash
# Runner wrapper for Xeon CPU SHM communication benchmarks.
#
# Examples:
#   ./run.sh                                          # TP=2 same-socket cross-SNC (40-79|80-119)
#   ./run.sh --bind "0-39|120-159"                    # TP=2 cross-socket (Socket 0 vs Socket 1)
#   ./run.sh --tp 4 --bind "0-39|40-79|80-119|120-159"
#   ./run.sh --op allreduce_gemma_norm --filter gemma4
#   ./run.sh --label main --save-json results/main_tp2_snc.json
#   ./run.sh --compare results/main_tp2_snc.json results/opt_tp2_snc.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export KMP_BLOCKTIME="${KMP_BLOCKTIME:-1}"
export KMP_TPAUSE="${KMP_TPAUSE:-0}"
export KMP_FORKJOIN_BARRIER_PATTERN="${KMP_FORKJOIN_BARRIER_PATTERN:-dist,dist}"
export KMP_PLAIN_BARRIER_PATTERN="${KMP_PLAIN_BARRIER_PATTERN:-dist,dist}"
export KMP_REDUCTION_BARRIER_PATTERN="${KMP_REDUCTION_BARRIER_PATTERN:-dist,dist}"
export TCMALLOC_RELEASE_RATE="${TCMALLOC_RELEASE_RATE:-0}"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -x "/home/mingfeima/.venv/bin/python" ]]; then
        PYTHON_BIN="/home/mingfeima/.venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi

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
    for cand in \
        "/home/mingfeima/.venv/lib/libiomp5.so" \
        "${CONDA_PREFIX:-}/lib/libiomp5.so"; do
        if [[ -n "$cand" && -f "$cand" ]]; then
            preloads+=("$cand")
            break
        fi
    done
fi
if [[ ${#preloads[@]} -gt 0 ]]; then
    export LD_PRELOAD="$(IFS=:; echo "${preloads[*]}")${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/bench_comm.py" "$@"
