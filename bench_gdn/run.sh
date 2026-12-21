#!/usr/bin/env bash
# Runner wrapper for the Xeon CPU GDN (Qwen3.5) & KDA (GLM-5.3-Flash) benchmark suite.
#
# Environment variables (all optional, sensible defaults):
#   REPO_DIR      Path to sglang checkout (default: /home/mingfeima/sglang-mingfei)
#   BUILD_DIR     Path to CMake/Ninja build dir containing common_ops*.so
#                 (default: /home/mingfeima/.build-cpu if present)
#   PYTHON_BIN    Python interpreter (default: /home/mingfeima/.venv-cpu/bin/python or .venv)
#   NTH           Thread count / OMP_NUM_THREADS (default: 40)
#   CORES         CPU core list for taskset (default: 0-$((NTH-1)))
#   NUMA_NODE     NUMA node for `numactl --membind=$NUMA_NODE` (default: 0)
#   LD_PRELOAD    Optional preload (e.g. libiomp5.so:libtcmalloc.so)
#
# Examples:
#   ./run.sh gdn
#   ./run.sh gdn --ops gdn_prefill kda_prefill --T 1024,2048,4096,8192
#   ./run.sh gdn --label main --save-json results/gdn_main.json
#   ./run.sh compare results/gdn_main.json results/gdn_opt.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REPO_DIR="${REPO_DIR:-/home/mingfeima/sglang-mingfei}"
if [[ -z "${BUILD_DIR:-}" && -d "/home/mingfeima/.build-cpu" ]]; then
    BUILD_DIR="/home/mingfeima/.build-cpu"
fi
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "/home/mingfeima/.venv-cpu/bin/python" ]]; then
        PYTHON_BIN="/home/mingfeima/.venv-cpu/bin/python"
    elif [[ -x "/home/mingfeima/.venv/bin/python" ]]; then
        PYTHON_BIN="/home/mingfeima/.venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi

NTH="${NTH:-40}"
CORES="${CORES:-0-$((NTH - 1))}"
NUMA_NODE="${NUMA_NODE:-0}"

CMD="${1:-help}"
shift || true

if [[ "$CMD" == "compare" ]]; then
    exec "$PYTHON_BIN" "$SCRIPT_DIR/compare.py" "$@"
elif [[ "$CMD" == "gdn" ]]; then
    TARGET="$SCRIPT_DIR/bench_gdn.py"
else
    cat <<EOF
Usage: $0 <gdn|compare> [optional args...]

Examples:
  $0 gdn
  $0 gdn --ops gdn_prefill kda_prefill --T 1024,2048,4096,8192
  $0 gdn --label main --save-json results/gdn_main.json
  $0 compare results/gdn_main.json results/gdn_opt.json
EOF
    exit 0
fi

export REPO_DIR
export OMP_NUM_THREADS="$NTH"
export MKL_NUM_THREADS="$NTH"

# Require libtcmalloc or libjemalloc to avoid glibc mmap/trim page-fault jitter.
if [[ "${LD_PRELOAD:-}" != *"tcmalloc"* && "${LD_PRELOAD:-}" != *"jemalloc"* ]]; then
    ALLOC_LIB=""
    for cand in \
        "${CONDA_PREFIX:+${CONDA_PREFIX}/lib/libtcmalloc.so.4}" \
        "$HOME/.local/lib/libtcmalloc.so.4" \
        "$HOME/.local/lib/libtcmalloc_minimal.so.4" \
        "/usr/lib64/libtcmalloc.so.4" \
        "/usr/lib64/libtcmalloc_minimal.so.4" \
        "/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4" \
        "/lib/x86_64-linux-gnu/libtcmalloc.so.4" \
        "/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4" \
        "$HOME/.local/lib/libjemalloc.so" \
        "$HOME/packages/jemalloc-5.3.0/lib/libjemalloc.so" \
        "/usr/lib64/libjemalloc.so.2" \
        "/usr/lib/x86_64-linux-gnu/libjemalloc.so.2"; do
        if [[ -n "$cand" && -f "$cand" ]]; then
            ALLOC_LIB="$cand"
            break
        fi
    done
    if [[ -z "$ALLOC_LIB" ]]; then
        echo "ERROR: libtcmalloc or libjemalloc is required to avoid allocator jitter, but none was found." >&2
        echo "Install gperftools/jemalloc into \$HOME/.local/lib or set LD_PRELOAD=/path/to/libtcmalloc.so.4" >&2
        exit 1
    fi
    export LD_PRELOAD="${ALLOC_LIB}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

if [[ "${LD_PRELOAD:-}" == *"tcmalloc"* ]]; then
    export TCMALLOC_RELEASE_RATE="${TCMALLOC_RELEASE_RATE:-0}"
elif [[ "${LD_PRELOAD:-}" == *"jemalloc"* ]]; then
    export MALLOC_CONF="${MALLOC_CONF:-oversize_threshold:1,background_thread:true,metadata_thp:auto,dirty_decay_ms:-1,muzzy_decay_ms:-1}"
fi

# Match OpenMP affinity to whichever runtime is preloaded
if [[ "${LD_PRELOAD:-}" == *"libiomp5"* ]]; then
    export KMP_AFFINITY="${KMP_AFFINITY:-granularity=fine,compact,1,0}"
    export KMP_BLOCKTIME="${KMP_BLOCKTIME:-1}"
else
    export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
    export OMP_PLACES="${OMP_PLACES:-cores}"
fi

PP="$REPO_DIR/python:$REPO_DIR/python/sglang/kernels/aot/python"
if [[ -n "${BUILD_DIR:-}" ]]; then
    PP="$PP:$BUILD_DIR"
fi
export PYTHONPATH="${PP}${PYTHONPATH:+:$PYTHONPATH}"

PREFIX=(taskset -c "$CORES")
if [[ -n "${NUMA_NODE:-}" ]] && command -v numactl >/dev/null 2>&1; then
    PREFIX=(numactl --membind="$NUMA_NODE" "${PREFIX[@]}")
fi

echo ">>> ${PREFIX[*]} OMP_NUM_THREADS=$NTH $PYTHON_BIN $TARGET $*" >&2
exec "${PREFIX[@]}" "$PYTHON_BIN" "$TARGET" "$@"
