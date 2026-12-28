#!/usr/bin/env bash
# Runner wrapper for Xeon CPU flash_mla_sparse_fwd_cpu & dequantize_k_cache_paged_dsa_cpu benchmarks.
#
# Examples:
#   ./run.sh flash_mla
#   ./run.sh flash_mla --categories decode --verify
#   ./run.sh dequant
#   ./run.sh dequant --pattern sequential --tokens 16,128,512,2048
#   ./run.sh flash_mla --label base --save-json results/base.json
#   ./run.sh compare results/base.json results/opt.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

REPO_DIR="${REPO_DIR:-/home/mingfeima/sglang-mingfei}"
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "/home/mingfeima/.venv/bin/python" ]]; then
        PYTHON_BIN="/home/mingfeima/.venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi
if [[ -z "${BUILD_DIR+x}" && -d "/home/mingfeima/.build-cpu" ]]; then
    _CAND_SO="$(ls -t /home/mingfeima/.build-cpu/common_ops*.so 2>/dev/null | head -n1 || true)"
    _INST_SO="$("$PYTHON_BIN" -c 'import glob, os, sgl_kernel; print((glob.glob(os.path.join(os.path.dirname(sgl_kernel.__file__), "common_ops*.so")) or [""])[0])' 2>/dev/null || true)"
    if [[ -n "$_CAND_SO" && ( -z "$_INST_SO" || "$_CAND_SO" -nt "$_INST_SO" ) ]]; then
        BUILD_DIR="/home/mingfeima/.build-cpu"
    fi
fi

NTH="${NTH:-40}"
CORES="${CORES:-0-$((NTH - 1))}"
NUMA_NODE="${NUMA_NODE:-0}"

CMD="${1:-flash_mla}"
if [[ "$CMD" == "flash_mla" || "$CMD" == "dequant" || "$CMD" == "compare" || "$CMD" == "help" || "$CMD" == "-h" || "$CMD" == "--help" ]]; then
    shift || true
else
    CMD="flash_mla"
fi

if [[ "$CMD" == "compare" ]]; then
    exec "$PYTHON_BIN" "$SCRIPT_DIR/../bench_gdn/compare.py" "$@"
elif [[ "$CMD" == "flash_mla" ]]; then
    TARGET="$SCRIPT_DIR/bench_flash_mla.py"
elif [[ "$CMD" == "dequant" ]]; then
    TARGET="$SCRIPT_DIR/bench_dequant_k_cache.py"
else
    cat <<EOF
Usage: $0 <flash_mla|dequant|compare> [optional args...]

Examples:
  $0 flash_mla
  $0 flash_mla --categories decode --verify
  $0 dequant
  $0 dequant --pattern sequential --tokens 16,128,512,2048
  $0 flash_mla --label base --save-json results/base.json
  $0 compare results/base.json results/opt.json
EOF
    exit 0
fi

export REPO_DIR
export OMP_NUM_THREADS="$NTH"
export MKL_NUM_THREADS="$NTH"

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
    if [[ -n "$ALLOC_LIB" ]]; then
        export LD_PRELOAD="${ALLOC_LIB}${LD_PRELOAD:+:${LD_PRELOAD}}"
    fi
fi

if [[ "${LD_PRELOAD:-}" == *"tcmalloc"* ]]; then
    export TCMALLOC_RELEASE_RATE="${TCMALLOC_RELEASE_RATE:-0}"
elif [[ "${LD_PRELOAD:-}" == *"jemalloc"* ]]; then
    export MALLOC_CONF="${MALLOC_CONF:-oversize_threshold:1,background_thread:true,metadata_thp:auto,dirty_decay_ms:-1,muzzy_decay_ms:-1}"
fi

if [[ "${LD_PRELOAD:-}" == *"libiomp5"* ]]; then
    export KMP_AFFINITY="${KMP_AFFINITY:-granularity=fine,compact,1,0}"
    export KMP_BLOCKTIME="${KMP_BLOCKTIME:-1}"
else
    export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
    export OMP_PLACES="${OMP_PLACES:-cores}"
fi

PP="$REPO_DIR/python"
if [[ -n "${BUILD_DIR:-}" ]]; then
    PP="$PP:$REPO_DIR/python/sglang/kernels/aot/python:$BUILD_DIR"
fi
export PYTHONPATH="${PP}${PYTHONPATH:+:$PYTHONPATH}"

PREFIX=(taskset -c "$CORES")
if [[ -n "${NUMA_NODE:-}" ]] && command -v numactl >/dev/null 2>&1; then
    PREFIX=(numactl --membind="$NUMA_NODE" "${PREFIX[@]}")
fi

echo ">>> ${PREFIX[*]} OMP_NUM_THREADS=$NTH $PYTHON_BIN $TARGET $*" >&2
exec "${PREFIX[@]}" "$PYTHON_BIN" "$TARGET" "$@"
