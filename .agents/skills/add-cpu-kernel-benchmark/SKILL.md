---
name: add-cpu-kernel-benchmark
description: Conventions and template for adding or extending Xeon CPU operator benchmarks in sgl-cpu-tests (GEMM, MoE, Attention, Linear Attention / Mamba, Norm, Activation, etc.). Use when adding a new CPU kernel benchmark, adding new model shapes to an existing benchmark, or standardizing CPU benchmark scripts in /home/mingfeima/sgl-cpu-tests.
---

# Add CPU Kernel Benchmark (`sgl-cpu-tests`)

This skill defines the standard structure, UX, and measurement conventions for Xeon CPU operator benchmarks in `/home/mingfeima/sgl-cpu-tests`.

Reference implementation: `bench_moe_gemm/` (`shapes.py`, `common.py`, `bench_gemm.py`, `bench_moe.py`, `compare.py`, `run.sh`).

## Core Design Principles

1. **Zero-flag default invocation + optional `--models` / `--dtypes` / `--shapes` / `--M`**
   - Running `./run.sh <op>` with no extra arguments must run **all supported dtypes × all registered shapes** for that operator.
   - Support optional `--models`, `--dtypes`, `--shapes`, and `--M` accepting both space-separated (`--models gpt-oss-20b gemma4-26b-a4b`) and comma-separated (`--models gpt-oss-20b,gemma4-26b-a4b`) values. `--models` runs all shapes belonging to the matched model(s) and fails with the available model list if nothing matches.
   - Do **not** organize benchmarks by PR number (`--suite prXXXX`) or force `--phase decode|prefill` flags.
   - Optional flags (`--models`, `--dtypes`, `--shapes`, `--M`, `--warmup`, `--iters`, `--label`, `--save-json`) may exist for ad-hoc filtering or A/B recording, but must never be required.

2. **Simple shape tables (`shapes.py`)**
   - Organize shapes as **`[M]` + `[shape_dims, model_name, ...]`**:
     - `M` list uses `# decode` and `# prefill` as **comments only** (e.g. `1, 4, 16` for decode; `256, 512, 1024, 4096` for prefill).
     - Shape list carries the model name as metadata so adding a new model is a 1-line append.
   - Example:
     ```python
     OP_M_LIST = [
         # decode
         1, 4, 16,
         # prefill
         256, 512, 1024, 4096,
     ]

     # (dim1, dim2, ..., model_name)
     OP_SHAPES = [
         (2880, 2880, "gpt-oss-20b"),
         (4096, 2816, "gemma4-26b-a4b"),
     ]
     ```

3. **Include a reference baseline column**
   - Whenever a native PyTorch / oneDNN equivalent exists (e.g. `torch.matmul` BF16 for GEMM, `F.scaled_dot_product_attention` for Attention, eager PyTorch for Norm/Activation/Mamba), include it as the **first latency column** for direct comparison.

4. **Side-by-side table output with model column**
   - Print one row per `(shape, M)` with:
     - `Model` column (explicitly stating which model the shape comes from)
     - Compact shape column (e.g. `N x K` or `E/k/N/K` or `H/D/L`)
     - `M` (or batch/seq) column
     - One column per supported dtype / backend showing **median latency in ms** (3 decimals); print `n/a` when a shape does not satisfy a dtype's divisibility constraint (e.g. `K % 128 != 0` for `int4_g128`).
   - Print a single metadata header line (`Label`, `Threads`, `PyTorch`, `Ops` source, feature flags).

5. **Measurement & Correctness Hygiene**
   - Always run **warmup** iterations before timed iterations, under `torch.inference_mode()`.
   - Call `torch.set_num_interop_threads(1)` at startup.
   - Prepack/prepare weights **once per shape** and reuse across all `M` values (do not include weight packing in timed loops).
   - Check `torch.isfinite(out).all()` on every case to catch silent NaN/Inf regressions.
   - Default activation dtype is **BF16** (skip FP16 performance benchmarks unless explicitly requested).
   - Report **median** latency (and store `median_ms`, `p10_ms`, `min_ms`, `max_ms`, `mean_ms` in JSON when `--save-json` is passed).

6. **Cross-commit A/B compatibility**
   - Load ops via `load_cpu_ops()` (tries `sgl_kernel`, falls back to local CMake/Ninja `common_ops`).
   - Feature-detect new ops with `hasattr(torch.ops.sgl_kernel, ...)` and gracefully skip unsupported dtypes on older baseline commits instead of crashing.
   - Support `--label <name> --save-json <path>` and reuse `compare.py` to generate Markdown speedup tables across commits.

7. **Runner wrapper (`run.sh`)**
   - Pin cores (`taskset -c "$CORES"`, optional `numactl --membind="$NUMA_NODE"`).
   - Set `OMP_NUM_THREADS` / `MKL_NUM_THREADS` (default `NTH=40`, `CORES=0-39`).
   - Set OpenMP affinity automatically: `KMP_AFFINITY` / `KMP_BLOCKTIME` if `LD_PRELOAD` contains `libiomp5`, else `OMP_PROC_BIND=close OMP_PLACES=cores`.
   - Construct `PYTHONPATH="$REPO_DIR/python:$REPO_DIR/python/sglang/kernels/aot/python:$BUILD_DIR"`.

## Directory Layout for a New Operator Benchmark

Option A — Add to an existing operator family (e.g. a new model shape in `bench_moe_gemm/`):
1. Append the shape tuple to `shapes.py` (`GEMM_SHAPES` or `MOE_SHAPES`).
2. Run `./run.sh gemm` or `./run.sh moe` to verify no crashes, `n/a` handling is clean, and outputs are finite.

Option B — Create a new operator benchmark directory (e.g. `bench_<op>/`):
```text
bench_<op>/
├── shapes.py        # M/seq lists (# decode / # prefill comments) + shapes with model names
├── bench_<op>.py    # Runs all supported dtypes + PyTorch/oneDNN baseline, prints table
├── run.sh           # Wrapper: ./run.sh <op> [optional args] + ./run.sh compare ...
└── README.md        # Minimal usage + how to add shapes
```
Reuse `bench_moe_gemm/common.py` and `bench_moe_gemm/compare.py` (or share them via a top-level helper module if adding multiple directories).

## Verification Checklist

Before finishing a new or updated benchmark:
- [ ] `./run.sh <op>` runs end-to-end with zero extra arguments.
- [ ] Output table clearly shows `Model`, shape dimensions, `M`, baseline column (if applicable), and all supported dtypes.
- [ ] Warmup runs before timing; `torch.inference_mode()` and `torch.set_num_interop_threads(1)` are enabled.
- [ ] All outputs pass `torch.isfinite(out).all()`.
- [ ] `--save-json` works and `./run.sh compare a.json b.json` produces a clean Markdown table.
