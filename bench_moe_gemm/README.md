# Xeon CPU MoE & GEMM Benchmark

Simple, repeatable benchmark for SGLang Xeon CPU GEMM & MoE kernels.

## Usage

```bash
cd /home/mingfeima/sgl-cpu-tests/bench_moe_gemm

./run.sh gemm
./run.sh moe

# Optional: filter models / dtypes / shapes / M (space- or comma-separated)
./run.sh gemm --models gpt-oss-20b
./run.sh moe  --models gpt-oss-20b,gemma4-26b-a4b
./run.sh gemm --dtypes bf16 fp8 --shapes 4096x4096,2880x2880 --M 1,16,512
./run.sh moe  --dtypes bf16,fp8,mxfp4 --shapes 128/8/704/2816 --M 1,16,256
```

- `gemm` runs all supported dtypes by default (`onednn_bf16` via `torch.matmul`, `bf16`, `int8`, `fp8`, `mxfp4`, `int4_g32`, `int4_g128`) across `[M] × [N, K]`.
- `moe` runs all supported dtypes by default (`bf16`, `int8`, `fp8`, `mxfp4`, `int4_g32`, `int4_g128`) across `[M] × [E, topk, N, K]`.
- `mxfp4` automatically uses `MXFP4_W4A8_INT8` when supported (PR #57155+ default) and falls back to `MXFP4_W4A16` on older builds (or with `SGLANG_ENABLE_CPU_MXFP4_W4A8=0`).
- Every case runs warmup iterations before timing (median ms).

## Adding Shapes / Models

Edit `shapes.py` and append a tuple to `GEMM_SHAPES` or `MOE_SHAPES` (decode/prefill M values and model names are plain lists/annotations there).

## Optional A/B Comparison

```bash
./run.sh gemm --label main --save-json results/gemm_main.json
./run.sh gemm --label opt  --save-json results/gemm_opt.json
./run.sh compare results/gemm_main.json results/gemm_opt.json
```
