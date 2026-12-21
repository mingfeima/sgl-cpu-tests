# Xeon CPU mHC Benchmark (GLM-5.3-Flash)

Focused, repeatable benchmark for SGLang Xeon CPU mHC kernels (`mhc_pre_cpu`, `mhc_post_cpu`, `mhc_fused_post_pre_cpu`) using GLM-5.3-Flash's actual dtype (`bfloat16` activations + `float32` mHC parameters) and serving shapes (`hc_mult=4`, `hidden_size=4096`, `sinkhorn_iters=20`).

## Covered Workloads (`shapes.py`)

- **Decode**:
  - `S = 1, 8, 16`: small-batch decode (hits Split-K `S <= 16`)
  - `S = 20`: `req=20, output_seq=1K` single step (no MTP)
  - `S = 32`: medium decode
  - `S = 80, 120`: `req=20` with MTP draft `K=3` / `K=5` verify
- **Prefill**:
  - `S = 256`: small chunked prefill (hits AMX-BF16x2 `S >= 128`)
  - `S = 1024, 2048, 4096`: `req=1, input_seq=1K / 2K / 4K`

## Usage

```bash
cd /home/mingfeima/sgl-cpu-tests/bench_mhc

./run.sh mhc

# Filter ops or token counts
./run.sh mhc --ops pre boundary --M 20,1024,2048,4096

# Skip eager baseline or enable numerical verification
./run.sh mhc --no-eager
./run.sh mhc --verify
```

## Optional A/B Comparison

```bash
./run.sh mhc --label base --save-json results/mhc_base.json
./run.sh mhc --label opt  --save-json results/mhc_opt.json
./run.sh compare results/mhc_base.json results/mhc_opt.json
```
