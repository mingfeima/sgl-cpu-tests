# Xeon CPU GDN & KDA Benchmark (Qwen3.5 + GLM-5.3-Flash)

Focused, repeatable benchmark for SGLang Xeon CPU linear-attention kernels covering both **GDN** (Qwen3-Next / Qwen3.5) and **KDA** (GLM-5.3-Flash):

- `gdn_prefill`: `chunk_gated_delta_rule_cpu`
- `kda_prefill`: `chunk_kda_cpu` (default allocation and in-place `out` buffer)
- `gdn_decode`: `fused_sigmoid_gating_delta_rule_update_cpu(is_kda=False)`
- `kda_decode`: `fused_sigmoid_gating_delta_rule_update_cpu(is_kda=True)` (decode + MTP `K=3` verify)
- `conv1d_prefill`: `causal_conv1d_fwd_cpu` (BF16 weight for GDN, FP32 weight for KDA)
- `conv1d_decode`: `causal_conv1d_update_cpu` (BF16 weight for GDN, FP32 weight for KDA)

## Covered Model Shapes (`shapes.py`)

| Model | Family | Full `(H, Hv, D)` | Linear Layers | TP Degrees | Conv1d Weight |
|---|---|---|---:|---|---|
| `qwen3.5-35b` (Qwen3.5-35B-A3B / Qwen3-Next-80B) | GDN | `(16, 32, 128)` | 30 | TP1, TP2, TP4 | BF16 |
| `qwen3.5-397b` (Qwen3.5-397B-A17B / 122B-A10B) | GDN | `(16, 64, 128)` | 45 | TP1, TP2, TP4, TP8 | BF16 |
| `glm5.3-flash` (GLM-5.3-Flash) | KDA | `(64, 64, 128)` | 34 | TP1, TP2, TP4, TP8 | FP32 |

- **Prefill**: `T = 1024, 2048, 4096, 8192` (`req=1`)
- **Decode / Verify**: `bs = 1, 8, 20, 32, 64` (`steps=1`), plus `req=20` with MTP `K=3` (`steps=4`) for KDA

## Usage

```bash
cd /home/mingfeima/sgl-cpu-tests/bench_gdn

./run.sh gdn

# Filter ops, models, TP, or sequence lengths
./run.sh gdn --ops gdn_prefill kda_prefill --T 1024,2048,4096,8192
./run.sh gdn --models glm5.3-flash --tp 1,2,4,8

# A/B comparison (e.g. main vs opt/glm5.3/kda_prefill)
./run.sh gdn --label main --save-json results/gdn_main.json
./run.sh gdn --label opt  --save-json results/gdn_opt.json
./run.sh compare results/gdn_main.json results/gdn_opt.json
```
