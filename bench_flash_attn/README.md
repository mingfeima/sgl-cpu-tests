# Xeon CPU `flash_attn_varlen_func` Benchmark

Benchmarks `torch.ops.sgl_kernel.flash_attn_varlen_func` (BF16 AMX) against PyTorch
`F.scaled_dot_product_attention` across real model workloads:

- **VLM Vision / Audio Encoders** (`VisionAMXAttention`): Qwen2.5-VL ViT (window + full), Qwen3-VL / Qwen3.5 / MoonViT, SigLIP2 ViT, Qwen3-ASR Audio Encoder
- **Diffusion DiT** (`AMXAttentionBackend`): Qwen-Image, FLUX, Wan Video DiT
- **Causal / GQA / Asymmetric `D != Dv`**: Llama3 GQA, DeepSeek MLA

## Usage

```bash
# Run all shapes (zero-flag default)
./run.sh flash_attn

# Filter by category or model, with accuracy check vs SDPA
./run.sh flash_attn --categories vision --verify
./run.sh flash_attn --models qwen3-vl-vit flux-dit

# Save baseline / optimized JSON and compare
./run.sh flash_attn --label base --save-json results/base.json
./run.sh flash_attn --label opt  --save-json results/opt.json
./run.sh compare results/base.json results/opt.json
```

## Adding a new model shape

Append a `FlashAttnCase(...)` entry to `shapes.py`.
