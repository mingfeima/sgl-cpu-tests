"""Shape tables for Xeon CPU flash_attn_varlen_func benchmarks.

Covers real-world callers of `torch.ops.sgl_kernel.flash_attn_varlen_func` on CPU:
  1. VLM Vision / Audio Encoders (`VisionAMXAttention` in srt/layers/attention/vision.py)
  2. Multimodal Generation / Diffusion DiT (`AMXAttentionBackend` in multimodal_gen)
  3. Causal / GQA varlen prefill shapes (including asymmetric head_dim != head_dim_v)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FlashAttnCase:
    name: str
    model: str
    category: str  # "vision", "dit", "causal_gqa"
    seqlens_q: tuple[int, ...]
    seqlens_k: tuple[int, ...]
    num_heads: int
    num_heads_kv: int
    head_dim: int
    head_dim_v: int
    causal: bool = False


FLASH_ATTN_CASES: list[FlashAttnCase] = [
    # --- 1. VLM Vision & Audio Encoders (VisionAMXAttention, non-causal) ---
    # Qwen2.5-VL ViT: embed_dim=1280, num_heads=16, head_dim=80
    # Window attention uses many short windows (~64-256 tokens); full attention uses 1K-4K tokens
    FlashAttnCase(
        name="qwen2.5-vl-vit-win",
        model="qwen2.5-vl-vit",
        category="vision",
        seqlens_q=(64, 64, 64, 64, 64, 64, 64, 64, 48, 48, 32, 32),
        seqlens_k=(64, 64, 64, 64, 64, 64, 64, 64, 48, 48, 32, 32),
        num_heads=16,
        num_heads_kv=16,
        head_dim=80,
        head_dim_v=80,
        causal=False,
    ),
    FlashAttnCase(
        name="qwen2.5-vl-vit-full-1img",
        model="qwen2.5-vl-vit",
        category="vision",
        seqlens_q=(1024,),
        seqlens_k=(1024,),
        num_heads=16,
        num_heads_kv=16,
        head_dim=80,
        head_dim_v=80,
        causal=False,
    ),
    FlashAttnCase(
        name="qwen2.5-vl-vit-full-4img-varlen",
        model="qwen2.5-vl-vit",
        category="vision",
        seqlens_q=(576, 1024, 1536, 2048),
        seqlens_k=(576, 1024, 1536, 2048),
        num_heads=16,
        num_heads_kv=16,
        head_dim=80,
        head_dim_v=80,
        causal=False,
    ),
    # Qwen3-VL / Qwen3.5 / Kimi-K2.5 MoonViT: embed_dim=1152, num_heads=16, head_dim=72
    FlashAttnCase(
        name="qwen3-vl-vit-1img",
        model="qwen3-vl-vit",
        category="vision",
        seqlens_q=(1024,),
        seqlens_k=(1024,),
        num_heads=16,
        num_heads_kv=16,
        head_dim=72,
        head_dim_v=72,
        causal=False,
    ),
    FlashAttnCase(
        name="qwen3-vl-vit-4img-varlen",
        model="qwen3-vl-vit",
        category="vision",
        seqlens_q=(512, 1024, 2048, 4096),
        seqlens_k=(512, 1024, 2048, 4096),
        num_heads=16,
        num_heads_kv=16,
        head_dim=72,
        head_dim_v=72,
        causal=False,
    ),
    # SigLIP2 / InternVL ViT: embed_dim=1152, num_heads=16, head_dim=72 (fixed-len batch)
    FlashAttnCase(
        name="siglip2-vit-b4-s729",
        model="siglip2-vit",
        category="vision",
        seqlens_q=(729, 729, 729, 729),
        seqlens_k=(729, 729, 729, 729),
        num_heads=16,
        num_heads_kv=16,
        head_dim=72,
        head_dim_v=72,
        causal=False,
    ),
    # Qwen3-ASR / Qwen3-Omni Audio Encoder: embed_dim=1280, num_heads=20, head_dim=64
    FlashAttnCase(
        name="qwen3-asr-audio-varlen",
        model="qwen3-asr-audio",
        category="vision",
        seqlens_q=(100, 300, 750, 1500),
        seqlens_k=(100, 300, 750, 1500),
        num_heads=20,
        num_heads_kv=20,
        head_dim=64,
        head_dim_v=64,
        causal=False,
    ),
    # --- 2. Diffusion / Multimodal Gen DiT (AMXAttentionBackend, non-causal) ---
    # FLUX / Qwen-Image DiT: num_heads=24, head_dim=128
    FlashAttnCase(
        name="qwen-image-dit-s1024",
        model="qwen-image-dit",
        category="dit",
        seqlens_q=(1024,),
        seqlens_k=(1024,),
        num_heads=24,
        num_heads_kv=24,
        head_dim=128,
        head_dim_v=128,
        causal=False,
    ),
    FlashAttnCase(
        name="qwen-image-dit-s4608",
        model="qwen-image-dit",
        category="dit",
        seqlens_q=(4608,),
        seqlens_k=(4608,),
        num_heads=24,
        num_heads_kv=24,
        head_dim=128,
        head_dim_v=128,
        causal=False,
    ),
    FlashAttnCase(
        name="flux-dit-b2-s4096",
        model="flux-dit",
        category="dit",
        seqlens_q=(4096, 4096),
        seqlens_k=(4096, 4096),
        num_heads=24,
        num_heads_kv=24,
        head_dim=128,
        head_dim_v=128,
        causal=False,
    ),
    # Wan2.1 / Wan2.2 Video DiT: num_heads=40, head_dim=128
    FlashAttnCase(
        name="wan-video-dit-s4096",
        model="wan-video-dit",
        category="dit",
        seqlens_q=(4096,),
        seqlens_k=(4096,),
        num_heads=40,
        num_heads_kv=40,
        head_dim=128,
        head_dim_v=128,
        causal=False,
    ),
    # --- 3. Causal / GQA / Asymmetric D!=Dv Cases ---
    FlashAttnCase(
        name="gqa-causal-s512",
        model="llama3-gqa",
        category="causal_gqa",
        seqlens_q=(512,),
        seqlens_k=(512,),
        num_heads=32,
        num_heads_kv=8,
        head_dim=128,
        head_dim_v=128,
        causal=True,
    ),
    FlashAttnCase(
        name="gqa-causal-s4096",
        model="llama3-gqa",
        category="causal_gqa",
        seqlens_q=(4096,),
        seqlens_k=(4096,),
        num_heads=32,
        num_heads_kv=8,
        head_dim=128,
        head_dim_v=128,
        causal=True,
    ),
    FlashAttnCase(
        name="gqa-causal-b4-varlen",
        model="llama3-gqa",
        category="causal_gqa",
        seqlens_q=(256, 512, 1024, 2048),
        seqlens_k=(256, 512, 1024, 2048),
        num_heads=32,
        num_heads_kv=8,
        head_dim=128,
        head_dim_v=128,
        causal=True,
    ),
    FlashAttnCase(
        name="mla-causal-d192-dv128",
        model="deepseek-mla",
        category="causal_gqa",
        seqlens_q=(2048,),
        seqlens_k=(2048,),
        num_heads=16,
        num_heads_kv=16,
        head_dim=192,
        head_dim_v=128,
        causal=True,
    ),
    # --- 4. Split-KV Cases (short Q / long KV, B*H*MB < num_threads) ---
    FlashAttnCase(
        name="splitkv-sq32-sk4096-h16",
        model="splitkv-prefill",
        category="causal_gqa",
        seqlens_q=(32,),
        seqlens_k=(4096,),
        num_heads=16,
        num_heads_kv=4,
        head_dim=128,
        head_dim_v=128,
        causal=True,
    ),
    FlashAttnCase(
        name="splitkv-sq128-sk8192-h8",
        model="splitkv-prefill",
        category="causal_gqa",
        seqlens_q=(128,),
        seqlens_k=(8192,),
        num_heads=8,
        num_heads_kv=2,
        head_dim=128,
        head_dim_v=128,
        causal=False,
    ),
]
