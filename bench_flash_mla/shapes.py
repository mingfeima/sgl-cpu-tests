"""Shape tables for Xeon CPU `flash_mla_sparse_fwd_cpu` benchmarks.

Covers the three primary DSA Absorbed MLA model families:
  1. GLM-5-Next (NoPE MLA): d_qk=256, d_v=256, d_rope=0, H=64 (TP1) / 16 (TP4), topk=2048 (+ KPool tail 2051)
  2. DeepSeek-V3.2:         d_qk=576, d_v=512, d_rope=64, H=128 (TP1) / 32 (TP4), topk=2048
  3. DeepSeek-V4.1:         d_qk=512, d_v=512, H=64 (TP1), topk=512, attn_sink + topk_length
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FlashMlaCase:
    name: str
    model: str
    category: str  # "decode", "prefill"
    num_tokens: int
    num_heads: int
    d_qk: int
    d_v: int
    kv_pool_size: int
    topk: int
    use_fp8: bool = False
    with_sink: bool = False
    with_topk_length: bool = False


FLASH_MLA_CASES: list[FlashMlaCase] = [
    # --- 1. GLM-5-Next (NoPE MLA: d_qk=256, d_v=256, d_rope=0) ---
    FlashMlaCase(
        name="glm5-dec-tp1-t1-bf16",
        model="glm5-next",
        category="decode",
        num_tokens=1,
        num_heads=64,
        d_qk=256,
        d_v=256,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=False,
    ),
    FlashMlaCase(
        name="glm5-dec-tp1-t1-fp8",
        model="glm5-next",
        category="decode",
        num_tokens=1,
        num_heads=64,
        d_qk=256,
        d_v=256,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=True,
    ),
    FlashMlaCase(
        name="glm5-dec-tp1-t8-kpool-bf16",
        model="glm5-next",
        category="decode",
        num_tokens=8,
        num_heads=64,
        d_qk=256,
        d_v=256,
        kv_pool_size=32768,
        topk=2051,
        use_fp8=False,
    ),
    FlashMlaCase(
        name="glm5-dec-tp1-t8-kpool-fp8",
        model="glm5-next",
        category="decode",
        num_tokens=8,
        num_heads=64,
        d_qk=256,
        d_v=256,
        kv_pool_size=32768,
        topk=2051,
        use_fp8=True,
    ),
    FlashMlaCase(
        name="glm5-dec-tp4-t8-bf16",
        model="glm5-next",
        category="decode",
        num_tokens=8,
        num_heads=16,
        d_qk=256,
        d_v=256,
        kv_pool_size=32768,
        topk=2048,
        use_fp8=False,
    ),
    FlashMlaCase(
        name="glm5-prefill-tp1-t512-bf16",
        model="glm5-next",
        category="prefill",
        num_tokens=512,
        num_heads=64,
        d_qk=256,
        d_v=256,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=False,
    ),
    FlashMlaCase(
        name="glm5-prefill-tp1-t512-fp8",
        model="glm5-next",
        category="prefill",
        num_tokens=512,
        num_heads=64,
        d_qk=256,
        d_v=256,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=True,
    ),
    FlashMlaCase(
        name="glm5-prefill-tp1-t2048-bf16",
        model="glm5-next",
        category="prefill",
        num_tokens=2048,
        num_heads=64,
        d_qk=256,
        d_v=256,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=False,
    ),
    # --- 2. DeepSeek-V3.2 (d_qk=576, d_v=512, d_rope=64) ---
    FlashMlaCase(
        name="dsv32-dec-tp1-t1-bf16",
        model="deepseek-v3.2",
        category="decode",
        num_tokens=1,
        num_heads=128,
        d_qk=576,
        d_v=512,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=False,
    ),
    FlashMlaCase(
        name="dsv32-dec-tp1-t1-fp8",
        model="deepseek-v3.2",
        category="decode",
        num_tokens=1,
        num_heads=128,
        d_qk=576,
        d_v=512,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=True,
    ),
    FlashMlaCase(
        name="dsv32-dec-tp4-t8-bf16",
        model="deepseek-v3.2",
        category="decode",
        num_tokens=8,
        num_heads=32,
        d_qk=576,
        d_v=512,
        kv_pool_size=32768,
        topk=2048,
        use_fp8=False,
    ),
    FlashMlaCase(
        name="dsv32-dec-tp4-t8-fp8",
        model="deepseek-v3.2",
        category="decode",
        num_tokens=8,
        num_heads=32,
        d_qk=576,
        d_v=512,
        kv_pool_size=32768,
        topk=2048,
        use_fp8=True,
    ),
    FlashMlaCase(
        name="dsv32-prefill-tp1-t512-bf16",
        model="deepseek-v3.2",
        category="prefill",
        num_tokens=512,
        num_heads=128,
        d_qk=576,
        d_v=512,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=False,
    ),
    FlashMlaCase(
        name="dsv32-prefill-tp1-t512-fp8",
        model="deepseek-v3.2",
        category="prefill",
        num_tokens=512,
        num_heads=128,
        d_qk=576,
        d_v=512,
        kv_pool_size=16384,
        topk=2048,
        use_fp8=True,
    ),
    # --- 3. DeepSeek-V4.1 (d_qk=512, d_v=512, attn_sink + topk_length) ---
    FlashMlaCase(
        name="dsv41-dec-tp1-t1-sink-bf16",
        model="deepseek-v4.1",
        category="decode",
        num_tokens=1,
        num_heads=64,
        d_qk=512,
        d_v=512,
        kv_pool_size=16384,
        topk=512,
        use_fp8=False,
        with_sink=True,
    ),
    FlashMlaCase(
        name="dsv41-dec-tp1-t8-sink-bf16",
        model="deepseek-v4.1",
        category="decode",
        num_tokens=8,
        num_heads=64,
        d_qk=512,
        d_v=512,
        kv_pool_size=32768,
        topk=512,
        use_fp8=False,
        with_sink=True,
    ),
    FlashMlaCase(
        name="dsv41-prefill-tp1-t512-sink-bf16",
        model="deepseek-v4.1",
        category="prefill",
        num_tokens=512,
        num_heads=64,
        d_qk=512,
        d_v=512,
        kv_pool_size=16384,
        topk=512,
        use_fp8=False,
        with_sink=True,
        with_topk_length=True,
    ),
    FlashMlaCase(
        name="dsv41-prefill-tp1-t2048-sink-bf16",
        model="deepseek-v4.1",
        category="prefill",
        num_tokens=2048,
        num_heads=64,
        d_qk=512,
        d_v=512,
        kv_pool_size=16384,
        topk=512,
        use_fp8=False,
        with_sink=True,
        with_topk_length=True,
    ),
]
