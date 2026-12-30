"""Shape tables for Xeon CPU GEMM & MoE benchmarks.

Organized simply as:
  - M lists (decode / prefill are comments only)
  - Shape lists with model annotations (add a new model by appending 1 line)
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# GEMM shapes: [M] + [(N, K, model_name)]
# ---------------------------------------------------------------------------
GEMM_M_LIST = [
    # decode
    1,
    3,
    4,
    16,
    # prefill
    256,
    512,
    1024,
    2048,
    4096,
]

# (N, K, model)
GEMM_SHAPES = [
    (2880, 2880, "gpt-oss-20b"),
    (5760, 2880, "gpt-oss-20b"),
    (4096, 2816, "gemma4-26b-a4b"),
    (5120, 2816, "gemma4-26b-a4b"),
    (2816, 2048, "gemma4-26b-a4b"),
    (2816, 4096, "gemma4-26b-a4b"),
    (2112, 2816, "gemma4-26b-a4b"),
    (2816, 1056, "gemma4-26b-a4b"),
    (128, 2816, "gemma4-26b-a4b-router"),
    (4096, 7168, "deepseek-v3-tp8"),
    (256, 7168, "deepseek-v3-router"),
    (4096, 2048, "qwen3.5-35b-a3b"),
    (6144, 2048, "qwen3.6-35b-a3b"),
    (4608, 2048, "qwen3.6-35b-a3b"),
    (2048, 2048, "qwen3.6-35b-a3b"),
    (512, 2048, "qwen3.6-35b-a3b"),
    (2048, 256, "qwen3.6-35b-a3b"),
    (256, 2048, "qwen3.6-35b-a3b-router"),
    (17408, 5120, "qwen3.8"),
    (5120, 8704, "qwen3.8"),
    (8192, 5120, "qwen3.8"),
    (5120, 3072, "qwen3.8"),
    (7168, 5120, "qwen3.8"),
    (48, 5120, "qwen3.8-in-proj-ba-tp2"),
    (36, 5120, "qwen3.8-in-proj-ba-tp3"),
    (12, 2048, "small-oc-12"),
    (1, 5120, "shared-expert-gate"),
    (4096, 4096, "glm-5.3-flash"),
    (4096, 1024, "generic-smallK"),
    (12288, 4096, "generic-largeN"),
]

# ---------------------------------------------------------------------------
# MoE shapes: [M] + [(E, topk, N, K, model_name, activation, has_bias)]
# ---------------------------------------------------------------------------
MOE_M_LIST = [
    # decode
    1,
    3,
    4,
    16,
    # prefill
    256,
    512,
    1024,
    2048,
    4096,
]

# (E, topk, N, K, model, activation, has_bias)
# activation: "silu", "gelu", or "swiglu" (clamped swiglu with alpha=1.702, limit=7.0)
MOE_SHAPES = [
    (32, 4, 2880, 2880, "gpt-oss-20b", "swiglu", True),
    (128, 8, 352, 2816, "gemma4-26b-a4b-tp2", "gelu", False),
    (128, 8, 704, 2816, "gemma4-26b-a4b", "gelu", False),
    (256, 8, 384, 7168, "deepseek-v3-tp8", "silu", False),
    (256, 8, 512, 2048, "qwen3.5-35b-a3b", "silu", False),
    (256, 8, 256, 2048, "qwen3.6-35b-a3b-tp2", "silu", False),
    (128, 8, 1024, 4096, "glm-5.3-flash", "silu", False),
    (288, 8, 256, 2048, "glm-5-next", "silu", False),
]
