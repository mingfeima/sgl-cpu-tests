"""Shape tables for Xeon CPU Attention benchmarks (extend_attention_cpu & decode_attention_cpu).

Covers 26'Q4 KPI models (TP-sharded per-rank shapes):
  - gemma4-26b-a4b (TP=2): Global (H_Q=8, H_KV=1, D=512, W=0, 5L) & SWA (H_Q=8, H_KV=4, D=256, W=1024, 25L)
  - qwen3.8-27b    (TP=2): Full Attn (H_Q=12, H_KV=2, D=256, W=0, 16L)
  - qwen3.6-35b-a3b(TP=2): Full Attn (H_Q=8, H_KV=1, D=256, W=0, 10L)
  - llama3-gqa     (ref) : Full Attn (H_Q=32, H_KV=8, D=128, W=0)
"""

from __future__ import annotations

# (name, model, B, prefix_len, extend_len, H_Q, H_KV, D, DV, window_size, num_layers)
EXTEND_SHAPES = [
    # Gemma-4-26B-A4B (TP=2)
    ("gemma4-global-p0-e2048", "gemma4-26b-a4b", 1, 0, 2048, 8, 1, 512, 512, 0, 5),
    ("gemma4-global-p1024-e1024", "gemma4-26b-a4b", 1, 1024, 1024, 8, 1, 512, 512, 0, 5),
    ("gemma4-global-p0-e1024", "gemma4-26b-a4b", 1, 0, 1024, 8, 1, 512, 512, 0, 5),
    ("gemma4-global-p0-e4096", "gemma4-26b-a4b", 1, 0, 4096, 8, 1, 512, 512, 0, 5),
    ("gemma4-swa-p0-e2048", "gemma4-26b-a4b", 1, 0, 2048, 8, 4, 256, 256, 1024, 25),
    ("gemma4-swa-p1024-e1024", "gemma4-26b-a4b", 1, 1024, 1024, 8, 4, 256, 256, 1024, 25),
    # Qwen3.8-27B (TP=2)
    ("qwen3.8-full-p0-e2048", "qwen3.8-27b", 1, 0, 2048, 12, 2, 256, 256, 0, 16),
    ("qwen3.8-full-p1024-e1024", "qwen3.8-27b", 1, 1024, 1024, 12, 2, 256, 256, 0, 16),
    # Qwen3.6-35B-A3B (TP=2)
    ("qwen3.6-full-p0-e2048", "qwen3.6-35b-a3b", 1, 0, 2048, 8, 1, 256, 256, 0, 10),
    # Llama3 GQA reference
    ("llama3-gqa-p0-e2048", "llama3-gqa", 1, 0, 2048, 32, 8, 128, 128, 0, 32),
]

# (name, model, batch_sizes, seq_len, H_Q, H_KV, D, DV, window_size, num_layers)
DECODE_SHAPES = [
    ("gemma4-swa-w1024", "gemma4-26b-a4b", (1, 3, 4, 8, 16), 1024, 8, 4, 256, 256, 1024, 25),
    ("gemma4-global-s2048", "gemma4-26b-a4b", (1, 3, 4), 2048, 8, 1, 512, 512, 0, 5),
    ("qwen3.8-full-s2048", "qwen3.8-27b", (1, 3, 4), 2048, 12, 2, 256, 256, 0, 16),
    ("qwen3.6-full-s2048", "qwen3.6-35b-a3b", (1, 3, 4), 2048, 8, 1, 256, 256, 0, 10),
]
