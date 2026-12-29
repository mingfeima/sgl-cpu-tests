"""Shape and model config tables for Xeon CPU GDN (Qwen3-Next / Qwen3.5) and KDA (GLM-5.3-Flash) benchmarks.

Covered model families:
  1. GDN (Gated DeltaNet) — Qwen3-Next / Qwen3.5 series:
     - qwen3.5-35b-a3b / qwen3-next-80b : H=16, Hv=32, D=128, conv_width=4 (30 linear layers)
       TP1 -> (16, 32, 128), TP2 -> (8, 16, 128), TP4 -> (4, 8, 128)
     - qwen3.5-397b-a17b / qwen3.5-122b : H=16, Hv=64, D=128, conv_width=4 (45 linear layers)
       TP1 -> (16, 64, 128), TP2 -> (8, 32, 128), TP4 -> (4, 16, 128), TP8 -> (2, 8, 128)

  2. KDA (Kimi Delta Attention) — GLM-5.3-Flash:
     - glm-5.3-flash : H=64, Hv=64, D=128, conv_width=4, gate_lower_bound=-5.0 (34 KDA layers / 45 total)
       TP1 -> (64, 64, 128), TP2 -> (32, 32, 128), TP4 -> (16, 16, 128), TP8 -> (8, 8, 128)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

ACT_DTYPE = torch.bfloat16
STATE_DTYPE = torch.float32
CONV_WIDTH = 4
CHUNK_SIZE = 64


@dataclass(frozen=True)
class LinearAttnShape:
    model: str
    family: str       # "gdn" or "kda"
    tp: int
    H: int            # local num key/query heads
    Hv: int           # local num value heads
    D: int            # head_dim (K == V)
    num_layers: int   # number of linear-attention layers in the full model
    conv_weight_dtype: torch.dtype
    lower_bound: float | None = None

    @property
    def tag(self) -> str:
        return f"{self.model}-tp{self.tp}"

    @property
    def conv_dim(self) -> int:
        # Packed QKV conv1d width: q_dim + k_dim + v_dim = (2 * H + Hv) * D
        return (2 * self.H + self.Hv) * self.D


# ---------------------------------------------------------------------------
# Qwen3-Next / Qwen3.5 (GDN) shapes across TP degrees
# ---------------------------------------------------------------------------
GDN_SHAPES: list[LinearAttnShape] = [
    # Qwen3.8-27B (H=16, Hv=48, D=128, 48 GDN layers)
    LinearAttnShape("qwen3.8-27b", "gdn", 1, 16, 48, 128, 48, torch.bfloat16),
    LinearAttnShape("qwen3.8-27b", "gdn", 2, 8, 24, 128, 48, torch.bfloat16),
    LinearAttnShape("qwen3.8-27b", "gdn", 4, 4, 12, 128, 48, torch.bfloat16),
    # Qwen3.5-35B-A3B / Qwen3.6-35B-A3B / Qwen3-Next-80B (H=16, Hv=32, D=128)
    LinearAttnShape("qwen3.5-35b", "gdn", 1, 16, 32, 128, 30, torch.bfloat16),
    LinearAttnShape("qwen3.5-35b", "gdn", 2, 8, 16, 128, 30, torch.bfloat16),
    LinearAttnShape("qwen3.5-35b", "gdn", 4, 4, 8, 128, 30, torch.bfloat16),
    # Qwen3.5-397B-A17B / Qwen3.5-122B-A10B (H=16, Hv=64, D=128)
    LinearAttnShape("qwen3.5-397b", "gdn", 1, 16, 64, 128, 45, torch.bfloat16),
    LinearAttnShape("qwen3.5-397b", "gdn", 2, 8, 32, 128, 45, torch.bfloat16),
    LinearAttnShape("qwen3.5-397b", "gdn", 4, 4, 16, 128, 45, torch.bfloat16),
    LinearAttnShape("qwen3.5-397b", "gdn", 8, 2, 8, 128, 45, torch.bfloat16),
]

# ---------------------------------------------------------------------------
# GLM-5.3-Flash (KDA) shapes across TP degrees
# ---------------------------------------------------------------------------
KDA_SHAPES: list[LinearAttnShape] = [
    LinearAttnShape("glm5.3-flash", "kda", 1, 64, 64, 128, 34, torch.float32, lower_bound=-5.0),
    LinearAttnShape("glm5.3-flash", "kda", 2, 32, 32, 128, 34, torch.float32, lower_bound=-5.0),
    LinearAttnShape("glm5.3-flash", "kda", 4, 16, 16, 128, 34, torch.float32, lower_bound=-5.0),
    LinearAttnShape("glm5.3-flash", "kda", 8, 8, 8, 128, 34, torch.float32, lower_bound=-5.0),
]

ALL_SHAPES: list[LinearAttnShape] = GDN_SHAPES + KDA_SHAPES

# Default prefill sequence lengths (req=1)
PREFILL_T_LIST: list[int] = [1024, 2048, 4096, 8192]

# Default decode (batch_size, steps) pairs: steps=1 is normal decode, steps=4 is MTP K=3 verify
DECODE_CASES: list[tuple[int, int, str]] = [
    (1, 1, "bs=1 decode"),
    (3, 1, "bs=3 decode"),
    (8, 1, "bs=8 decode"),
    (20, 1, "req=20 decode"),
    (32, 1, "bs=32 decode"),
    (64, 1, "bs=64 decode"),
    (20, 4, "req=20 MTP K=3"),
]

DECODE_B_LIST: list[int] = [1, 3, 8, 20, 32, 64]
