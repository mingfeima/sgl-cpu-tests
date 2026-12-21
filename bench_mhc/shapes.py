"""Shape and model config tables for GLM-5.3-Flash Xeon CPU mHC benchmark.

GLM-5.3-Flash mHC runs on the unsharded hidden state (not TP-sharded along H):
  - hc_mult = 4            (4 hyper-connection residual streams)
  - hidden_size = 4096     (H)
  - hc_dim = 16384         (hc_mult * hidden_size)
  - mix_hc = 24            (hc_mult * (2 + hc_mult): pre[4] + post[4] + comb[4x4])
  - sinkhorn_iters = 20
  - act_dtype = bf16       (residual, x, out_norm_weight)
  - param_dtype = fp32     (fn, hc_scale, hc_base, post_mix, comb_mix)

Token count (S) mapping to real GLM-5.3-Flash serving workloads:
  Decode:
    - S = 1, 8, 16  : low-concurrency decode; exercises Split-K (S <= 16).
    - S = 20        : req=20, output_seq=1K single decode step (no MTP).
    - S = 32        : medium decode batch / small MTP verify.
    - S = 80        : req=20 with MTP draft K=3 verify (20 * 4 = 80 tokens).
    - S = 120       : req=20 with MTP draft K=5 verify (20 * 6 = 120 tokens).
  Prefill:
    - S = 256       : small chunked prefill; hits AMX-BF16x2 (S >= 128).
    - S = 1024      : req=1, input_seq=1K.
    - S = 2048      : req=1, input_seq=2K.
    - S = 4096      : req=1, input_seq=4K.
"""

from __future__ import annotations

import torch

# ---------------------------------------------------------------------------
# GLM-5.3-Flash fixed mHC model constants & dtypes
# ---------------------------------------------------------------------------
GLM53_FLASH_MODEL = "glm-5.3-flash"
HC_MULT = 4
HIDDEN_SIZE = 4096
HC_DIM = HC_MULT * HIDDEN_SIZE          # 16384
MIX_HC = HC_MULT * (2 + HC_MULT)        # 24
SINKHORN_ITERS = 20
RMS_EPS = 1e-6
HC_EPS = 1e-6
NORM_EPS = 1e-6
POST_MULT_VALUE = 2.0

ACT_DTYPE = torch.bfloat16
PARAM_DTYPE = torch.float32

# (token_count S, phase, workload note)
MHC_CASES: list[tuple[int, str, str]] = [
    # --- Decode ---
    (1, "decode", "bs=1 (Split-K S<=16)"),
    (8, "decode", "bs=8 (Split-K S<=16)"),
    (16, "decode", "bs=16 (Split-K boundary)"),
    (20, "decode", "req=20, out=1K step"),
    (32, "decode", "bs=32 decode"),
    (80, "decode", "req=20 + MTP K=3"),
    (120, "decode", "req=20 + MTP K=5"),
    # --- Prefill ---
    (256, "prefill", "chunk=256 (AMX S>=128)"),
    (1024, "prefill", "req=1, in=1K"),
    (2048, "prefill", "req=1, in=2K"),
    (4096, "prefill", "req=1, in=4K"),
]

MHC_S_LIST: list[int] = [s for s, _, _ in MHC_CASES]
_CASE_INFO: dict[int, tuple[str, str]] = {s: (ph, note) for s, ph, note in MHC_CASES}


def phase_of(S: int) -> str:
    if S in _CASE_INFO:
        return _CASE_INFO[S][0]
    return "decode" if S < 256 else "prefill"


def note_of(S: int) -> str:
    if S in _CASE_INFO:
        return _CASE_INFO[S][1]
    return f"custom S={S}"
