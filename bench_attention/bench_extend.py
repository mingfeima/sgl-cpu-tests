#!/usr/bin/env python3
"""Xeon CPU extend_attention_cpu benchmark across 26'Q4 KPI model shapes."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
from torch.nn.functional import scaled_dot_product_attention

import sgl_kernel  # noqa: F401
from shapes import EXTEND_SHAPES


def _ref_extend(q, k_buf, v_buf, prefix_len, extend_len, H_Q, H_KV, window_size, sm_scale):
    seq_len = prefix_len + extend_len
    # [seq_len, H_KV, D] -> [1, H_KV, seq_len, D]
    k = k_buf[:seq_len].transpose(0, 1).unsqueeze(0).float()
    v = v_buf[:seq_len].transpose(0, 1).unsqueeze(0).float()
    qf = q.transpose(0, 1).unsqueeze(0).float()
    if H_Q != H_KV:
        rep = H_Q // H_KV
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    q_pos = torch.arange(prefix_len, seq_len).unsqueeze(1)
    k_pos = torch.arange(seq_len).unsqueeze(0)
    mask = k_pos <= q_pos
    if window_size > 0:
        mask = mask & (k_pos > q_pos - window_size)
    attn_mask = torch.where(mask, 0.0, float("-inf"))
    out = scaled_dot_product_attention(qf, k, v, attn_mask=attn_mask, scale=sm_scale)
    return out.squeeze(0).transpose(0, 1).to(q.dtype)


def bench_one(
    name, model, B, prefix_len, extend_len, H_Q, H_KV, D, DV, window_size, num_layers,
    warmup=5, iters=30, verify=False,
):
    torch.manual_seed(1111)
    dtype = torch.bfloat16
    sm_scale = 1.0 / (D ** 0.5)
    seq_len = prefix_len + extend_len

    b_seq_len_prefix = torch.full((B,), prefix_len, dtype=torch.int32)
    b_seq_len_extend = torch.full((B,), extend_len, dtype=torch.int32)
    b_seq_len = (b_seq_len_prefix + b_seq_len_extend).to(torch.int64)
    b_req_idx = torch.arange(B, dtype=torch.int64)
    b_start_loc_extend = torch.arange(B, dtype=torch.int32) * extend_len
    req_to_tokens = torch.arange(B * seq_len, dtype=torch.int32).reshape(B, seq_len)

    total_tokens = B * seq_len
    extend_tokens = B * extend_len
    k_buffer = torch.randn((total_tokens, H_KV, D), dtype=dtype)
    v_buffer = torch.randn((total_tokens, H_KV, DV), dtype=dtype)
    q_extend = torch.randn((extend_tokens, H_Q, D), dtype=dtype)
    k_extend = k_buffer.view(B, seq_len, H_KV, D)[:, prefix_len:].reshape(extend_tokens, H_KV, D).contiguous()
    v_extend = v_buffer.view(B, seq_len, H_KV, DV)[:, prefix_len:].reshape(extend_tokens, H_KV, DV).contiguous()
    o_extend = torch.empty((extend_tokens, H_Q, DV), dtype=dtype)

    def fn():
        torch.ops.sgl_kernel.extend_attention_cpu(
            q_extend, k_extend, v_extend, o_extend,
            k_buffer, v_buffer, 1.0, 1.0,
            req_to_tokens, b_req_idx, b_seq_len,
            b_seq_len_extend, b_start_loc_extend, extend_len,
            sm_scale, 0.0, False, window_size, None, None, None, True,
        )

    max_diff = None
    if verify:
        fn()
        ref = _ref_extend(q_extend[:extend_len], k_buffer, v_buffer, prefix_len, extend_len, H_Q, H_KV, window_size, sm_scale)
        max_diff = (o_extend[:extend_len].float() - ref.float()).abs().max().item()
        assert torch.isfinite(o_extend).all(), f"{name}: non-finite output!"
        assert max_diff < 5e-2, f"{name}: max_diff={max_diff:.5f} too large!"

    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    med = statistics.median(times)
    mn = min(times)
    # Effective attended (q, k) pairs per head for causal + optional SWA
    eff_pairs = 0
    for q_pos in range(prefix_len, seq_len):
        k_lo = max(0, q_pos - window_size + 1) if window_size > 0 else 0
        eff_pairs += (q_pos - k_lo + 1)
    flops = 2 * B * H_Q * eff_pairs * (D + DV)
    tflops = (flops / (med * 1e-3)) / 1e12

    diff_str = f" | max_diff={max_diff:.4f}" if max_diff is not None else ""
    print(
        f"  {name:26s} H={H_Q:2d}/{H_KV} D={D:3d} W={window_size:4d}: "
        f"median={med:7.3f} ms (min={mn:7.3f} ms) | {num_layers:2d}L={med*num_layers:7.3f} ms | "
        f"{tflops:6.2f} TFLOP/s{diff_str}"
    )
    return {"name": name, "model": model, "median_ms": med, "min_ms": mn, "tflops": tflops, "max_diff": max_diff}


def main():
    parser = argparse.ArgumentParser(description="Xeon CPU extend_attention_cpu benchmark")
    parser.add_argument("--models", nargs="+", default=None, help="Filter by model name")
    parser.add_argument("--cases", nargs="+", default=None, help="Filter by case name")
    parser.add_argument("--verify", action="store_true", help="Verify against SDPA reference")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    nth = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    torch.set_num_threads(nth)
    print(f"extend_attention_cpu | torch={torch.__version__}, threads={torch.get_num_threads()}")

    results = []
    for cfg in EXTEND_SHAPES:
        name, model = cfg[0], cfg[1]
        if args.models and model not in args.models:
            continue
        if args.cases and name not in args.cases:
            continue
        results.append(bench_one(*cfg, warmup=args.warmup, iters=args.iters, verify=args.verify))

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
