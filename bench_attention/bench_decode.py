#!/usr/bin/env python3
"""Xeon CPU decode_attention_cpu benchmark across 26'Q4 KPI model shapes."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
from torch.nn.functional import scaled_dot_product_attention

import sgl_kernel  # noqa: F401
from shapes import DECODE_SHAPES


def _ref_decode(q, k_buf, v_buf, seq_len, H_Q, H_KV, window_size, sm_scale):
    B = q.shape[0]
    outs = []
    eff = min(seq_len, window_size) if window_size > 0 else seq_len
    start = seq_len - eff
    for b in range(B):
        kb = k_buf[b * seq_len + start : (b + 1) * seq_len].transpose(0, 1).unsqueeze(0).float()
        vb = v_buf[b * seq_len + start : (b + 1) * seq_len].transpose(0, 1).unsqueeze(0).float()
        qb = q[b : b + 1].transpose(0, 1).unsqueeze(0).float()  # [1, H_Q, 1, D]
        if H_Q != H_KV:
            rep = H_Q // H_KV
            kb = kb.repeat_interleave(rep, dim=1)
            vb = vb.repeat_interleave(rep, dim=1)
        out = scaled_dot_product_attention(qb, kb, vb, scale=sm_scale)
        outs.append(out.squeeze(0).transpose(0, 1))  # [1, H_Q, DV]
    return torch.cat(outs, dim=0).to(q.dtype)


def bench_case(
    name, model, batch_sizes, seq_len, H_Q, H_KV, D, DV, window_size, num_layers,
    modes=("L3-hot", "Cold-DRAM"), cold_mb=256, warmup=20, iters=150, verify=False,
):
    print(f"\n--- {name} (H={H_Q}/{H_KV}, D={D}, seq={seq_len}, W={window_size}, {num_layers}L) ---")
    num_kv_splits = 8
    dtype = torch.bfloat16
    sm_scale = 1.0 / (D ** 0.5)
    eff_kv = min(seq_len, window_size) if window_size > 0 else seq_len
    records = []

    for mode in modes:
        print(f"  [{mode}]")
        for B in batch_sizes:
            torch.manual_seed(1111)
            kv_per_call = B * eff_kv * H_KV * (D + DV) * 2
            n_buf = 1 if mode == "L3-hot" else max(1, min(32, int((cold_mb * 1024 * 1024) // kv_per_call) + 1))

            q = torch.randn(B, H_Q, D, dtype=dtype)
            ks = [torch.randn(B * seq_len, H_KV, D, dtype=dtype) for _ in range(n_buf)]
            vs = [torch.randn(B * seq_len, H_KV, DV, dtype=dtype) for _ in range(n_buf)]
            o = torch.empty(B, H_Q, DV, dtype=dtype)
            key = torch.randn(B, H_KV, D, dtype=dtype)
            value = torch.randn(B, H_KV, DV, dtype=dtype)
            loc = torch.arange(B, dtype=torch.int64) * seq_len + (seq_len - 1)
            attn_logits = torch.empty((B, H_Q, num_kv_splits, DV + 1), dtype=torch.float32)
            req_to_token = torch.arange(B * seq_len, dtype=torch.int32).reshape(B, seq_len)
            req_pool_indices = torch.arange(B, dtype=torch.int64)
            b_seq_len = torch.full((B,), seq_len, dtype=torch.int64)

            max_diff = None
            if verify and mode == modes[0]:
                torch.ops.sgl_kernel.decode_attention_cpu(
                    q, ks[0], vs[0], 1.0, 1.0, o, key, value, loc,
                    attn_logits, req_to_token, req_pool_indices, b_seq_len,
                    sm_scale, 0.0, False, window_size, None, None,
                )
                ref = _ref_decode(q, ks[0], vs[0], seq_len, H_Q, H_KV, window_size, sm_scale)
                max_diff = (o.float() - ref.float()).abs().max().item()
                assert torch.isfinite(o).all(), f"{name} bs={B}: non-finite output!"
                assert max_diff < 5e-2, f"{name} bs={B}: max_diff={max_diff:.5f}"

            idx = [0]

            def fn():
                i = idx[0] % n_buf
                idx[0] += 1
                torch.ops.sgl_kernel.decode_attention_cpu(
                    q, ks[i], vs[i], 1.0, 1.0, o, key, value, loc,
                    attn_logits, req_to_token, req_pool_indices, b_seq_len,
                    sm_scale, 0.0, False, window_size, None, None,
                )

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
            bw = (kv_per_call / (med * 1e-3)) / 1e9
            diff_str = f" | max_diff={max_diff:.4f}" if max_diff is not None else ""
            print(
                f"    bs={B:2d} (n_buf={n_buf:2d}, KV={kv_per_call/1e6:5.1f} MB): "
                f"median={med*1000:7.2f} us (min={mn*1000:7.2f} us) | "
                f"{num_layers:2d}L={med*num_layers:6.3f} ms | eff_BW={bw:6.1f} GB/s{diff_str}"
            )
            records.append({
                "name": name, "model": model, "mode": mode, "bs": B,
                "median_us": med * 1000.0, "min_us": mn * 1000.0, "bw_gbs": bw, "max_diff": max_diff,
            })
    return records


def main():
    parser = argparse.ArgumentParser(description="Xeon CPU decode_attention_cpu benchmark")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--cases", nargs="+", default=None)
    parser.add_argument("--modes", nargs="+", default=["L3-hot", "Cold-DRAM"], choices=["L3-hot", "Cold-DRAM"])
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    nth = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    torch.set_num_threads(nth)
    print(f"decode_attention_cpu | torch={torch.__version__}, threads={torch.get_num_threads()}")

    all_records = []
    for cfg in DECODE_SHAPES:
        name, model = cfg[0], cfg[1]
        if args.models and model not in args.models:
            continue
        if args.cases and name not in args.cases:
            continue
        all_records.extend(bench_case(*cfg, modes=args.modes, warmup=args.warmup, iters=args.iters, verify=args.verify))

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(all_records, f, indent=2)


if __name__ == "__main__":
    main()
