#!/usr/bin/env python3
"""Unit benchmark for Xeon CPU small ops in Decode (bs=1,3,4) and Prefill (M=2048).

Measures per-call median latency (us) and per-step model cost (ms) for:
  - norm.cpp: gemma_rmsnorm_cpu, gemma_fused_add_rmsnorm_cpu, rmsnorm_cpu,
              fused_rmsnorm_gated_cpu, fused_qk_gemma_rmsnorm_with_gate_cpu
  - activation.cpp: silu_and_mul_cpu, fused_sigmoid_mul_cpu
  - rope.cpp: rotary_embedding_cpu
  - kvcache.cpp: store_cache_cpu
  - model/gemma4.cpp: gemma_qkv_rmsnorm_cpu, gemma_dual_rmsnorm_residual_scalar_cpu,
                      gemma4_fused_routing_cpu
  - mamba/conv.cpp: causal_conv1d_update_cpu
"""

import argparse
import json
import os
import statistics
import time
from typing import Callable, List, Tuple

import sgl_kernel  # noqa: F401
import torch


def _bench(fn: Callable[[], None], warmup: int, iters: int) -> Tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    times_us = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        times_us.append((t1 - t0) / 1e3)
    times_us.sort()
    return times_us[0], statistics.median(times_us), times_us[int(0.95 * (len(times_us) - 1))]


def build_cases(dtype: torch.dtype):
    cases = []

    def add(name: str, model: str, phase: str, M: int, calls: int, fn: Callable[[], None]):
        cases.append((name, model, phase, M, calls, fn))

    # --- Qwen3.8-27B TP=2 (64L: 48 GDN + 16 Full Attn, H=5120) ---
    for M, phase in [(1, "dec"), (3, "dec"), (4, "dec"), (2048, "pref")]:
        x = torch.randn((M, 5120), dtype=dtype)
        r = torch.randn((M, 5120), dtype=dtype)
        w = torch.ones((5120,), dtype=dtype)
        add(
            f"qwen3.8-fused_add_gemma_norm-{phase}-m{M}",
            "Qwen3.8-27B",
            phase,
            M,
            128,
            lambda x=x, r=r, w=w: torch.ops.sgl_kernel.gemma_fused_add_rmsnorm_cpu(x, r, w, 1e-6),
        )

        # fused_rmsnorm_gated_cpu: GDN output norm [M*24, 128] per TP2 rank
        gx = torch.randn((M * 24, 128), dtype=dtype)
        gz = torch.randn((M * 24, 128), dtype=dtype)
        gw = torch.ones((128,), dtype=dtype)
        add(
            f"qwen3.8-rmsnorm_gated-{phase}-m{M}",
            "Qwen3.8-27B",
            phase,
            M,
            48,
            lambda gx=gx, gz=gz, gw=gw: torch.ops.sgl_kernel.fused_rmsnorm_gated_cpu(
                gx, gw, gz, 1e-6
            ),
        )

        # silu_and_mul_cpu: MLP [M, 2*8704] -> [M, 8704] (64L)
        mlp_in = torch.randn((M, 2 * 8704), dtype=dtype)
        add(
            f"qwen3.8-silu_and_mul-{phase}-m{M}",
            "Qwen3.8-27B",
            phase,
            M,
            64,
            lambda mlp_in=mlp_in: torch.ops.sgl_kernel.silu_and_mul_cpu(mlp_in),
        )

        # fused_sigmoid_mul_cpu: Full Attn output gate [M, 12*256=3072] (16L)
        attn_o = torch.randn((M, 3072), dtype=dtype)
        attn_g = torch.randn((M, 3072), dtype=dtype)
        add(
            f"qwen3.8-fused_sigmoid_mul-{phase}-m{M}",
            "Qwen3.8-27B",
            phase,
            M,
            16,
            lambda attn_o=attn_o, attn_g=attn_g: torch.ops.sgl_kernel.fused_sigmoid_mul_cpu(attn_o, attn_g),
        )

        # fused_qk_gemma_rmsnorm_with_gate_cpu: Full Attn Q[M, 12*512] (q+gate), K[M, 2*256] (16L)
        q_raw = torch.randn((M, 12 * 512), dtype=dtype)
        k_raw = torch.randn((M, 2 * 256), dtype=dtype)
        qw = torch.ones((256,), dtype=dtype)
        kw = torch.ones((256,), dtype=dtype)
        add(
            f"qwen3.8-qk_gemma_norm_gate-{phase}-m{M}",
            "Qwen3.8-27B",
            phase,
            M,
            16,
            lambda q_raw=q_raw, k_raw=k_raw, qw=qw, kw=kw: torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_with_gate_cpu(
                q_raw, k_raw, qw, kw, 1e-6, 256, 12
            ),
        )

        # rotary_embedding_cpu: Full Attn Q[M, 12*256], K[M, 2*256], head_dim=256, rotary_dim=64 (16L)
        pos = torch.arange(M, dtype=torch.int64)
        q_rope = torch.randn((M, 12 * 256), dtype=dtype)
        k_rope = torch.randn((M, 2 * 256), dtype=dtype)
        cos_sin = torch.randn((4096, 64), dtype=dtype)
        add(
            f"qwen3.8-rope-{phase}-m{M}",
            "Qwen3.8-27B",
            phase,
            M,
            16,
            lambda pos=pos, q_rope=q_rope, k_rope=k_rope, cos_sin=cos_sin: torch.ops.sgl_kernel.rotary_embedding_cpu(
                pos, q_rope, k_rope, 256, cos_sin, True
            ),
        )

        # store_cache_cpu: Full Attn K,V [M, 2, 256] (16L)
        k_st = torch.randn((M, 2, 256), dtype=dtype)
        v_st = torch.randn((M, 2, 256), dtype=dtype)
        k_cache = torch.empty((4096, 2, 256), dtype=dtype)
        v_cache = torch.empty((4096, 2, 256), dtype=dtype)
        idx = torch.arange(M, dtype=torch.int64)
        add(
            f"qwen3.8-store_cache-{phase}-m{M}",
            "Qwen3.8-27B",
            phase,
            M,
            16,
            lambda k_st=k_st, v_st=v_st, k_cache=k_cache, v_cache=v_cache, idx=idx: torch.ops.sgl_kernel.store_cache_cpu(
                k_st, v_st, k_cache, v_cache, idx, None
            ),
        )

    # causal_conv1d_update_cpu: Qwen3.8 GDN Decode (48L, dim=5120 per TP2: Q(1024)+K(1024)+V(3072)=5120, width=4)
    for M in [1, 3, 4]:
        cx = torch.randn((M, 5120), dtype=dtype)
        cstate = torch.randn((64, 3, 5120), dtype=dtype).transpose(1, 2)
        cw = torch.ops.sgl_kernel.causal_conv1d_weight_pack(torch.randn((5120, 4), dtype=dtype))
        cb = torch.randn((5120,), dtype=dtype)
        cidx = torch.arange(M, dtype=torch.int32)
        add(
            f"qwen3.8-conv1d_update-dec-m{M}",
            "Qwen3.8-27B",
            "dec",
            M,
            48,
            lambda cx=cx, cstate=cstate, cw=cw, cb=cb, cidx=cidx: torch.ops.sgl_kernel.causal_conv1d_update_cpu(
                cx, cstate, cw, cb, True, None, cidx, -1, True
            ),
        )

    # --- gemma-4-26B-A4B TP=2 (30L, H=2816) ---
    for M, phase in [(1, "dec"), (3, "dec"), (4, "dec"), (2048, "pref")]:
        x = torch.randn((M, 2816), dtype=dtype)
        w = torch.ones((2816,), dtype=dtype)
        add(
            f"gemma4-rmsnorm-{phase}-m{M}",
            "gemma-4-26B",
            phase,
            M,
            60,
            lambda x=x, w=w: torch.ops.sgl_kernel.rmsnorm_cpu(x, w, 1e-6),
        )
        add(
            f"gemma4-gemma_rmsnorm-{phase}-m{M}",
            "gemma-4-26B",
            phase,
            M,
            30,
            lambda x=x, w=w: torch.ops.sgl_kernel.gemma_rmsnorm_cpu(x, w, 1e-6),
        )

        # gemma_qkv_rmsnorm_cpu: SWA (25L, 8/4 heads, D=256)
        gq = torch.randn((M, 8 * 256), dtype=dtype)
        gk = torch.randn((M, 4 * 256), dtype=dtype)
        gv = torch.randn((M, 4 * 256), dtype=dtype)
        gqw = torch.ones((256,), dtype=dtype)
        gkw = torch.ones((256,), dtype=dtype)
        add(
            f"gemma4-qkv_rmsnorm-{phase}-m{M}",
            "gemma-4-26B",
            phase,
            M,
            30,
            lambda gq=gq, gk=gk, gv=gv, gqw=gqw, gkw=gkw: torch.ops.sgl_kernel.gemma_qkv_rmsnorm_cpu(
                gq, gk, gv, gqw, gkw, 8, 4, 256, 1e-6
            ),
        )

        # gemma_dual_rmsnorm_residual_scalar_cpu: 30L
        h1 = torch.randn((M, 2816), dtype=dtype)
        h2 = torch.randn((M, 2816), dtype=dtype)
        res = torch.randn((M, 2816), dtype=dtype)
        w1 = torch.ones((2816,), dtype=dtype)
        w2 = torch.ones((2816,), dtype=dtype)
        w3 = torch.ones((2816,), dtype=dtype)
        sc = torch.ones((1,), dtype=dtype)
        add(
            f"gemma4-dual_norm_res-{phase}-m{M}",
            "gemma-4-26B",
            phase,
            M,
            30,
            lambda h1=h1, w1=w1, h2=h2, w2=w2, w3=w3, res=res, sc=sc: torch.ops.sgl_kernel.gemma_dual_rmsnorm_residual_scalar_cpu(
                h1, w1, h2, w2, w3, res, sc, 1e-6, 1e-6, 1e-6
            ),
        )

        # gemma4_fused_routing_cpu: 30L, E=128, topk=8
        logits = torch.randn((M, 128), dtype=dtype)
        pscale = torch.ones((128,), dtype=dtype)
        add(
            f"gemma4-fused_routing-{phase}-m{M}",
            "gemma-4-26B",
            phase,
            M,
            30,
            lambda logits=logits, pscale=pscale: torch.ops.sgl_kernel.gemma4_fused_routing_cpu(
                logits, pscale, 8
            ),
        )

    return cases


def _compare_json(base_path: str, cur_path: str):
    with open(base_path) as f:
        base = json.load(f)
    with open(cur_path) as f:
        cur = json.load(f)
    bmap = {r["name"]: r for r in base["results"]}
    print(f"\n=== Compare: {base.get('label', base_path)} -> {cur.get('label', cur_path)} ===")
    hdr = f"{'Case':<42} {'Base(us)':>10} {'Cur(us)':>10} {'Speedup':>9} {'StepDelta(ms)':>14}"
    print(hdr)
    print("-" * len(hdr))
    tot_base = {}
    tot_cur = {}
    for r in cur["results"]:
        b = bmap.get(r["name"])
        if not b:
            continue
        sp = b["median_us"] / r["median_us"] if r["median_us"] > 0 else 0.0
        d_ms = r["step_ms"] - b["step_ms"]
        print(f"{r['name']:<42} {b['median_us']:>10.2f} {r['median_us']:>10.2f} {sp:>8.2f}x {d_ms:>+14.3f}")
        key = (r["model"], r["phase"], r["M"])
        tot_base[key] = tot_base.get(key, 0.0) + b["step_ms"]
        tot_cur[key] = tot_cur.get(key, 0.0) + r["step_ms"]
    print("\n--- Per-Model Total Small-Ops Step Time ---")
    for key in sorted(tot_base.keys()):
        b_ms = tot_base[key]
        c_ms = tot_cur[key]
        print(f"  {key[0]:<14} {key[1]:<5} M={key[2]:<4}: {b_ms:.3f} ms -> {c_ms:.3f} ms ({b_ms/c_ms:.2f}x, {c_ms-b_ms:+.3f} ms)")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", type=str, default="40-79")
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--label", type=str, default="current")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--compare", nargs=2, metavar=("BASE", "CUR"), default=None)
    args = parser.parse_args()

    if args.compare:
        _compare_json(args.compare[0], args.compare[1])
        return

    if args.bind:
        torch.ops.sgl_kernel.init_cpu_threads_env(args.bind)

    # Warm up CPU P-states / OpenMP thread pool so measurements run at steady turbo clock.
    _w = torch.randn((2048, 4096), dtype=torch.bfloat16)
    for _ in range(30):
        _ = _w + _w

    cases = build_cases(torch.bfloat16)
    if args.filter:
        pats = [p.strip() for p in args.filter.split(",") if p.strip()]
        cases = [c for c in cases if any(p in c[0] or p in c[1] or p in c[2] for p in pats)]

    hdr = f"{'Case':<42} {'Calls':>5} {'Min(us)':>9} {'Med(us)':>9} {'P95(us)':>9} {'Step(ms)':>9}"
    print(hdr)
    print("-" * len(hdr))
    results = []
    totals = {}
    for name, model, phase, M, calls, fn in cases:
        warmup = 50 if M <= 4 else 15
        iters = 500 if M <= 4 else 80
        mn, med, p95 = _bench(fn, warmup, iters)
        step_ms = calls * med / 1000.0
        print(f"{name:<42} {calls:>5d} {mn:>9.2f} {med:>9.2f} {p95:>9.2f} {step_ms:>9.3f}")
        results.append(
            {
                "name": name,
                "model": model,
                "phase": phase,
                "M": M,
                "calls": calls,
                "min_us": round(mn, 3),
                "median_us": round(med, 3),
                "p95_us": round(p95, 3),
                "step_ms": round(step_ms, 3),
            }
        )
        key = (model, phase, M)
        totals[key] = totals.get(key, 0.0) + step_ms

    print("\n--- Per-Model Total Small-Ops Step Time ---")
    for key in sorted(totals.keys()):
        print(f"  {key[0]:<14} {key[1]:<5} M={key[2]:<4}: {totals[key]:.3f} ms")

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump({"label": args.label, "results": results}, f, indent=2)
        print(f"\nSaved to {args.save_json}")


if __name__ == "__main__":
    main()
