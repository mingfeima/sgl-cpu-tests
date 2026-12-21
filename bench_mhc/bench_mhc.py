#!/usr/bin/env python3
"""Xeon CPU mHC Benchmark for GLM-5.3-Flash (prefill + decode, bf16 + fp32 params).

Measures the three real mHC call patterns in Glm5NextDecoderLayer:
  1. `pre`      : mhc_pre_cpu (RMSNorm + GEMM + Sinkhorn20 + mix + fused out_norm)
                  - compares Torch Eager vs CPU auto-pack vs CPU offline prepack
  2. `post`     : mhc_post_cpu (FFN exit / unfused write-back to 4 residual streams)
                  - compares Torch Eager vs mhc_post_cpu
  3. `boundary` : Attn hc_post + FFN hc_ffn_pre (+ fused out_norm)
                  - compares Torch Eager vs Unfused (post+pre) vs mhc_fused_post_pre_cpu

Default usage:
    ./run.sh mhc
"""

from __future__ import annotations

import argparse
from typing import Any

import torch
import torch.nn.functional as F

from common import (
    bench_fn,
    collect_metadata,
    default_iters,
    load_cpu_ops,
    parse_int_list_arg,
    parse_ops_arg,
    save_results_json,
)
from shapes import (
    ACT_DTYPE,
    GLM53_FLASH_MODEL,
    HC_DIM,
    HC_EPS,
    HC_MULT,
    HIDDEN_SIZE,
    MHC_S_LIST,
    MIX_HC,
    NORM_EPS,
    PARAM_DTYPE,
    POST_MULT_VALUE,
    RMS_EPS,
    SINKHORN_ITERS,
    note_of,
    phase_of,
)

DEFAULT_OPS = ("pre", "post", "boundary")


def torch_eager_mhc_pre_with_norm(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch eager reference matching GPU `_mhc_pre_torch` + `out_norm`."""
    s, n, h = residual.shape
    x_flat = residual.view(s, n * h).float()
    rsqrt = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + RMS_EPS)
    mixes = F.linear(x_flat, fn) * rsqrt

    pre_raw = mixes[:, :n]
    post_raw = mixes[:, n : 2 * n]
    comb_raw = mixes[:, 2 * n :].view(s, n, n)

    pre = torch.sigmoid(pre_raw * hc_scale[0] + hc_base[:n]) + HC_EPS
    post = POST_MULT_VALUE * torch.sigmoid(post_raw * hc_scale[1] + hc_base[n : 2 * n])
    comb = comb_raw * hc_scale[2] + hc_base[2 * n :].view(n, n)

    comb = comb.softmax(-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)

    layer_input = (pre.unsqueeze(-1) * residual.float()).sum(dim=1).to(ACT_DTYPE)
    xf = layer_input.float()
    out_rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + NORM_EPS)
    layer_input = (xf * out_rsqrt * norm_weight.float()).to(ACT_DTYPE)
    return post.unsqueeze(-1), comb, layer_input


def torch_eager_mhc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
) -> torch.Tensor:
    """Pure-PyTorch eager reference matching GPU `_mhc_post_torch`."""
    out = post_mix * x.unsqueeze(1) + (comb_mix.unsqueeze(-1) * residual.unsqueeze(2)).sum(dim=1)
    return out.type_as(x)


def torch_eager_post_pre_with_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_prev: torch.Tensor,
    comb_prev: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cur_res = torch_eager_mhc_post(x, residual, post_prev, comb_prev)
    post_mix, comb_mix, layer_input = torch_eager_mhc_pre_with_norm(
        cur_res, fn, hc_scale, hc_base, norm_weight
    )
    return cur_res, post_mix, comb_mix, layer_input


def fmt_us(ms: float) -> str:
    return f"{ms * 1e3:9.1f}"


def check_finite(out: Any, tag: str) -> None:
    tensors = out if isinstance(out, tuple) else (out,)
    for t in tensors:
        if not torch.isfinite(t).all():
            raise RuntimeError(f"Non-finite output detected in {tag}")


def verify_pre(out_cpu, out_ref, tag: str) -> None:
    p_c, c_c, y_c = out_cpu
    p_r, c_r, y_r = out_ref
    torch.testing.assert_close(p_c, p_r, atol=2e-4, rtol=2e-4, msg=f"{tag} post mismatch")
    torch.testing.assert_close(c_c, c_r, atol=2e-4, rtol=2e-4, msg=f"{tag} comb mismatch")
    torch.testing.assert_close(y_c, y_r, atol=2e-2, rtol=2e-2, msg=f"{tag} layer_input mismatch")


def verify_post(out_cpu, out_ref, tag: str) -> None:
    torch.testing.assert_close(out_cpu, out_ref, atol=1.6e-2, rtol=1.6e-2, msg=f"{tag} mismatch")


def verify_boundary(out_cpu, out_ref, tag: str) -> None:
    r_c, p_c, c_c, y_c = out_cpu
    r_r, p_r, c_r, y_r = out_ref
    torch.testing.assert_close(r_c, r_r, atol=1.6e-2, rtol=1.6e-2, msg=f"{tag} residual mismatch")
    torch.testing.assert_close(p_c, p_r, atol=5e-4, rtol=5e-4, msg=f"{tag} post mismatch")
    torch.testing.assert_close(c_c, c_r, atol=5e-4, rtol=5e-4, msg=f"{tag} comb mismatch")
    torch.testing.assert_close(y_c, y_r, atol=2e-2, rtol=2e-2, msg=f"{tag} layer_input mismatch")


def main():
    parser = argparse.ArgumentParser(
        description="Xeon CPU mHC Benchmark for GLM-5.3-Flash (bf16 activations, fp32 params)"
    )
    parser.add_argument(
        "--ops",
        nargs="+",
        default=None,
        help=f"Optional op filter (default: all). Choices: {', '.join(DEFAULT_OPS)}",
    )
    parser.add_argument(
        "--M",
        nargs="+",
        default=None,
        help="Optional token counts S (default: GLM-5.3-Flash decode+prefill list in shapes.py).",
    )
    parser.add_argument("--no-eager", action="store_true", help="Skip PyTorch eager baseline.")
    parser.add_argument("--verify", action="store_true", help="Check numerical accuracy vs PyTorch eager.")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_interop_threads(1)
    ops, loaded_from = load_cpu_ops()
    for required in ("mhc_pre_cpu", "mhc_post_cpu", "mhc_fused_post_pre_cpu"):
        if not hasattr(ops, required):
            raise RuntimeError(
                f"sgl_kernel is missing `{required}`. Build from branch with CPU mHC support."
            )

    selected_ops = parse_ops_arg(args.ops, DEFAULT_OPS, DEFAULT_OPS)
    s_list = parse_int_list_arg(args.M, MHC_S_LIST)

    meta = collect_metadata(loaded_from, label=args.label)
    meta["benchmark"] = "mhc"
    meta["model"] = GLM53_FLASH_MODEL
    meta["hc_mult"] = HC_MULT
    meta["hidden_size"] = HIDDEN_SIZE
    meta["sinkhorn_iters"] = SINKHORN_ITERS
    meta["act_dtype"] = "bfloat16"
    meta["param_dtype"] = "float32"

    print(
        f"mHC Benchmark ({GLM53_FLASH_MODEL}, hc={HC_MULT}, H={HIDDEN_SIZE}, "
        f"sinkhorn={SINKHORN_ITERS}, bf16/fp32) | "
        f"Label={meta['label']} | Threads={meta['num_threads']} | "
        f"PyTorch={meta['torch_version']} | Ops={meta['loaded_from']}"
    )

    torch.manual_seed(args.seed)
    fn = torch.randn(MIX_HC, HC_DIM, dtype=PARAM_DTYPE) * 0.02
    hc_scale = torch.tensor([0.5, 0.25, 0.25], dtype=PARAM_DTYPE)
    hc_base = torch.randn(MIX_HC, dtype=PARAM_DTYPE) * 0.1
    norm_weight = torch.randn(HIDDEN_SIZE, dtype=ACT_DTYPE) * 0.5 + 1.0

    # Pre-generate per-S inputs once so every op compares on identical tensors.
    inputs: dict[int, tuple[torch.Tensor, ...]] = {}
    for S in s_list:
        torch.manual_seed(args.seed + S)
        x = torch.randn(S, HIDDEN_SIZE, dtype=ACT_DTYPE) * 0.5
        res = torch.randn(S, HC_MULT, HIDDEN_SIZE, dtype=ACT_DTYPE) * 0.5
        post_prev = torch.rand(S, HC_MULT, 1, dtype=PARAM_DTYPE) * 2.0
        comb_prev = torch.rand(S, HC_MULT, HC_MULT, dtype=PARAM_DTYPE) * 0.25
        inputs[S] = (x, res, post_prev, comb_prev)

    records: list[dict[str, Any]] = []

    def eager_budget(S: int, base_wu: int, base_it: int) -> tuple[int, int]:
        if S >= 1024:
            return min(base_wu, 3), min(base_it, 5)
        if S >= 128:
            return min(base_wu, 5), min(base_it, 15)
        return base_wu, min(base_it, 40)

    # -----------------------------------------------------------------------
    # 1. mhc_pre_cpu (RMSNorm + GEMM + Sinkhorn20 + mix + fused out_norm)
    # -----------------------------------------------------------------------
    if "pre" in selected_ops:
        print("\n[1] mhc_pre (with fused out_norm) — latency in us")
        hdr = (
            f"{'Phase':<7s} | {'S':>5s} | {'Workload':<24s} | "
            f"{'Eager (us)':>10s} | {'Auto (us)':>10s} | {'Pack (us)':>10s} | "
            f"{'vs Eager':>8s} | {'GFLOP/s':>8s}"
        )
        print(hdr)
        print("-" * len(hdr))

        for S in s_list:
            _, res, _, _ = inputs[S]
            wu, it = default_iters(S)
            if args.warmup is not None:
                wu = args.warmup
            if args.iters is not None:
                it = args.iters
            ph, note = phase_of(S), note_of(S)

            e_ref = None
            if not args.no_eager or args.verify:
                ewu, eit = eager_budget(S, wu, it)
                e_ref, e_stats = bench_fn(
                    lambda: torch_eager_mhc_pre_with_norm(res, fn, hc_scale, hc_base, norm_weight),
                    ewu,
                    eit,
                )
            else:
                e_stats = None

            out_auto, st_auto = bench_fn(
                lambda: ops.mhc_pre_cpu(
                    res, fn, hc_scale, hc_base,
                    RMS_EPS, HC_EPS, HC_EPS, POST_MULT_VALUE, SINKHORN_ITERS,
                    norm_weight, NORM_EPS, False,
                ),
                wu,
                it,
            )
            check_finite(out_auto, f"mhc_pre_cpu S={S}")
            out_pack, st_pack = out_auto, st_auto

            if args.verify:
                verify_pre(out_auto, e_ref, f"mhc_pre_cpu S={S}")

            gflops = (2.0 * S * MIX_HC * HC_DIM) / (st_pack["median_ms"] * 1e6)
            e_str = fmt_us(e_stats["median_ms"]) if (e_stats and not args.no_eager) else f"{'skip':>9s}"
            sp_str = (
                f"{e_stats['median_ms'] / st_pack['median_ms']:7.2f}x"
                if (e_stats and not args.no_eager)
                else f"{'—':>8s}"
            )
            print(
                f"{ph:<7s} | {S:5d} | {note:<24s} | "
                f"{e_str:>10s} | {fmt_us(st_auto['median_ms']):>10s} | {fmt_us(st_pack['median_ms']):>10s} | "
                f"{sp_str:>8s} | {gflops:8.1f}"
            )

            for variant, st in (("cpu_auto", st_auto), ("cpu_prepack", st_pack)):
                records.append({
                    "case": f"mhc_pre {variant} S={S}",
                    "model": GLM53_FLASH_MODEL,
                    "op": "mhc_pre",
                    "variant": variant,
                    "phase": ph,
                    "S": S,
                    "gflops": (2.0 * S * MIX_HC * HC_DIM) / (st["median_ms"] * 1e6),
                    **st,
                })
            if e_stats and not args.no_eager:
                records.append({
                    "case": f"mhc_pre eager S={S}",
                    "model": GLM53_FLASH_MODEL,
                    "op": "mhc_pre",
                    "variant": "eager",
                    "phase": ph,
                    "S": S,
                    **e_stats,
                })

    # -----------------------------------------------------------------------
    # 2. mhc_post_cpu
    # -----------------------------------------------------------------------
    if "post" in selected_ops:
        print("\n[2] mhc_post — latency in us")
        hdr = (
            f"{'Phase':<7s} | {'S':>5s} | {'Workload':<24s} | "
            f"{'Eager (us)':>10s} | {'CPU (us)':>10s} | {'vs Eager':>8s} | {'BW (GB/s)':>9s}"
        )
        print(hdr)
        print("-" * len(hdr))

        for S in s_list:
            x, res, post_prev, comb_prev = inputs[S]
            wu, it = default_iters(S)
            if args.warmup is not None:
                wu = args.warmup
            if args.iters is not None:
                it = args.iters
            ph, note = phase_of(S), note_of(S)

            e_ref = None
            if not args.no_eager or args.verify:
                ewu, eit = eager_budget(S, wu, it)
                e_ref, e_stats = bench_fn(
                    lambda: torch_eager_mhc_post(x, res, post_prev, comb_prev),
                    ewu,
                    eit,
                )
            else:
                e_stats = None

            out_cpu, st_cpu = bench_fn(
                lambda: ops.mhc_post_cpu(x, res, post_prev, comb_prev),
                wu,
                it,
            )
            check_finite(out_cpu, f"mhc_post S={S}")
            if args.verify:
                verify_post(out_cpu, e_ref, f"mhc_post S={S}")

            # Traffic per token: read x[H] + read res[4*H] + write out[4*H] = 9*H bf16 elements
            bw_gbs = (S * (2 * HC_MULT + 1) * HIDDEN_SIZE * 2.0) / (st_cpu["median_ms"] * 1e6)
            e_str = fmt_us(e_stats["median_ms"]) if (e_stats and not args.no_eager) else f"{'skip':>9s}"
            sp_str = (
                f"{e_stats['median_ms'] / st_cpu['median_ms']:7.2f}x"
                if (e_stats and not args.no_eager)
                else f"{'—':>8s}"
            )
            print(
                f"{ph:<7s} | {S:5d} | {note:<24s} | "
                f"{e_str:>10s} | {fmt_us(st_cpu['median_ms']):>10s} | {sp_str:>8s} | {bw_gbs:9.1f}"
            )

            records.append({
                "case": f"mhc_post cpu S={S}",
                "model": GLM53_FLASH_MODEL,
                "op": "mhc_post",
                "variant": "cpu",
                "phase": ph,
                "S": S,
                "bw_gbs": bw_gbs,
                **st_cpu,
            })
            if e_stats and not args.no_eager:
                records.append({
                    "case": f"mhc_post eager S={S}",
                    "model": GLM53_FLASH_MODEL,
                    "op": "mhc_post",
                    "variant": "eager",
                    "phase": ph,
                    "S": S,
                    **e_stats,
                })

    # -----------------------------------------------------------------------
    # 3. Cross-sublayer boundary: Attn hc_post + FFN hc_ffn_pre (+ out_norm)
    # -----------------------------------------------------------------------
    if "boundary" in selected_ops:
        print("\n[3] Attn post + FFN pre boundary (Unfused CPU vs mhc_fused_post_pre_cpu) — latency in us")
        hdr = (
            f"{'Phase':<7s} | {'S':>5s} | {'Workload':<24s} | "
            f"{'Eager (us)':>10s} | {'Unfused':>10s} | {'Fused (us)':>10s} | "
            f"{'vs Unfused':>10s} | {'vs Eager':>8s}"
        )
        print(hdr)
        print("-" * len(hdr))

        for S in s_list:
            x, res, post_prev, comb_prev = inputs[S]
            wu, it = default_iters(S)
            if args.warmup is not None:
                wu = args.warmup
            if args.iters is not None:
                it = args.iters
            ph, note = phase_of(S), note_of(S)

            e_ref = None
            if not args.no_eager or args.verify:
                ewu, eit = eager_budget(S, wu, it)
                e_ref, e_stats = bench_fn(
                    lambda: torch_eager_post_pre_with_norm(
                        x, res, post_prev, comb_prev, fn, hc_scale, hc_base, norm_weight
                    ),
                    ewu,
                    eit,
                )
            else:
                e_stats = None

            def run_unfused():
                cur_res = ops.mhc_post_cpu(x, res, post_prev, comb_prev)
                post_m, comb_m, layer_in = ops.mhc_pre_cpu(
                    cur_res, fn, hc_scale, hc_base,
                    RMS_EPS, HC_EPS, HC_EPS, POST_MULT_VALUE, SINKHORN_ITERS,
                    norm_weight, NORM_EPS, False,
                )
                return cur_res, post_m, comb_m, layer_in

            out_unfused, st_unfused = bench_fn(run_unfused, wu, it)
            check_finite(out_unfused, f"boundary_unfused S={S}")

            out_fused, st_fused = bench_fn(
                lambda: ops.mhc_fused_post_pre_cpu(
                    x, res, post_prev, comb_prev, fn, hc_scale, hc_base,
                    RMS_EPS, HC_EPS, HC_EPS, POST_MULT_VALUE, SINKHORN_ITERS,
                    norm_weight, NORM_EPS, False,
                ),
                wu,
                it,
            )
            check_finite(out_fused, f"boundary_fused S={S}")

            if args.verify:
                verify_boundary(out_unfused, e_ref, f"boundary_unfused S={S}")
                verify_boundary(out_fused, e_ref, f"boundary_fused S={S}")

            e_str = fmt_us(e_stats["median_ms"]) if (e_stats and not args.no_eager) else f"{'skip':>9s}"
            vs_unfused = f"{st_unfused['median_ms'] / st_fused['median_ms']:9.2f}x"
            vs_eager = (
                f"{e_stats['median_ms'] / st_fused['median_ms']:7.2f}x"
                if (e_stats and not args.no_eager)
                else f"{'—':>8s}"
            )
            print(
                f"{ph:<7s} | {S:5d} | {note:<24s} | "
                f"{e_str:>10s} | {fmt_us(st_unfused['median_ms']):>10s} | {fmt_us(st_fused['median_ms']):>10s} | "
                f"{vs_unfused:>10s} | {vs_eager:>8s}"
            )

            for variant, st in (("cpu_unfused", st_unfused), ("cpu_fused", st_fused)):
                records.append({
                    "case": f"mhc_boundary {variant} S={S}",
                    "model": GLM53_FLASH_MODEL,
                    "op": "mhc_boundary",
                    "variant": variant,
                    "phase": ph,
                    "S": S,
                    **st,
                })
            if e_stats and not args.no_eager:
                records.append({
                    "case": f"mhc_boundary eager S={S}",
                    "model": GLM53_FLASH_MODEL,
                    "op": "mhc_boundary",
                    "variant": "eager",
                    "phase": ph,
                    "S": S,
                    **e_stats,
                })

    if args.save_json:
        save_results_json(args.save_json, meta, records)


if __name__ == "__main__":
    main()
