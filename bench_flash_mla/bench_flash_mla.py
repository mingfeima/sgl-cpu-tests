#!/usr/bin/env python3
"""Xeon CPU `flash_mla_sparse_fwd_cpu` benchmark.

Measures `torch.ops.sgl_kernel.flash_mla_sparse_fwd_cpu` (BF16 and packed DSA FP8 KV)
across GLM-5-Next (NoPE MLA), DeepSeek-V3.2, and DeepSeek-V4.1 (attn_sink + topk_length)
decode & prefill workloads.

Default usage:
    ./run.sh flash_mla
    ./run.sh flash_mla --categories decode --verify
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(_ROOT / "bench_gdn"))

from common import (  # noqa: E402
    bench_fn,
    collect_metadata,
    load_cpu_ops,
    parse_str_list_arg,
    save_results_json,
)
from shapes import FLASH_MLA_CASES, FlashMlaCase  # noqa: E402


def _pack_dsa_fp8_kv(
    kv_bf16: torch.Tensor, d_nope: int, d_rope: int, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    S = kv_bf16.shape[0]
    kv_2d = kv_bf16.reshape(S, d_nope + d_rope)
    num_tiles = d_nope // group_size
    fp8_max = torch.finfo(torch.float8_e4m3fn).max

    nope_f32 = kv_2d[:, :d_nope].float().view(S, num_tiles, group_size)
    amax = nope_f32.abs().amax(dim=-1).clamp(min=1e-12)
    scales = amax / fp8_max
    nope_q = (nope_f32 / scales.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(
        torch.float8_e4m3fn
    )
    dequant_nope = (nope_q.float() * scales.unsqueeze(-1)).view(S, d_nope).to(
        torch.bfloat16
    )

    dim_quant = d_nope + num_tiles * 4 + d_rope * 2
    packed_u8 = torch.empty((S, dim_quant), dtype=torch.uint8)
    packed_u8[:, :d_nope] = nope_q.view(S, d_nope).view(torch.uint8)
    packed_u8[:, d_nope : d_nope + num_tiles * 4] = scales.contiguous().view(torch.uint8)
    if d_rope > 0:
        rope_bf16 = kv_2d[:, d_nope:].contiguous()
        packed_u8[:, d_nope + num_tiles * 4 :] = rope_bf16.view(torch.uint8)
        dequant_bf16 = torch.cat([dequant_nope, rope_bf16], dim=-1)
    else:
        dequant_bf16 = dequant_nope

    return packed_u8.view(torch.float8_e4m3fn).unsqueeze(1), dequant_bf16.unsqueeze(1)


def _torch_sparse_mla_ref(
    q: torch.Tensor,
    kv_bf16: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
) -> torch.Tensor:
    T, H, d_qk = q.shape
    idx = indices[:, 0, :]
    topk = idx.shape[-1]
    kv_flat = kv_bf16.reshape(-1, d_qk)
    valid = idx >= 0
    if topk_length is not None:
        pos = torch.arange(topk)[None, :]
        valid = valid & (pos < topk_length[:, None])
    safe_idx = idx.clamp(min=0).long()
    k_sel = kv_flat[safe_idx]
    v_sel = k_sel[..., :d_v]
    scores = torch.einsum("thd,tkd->thk", q.float(), k_sel.float()) * sm_scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    max_logits = scores.max(dim=-1).values
    if attn_sink is not None:
        sink_f32 = attn_sink.float()[None, :]
        m = torch.maximum(max_logits, sink_f32)
    else:
        m = max_logits
    m_safe = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    exp_s = torch.exp(scores - m_safe[..., None])
    exp_s = torch.where(valid[:, None, :], exp_s, torch.zeros_like(exp_s))
    sum_exp = exp_s.sum(dim=-1)
    if attn_sink is not None:
        sum_exp = sum_exp + torch.exp(sink_f32 - m_safe)
    probs = exp_s / sum_exp.clamp(min=1e-30)[..., None]
    return torch.einsum("thk,tkd->thd", probs, v_sel.float()).to(q.dtype)


def _estimate_flops(case: FlashMlaCase, eff_topk: float) -> float:
    return 2.0 * case.num_tokens * case.num_heads * eff_topk * (case.d_qk + case.d_v)


def _estimate_bytes(case: FlashMlaCase, eff_topk: float) -> float:
    row_bytes = (
        case.d_v + (case.d_v // 128) * 4 + (case.d_qk - case.d_v) * 2
        if case.use_fp8
        else case.d_qk * 2
    )
    q_bytes = case.num_tokens * case.num_heads * case.d_qk * 2
    out_bytes = case.num_tokens * case.num_heads * case.d_v * 2
    kv_bytes = case.num_tokens * eff_topk * row_bytes
    idx_bytes = case.num_tokens * eff_topk * 4
    return q_bytes + out_bytes + kv_bytes + idx_bytes


def _default_iters(flops: float) -> tuple[int, int]:
    if flops >= 1e11:
        return 3, 8
    if flops >= 1e10:
        return 4, 12
    if flops >= 1e9:
        return 6, 20
    return 15, 60


def _filter_cases(
    cases: list[FlashMlaCase],
    model_filters: list[str] | None,
    cat_filters: list[str] | None,
    shape_filters: list[str] | None,
) -> list[FlashMlaCase]:
    out = []
    for c in cases:
        if model_filters and not any(
            m in c.model.lower() or m in c.name.lower() for m in model_filters
        ):
            continue
        if cat_filters and c.category not in cat_filters:
            continue
        if shape_filters and not any(s in c.name.lower() for s in shape_filters):
            continue
        out.append(c)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Xeon CPU flash_mla_sparse_fwd_cpu benchmark.")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument("--shapes", nargs="*", default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--verify", action="store_true", help="Verify max abs diff vs PyTorch ref.")
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_interop_threads(1)
    ops, loaded_from = load_cpu_ops()
    flash_mla_sparse_fwd_cpu = ops.flash_mla_sparse_fwd_cpu

    model_filters = parse_str_list_arg(args.models, ()) if args.models else None
    cat_filters = (
        parse_str_list_arg(args.categories, (), allowed=("decode", "prefill"))
        if args.categories
        else None
    )
    shape_filters = parse_str_list_arg(args.shapes, ()) if args.shapes else None

    cases = _filter_cases(FLASH_MLA_CASES, model_filters, cat_filters, shape_filters)
    if not cases:
        avail = sorted({c.model for c in FLASH_MLA_CASES})
        raise SystemExit(f"No matching cases. Available models: {', '.join(avail)}")

    meta = collect_metadata(loaded_from, args.label)
    print(
        f"Label: {meta['label']} | Threads: {meta['num_threads']} | "
        f"PyTorch: {meta['torch_version']} | Ops: {loaded_from}"
    )

    hdr = (
        f"{'Model':<14s} | {'Case':<34s} | {'T/H/Dqk/Dv/K':<22s} | {'KV':<4s} | "
        f"{'AMX(ms)':>9s} | {'TFLOP/s':>7s} | {'EffBW(GB/s)':>11s}"
    )
    if args.verify:
        hdr += f" | {'MaxDiff':>8s}"
    print("\n" + hdr)
    print("-" * len(hdr))

    records: list[dict[str, Any]] = []

    for case in cases:
        torch.manual_seed(args.seed)
        sm_scale = 1.0 / math.sqrt(case.d_qk)
        q = torch.randn(case.num_tokens, case.num_heads, case.d_qk, dtype=torch.bfloat16)
        kv_bf16 = torch.randn(case.kv_pool_size, 1, case.d_qk, dtype=torch.bfloat16)
        indices = torch.randint(
            0, case.kv_pool_size, (case.num_tokens, 1, case.topk), dtype=torch.int32
        )
        attn_sink = torch.randn(case.num_heads, dtype=torch.float32) * 0.5 if case.with_sink else None
        topk_length = None
        eff_topk = float(case.topk)
        if case.with_topk_length:
            topk_length = torch.randint(
                case.topk // 2, case.topk + 1, (case.num_tokens,), dtype=torch.int32
            )
            eff_topk = topk_length.float().mean().item()

        if case.use_fp8:
            kv_in, kv_ref = _pack_dsa_fp8_kv(kv_bf16, case.d_v, case.d_qk - case.d_v)
        else:
            kv_in, kv_ref = kv_bf16, kv_bf16

        flops = _estimate_flops(case, eff_topk)
        total_bytes = _estimate_bytes(case, eff_topk)
        wu, it = _default_iters(flops)
        if args.warmup is not None:
            wu = args.warmup
        if args.iters is not None:
            it = args.iters

        (amx_out, _, _), st = bench_fn(
            lambda: flash_mla_sparse_fwd_cpu(
                q, kv_in, indices, sm_scale, case.d_v, attn_sink, topk_length
            ),
            warmup=wu,
            iters=it,
        )
        assert torch.isfinite(amx_out).all(), f"Non-finite output in {case.name}"

        amx_ms = st["median_ms"]
        tflops = flops / (amx_ms * 1e-3) / 1e12 if amx_ms > 0 else float("nan")
        bw_gbs = total_bytes / (amx_ms * 1e-3) / 1e9 if amx_ms > 0 else float("nan")

        shape_str = f"{case.num_tokens}/{case.num_heads}/{case.d_qk}/{case.d_v}/{case.topk}"
        kv_str = "fp8" if case.use_fp8 else "bf16"
        row = (
            f"{case.model:<14s} | {case.name:<34s} | {shape_str:<22s} | {kv_str:<4s} | "
            f"{amx_ms:9.3f} | {tflops:7.2f} | {bw_gbs:11.1f}"
        )

        max_diff = None
        if args.verify:
            # Verify on up to first 16 tokens for large prefill to keep ref memory bounded
            vt = min(case.num_tokens, 16)
            ref_out = _torch_sparse_mla_ref(
                q[:vt],
                kv_ref,
                indices[:vt],
                sm_scale,
                case.d_v,
                attn_sink,
                topk_length[:vt] if topk_length is not None else None,
            )
            max_diff = (amx_out[:vt].float() - ref_out.float()).abs().max().item()
            row += f" | {max_diff:8.4f}"
        print(row)

        records.append(
            {
                "case": case.name,
                "op": "flash_mla_sparse_fwd_cpu",
                "model": case.model,
                "category": case.category,
                "kv_dtype": kv_str,
                "median_ms": amx_ms,
                "tflops": tflops,
                "eff_bw_gbs": bw_gbs,
                "max_diff": max_diff,
            }
        )

    if args.save_json:
        save_results_json(args.save_json, meta, records)
        print(f"\nSaved JSON to {args.save_json}")


if __name__ == "__main__":
    main()
