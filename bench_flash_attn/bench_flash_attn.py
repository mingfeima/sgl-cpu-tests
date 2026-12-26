#!/usr/bin/env python3
"""Xeon CPU `flash_attn_varlen_func` benchmark.

Measures `torch.ops.sgl_kernel.flash_attn_varlen_func` (BF16) against PyTorch
`F.scaled_dot_product_attention` across real VLM Vision/Audio Encoder, Diffusion
DiT, and Causal GQA workloads.

Default usage:
    ./run.sh flash_attn
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

# Reuse shared timing / metadata / JSON helpers from bench_gdn
_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(_ROOT / "bench_gdn"))

from common import (  # noqa: E402
    bench_fn,
    collect_metadata,
    load_cpu_ops,
    parse_str_list_arg,
    save_results_json,
)
from shapes import FLASH_ATTN_CASES, FlashAttnCase  # noqa: E402


def _make_cu_seqlens(seqlens: tuple[int, ...]) -> torch.Tensor:
    cu = torch.zeros(len(seqlens) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(torch.tensor(seqlens, dtype=torch.int32), dim=0)
    return cu


def _estimate_flops(case: FlashAttnCase) -> float:
    total = 0.0
    for sq, sk in zip(case.seqlens_q, case.seqlens_k):
        # QK^T: 2 * sq * sk * D, PV: 2 * sq * sk * Dv
        pair = 2.0 * sq * sk * (case.head_dim + case.head_dim_v)
        if case.causal:
            # Approximate causal triangle (exact when sq == sk)
            pair *= 0.5
        total += case.num_heads * pair
    return total


def _default_iters(flops: float) -> tuple[int, int]:
    if flops >= 1e11:
        return 3, 8
    if flops >= 1e10:
        return 4, 12
    return 5, 20


def _sdpa_varlen_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seqlens_q: tuple[int, ...],
    seqlens_k: tuple[int, ...],
    causal: bool,
    sm_scale: float,
    enable_gqa: bool,
) -> torch.Tensor:
    # Fast fixed-length path avoids per-sequence Python slicing overhead
    if len(set(seqlens_q)) == 1 and len(set(seqlens_k)) == 1:
        B = len(seqlens_q)
        sq, sk = seqlens_q[0], seqlens_k[0]
        q4 = q.view(B, sq, q.shape[1], q.shape[2]).transpose(1, 2)
        k4 = k.view(B, sk, k.shape[1], k.shape[2]).transpose(1, 2)
        v4 = v.view(B, sk, v.shape[1], v.shape[2]).transpose(1, 2)
        if causal and sq != sk:
            row_idx = torch.arange(sq).unsqueeze(1)
            col_idx = torch.arange(sk).unsqueeze(0)
            mask = col_idx <= (row_idx + sk - sq)
            out4 = F.scaled_dot_product_attention(
                q4, k4, v4, attn_mask=mask, scale=sm_scale, enable_gqa=enable_gqa
            )
        else:
            out4 = F.scaled_dot_product_attention(
                q4, k4, v4, is_causal=causal, scale=sm_scale, enable_gqa=enable_gqa
            )
        return out4.transpose(1, 2).reshape(B * sq, q.shape[1], v.shape[2])

    out = torch.empty(q.shape[0], q.shape[1], v.shape[2], dtype=q.dtype, device=q.device)
    oq = ok = 0
    for sq, sk in zip(seqlens_q, seqlens_k):
        q4 = q[oq : oq + sq].unsqueeze(0).transpose(1, 2)
        k4 = k[ok : ok + sk].unsqueeze(0).transpose(1, 2)
        v4 = v[ok : ok + sk].unsqueeze(0).transpose(1, 2)
        out4 = F.scaled_dot_product_attention(
            q4, k4, v4, is_causal=causal, scale=sm_scale, enable_gqa=enable_gqa
        )
        out[oq : oq + sq] = out4.transpose(1, 2).squeeze(0)
        oq += sq
        ok += sk
    return out


def _filter_cases(
    cases: list[FlashAttnCase],
    model_filters: list[str] | None,
    cat_filters: list[str] | None,
    shape_filters: list[str] | None,
) -> list[FlashAttnCase]:
    out = []
    for c in cases:
        if model_filters and not any(m in c.model.lower() or m in c.name.lower() for m in model_filters):
            continue
        if cat_filters and c.category not in cat_filters:
            continue
        if shape_filters and not any(s in c.name.lower() for s in shape_filters):
            continue
        out.append(c)
    return out


def _format_seqlens(seqlens: tuple[int, ...]) -> str:
    if len(seqlens) == 1:
        return f"1x{seqlens[0]}"
    if len(set(seqlens)) == 1:
        return f"{len(seqlens)}x{seqlens[0]}"
    return f"B={len(seqlens)},T={sum(seqlens)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Xeon CPU flash_attn_varlen_func benchmark.")
    parser.add_argument("--models", nargs="*", default=None, help="Filter by model name substring.")
    parser.add_argument("--categories", nargs="*", default=None, help="Filter by category: vision, dit, causal_gqa.")
    parser.add_argument("--shapes", nargs="*", default=None, help="Filter by case name substring.")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--verify", action="store_true", help="Also check max abs diff vs SDPA.")
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_interop_threads(1)
    ops, loaded_from = load_cpu_ops()
    flash_attn_varlen_func = ops.flash_attn_varlen_func

    model_filters = parse_str_list_arg(args.models, ()) if args.models else None
    cat_filters = (
        parse_str_list_arg(args.categories, (), allowed=("vision", "dit", "causal_gqa"))
        if args.categories
        else None
    )
    shape_filters = parse_str_list_arg(args.shapes, ()) if args.shapes else None

    cases = _filter_cases(FLASH_ATTN_CASES, model_filters, cat_filters, shape_filters)
    if not cases:
        avail = sorted({c.model for c in FLASH_ATTN_CASES})
        raise SystemExit(f"No matching cases. Available models: {', '.join(avail)}")

    meta = collect_metadata(loaded_from, args.label)
    print(
        f"Label: {meta['label']} | Threads: {meta['num_threads']} | "
        f"PyTorch: {meta['torch_version']} | Ops: {loaded_from} | Dtype: bf16"
    )

    hdr = (
        f"{'Model':<16s} | {'Case':<28s} | {'H/Hkv/D/Dv':<14s} | {'Seqs':<12s} | {'C':>1s} | "
        f"{'SDPA(ms)':>9s} | {'AMX(ms)':>9s} | {'vs SDPA':>7s} | {'TFLOP/s':>7s}"
    )
    if args.verify:
        hdr += f" | {'MaxDiff':>8s}"
    print("\n" + hdr)
    print("-" * len(hdr))

    records: list[dict[str, Any]] = []
    dtype = torch.bfloat16

    for case in cases:
        torch.manual_seed(args.seed)
        total_q = sum(case.seqlens_q)
        total_k = sum(case.seqlens_k)
        cu_q = _make_cu_seqlens(case.seqlens_q)
        cu_k = _make_cu_seqlens(case.seqlens_k)
        max_sq = max(case.seqlens_q)
        max_sk = max(case.seqlens_k)
        sm_scale = 1.0 / math.sqrt(case.head_dim)
        enable_gqa = case.num_heads != case.num_heads_kv

        q = torch.randn(total_q, case.num_heads, case.head_dim, dtype=dtype)
        k = torch.randn(total_k, case.num_heads_kv, case.head_dim, dtype=dtype)
        v = torch.randn(total_k, case.num_heads_kv, case.head_dim_v, dtype=dtype)

        flops = _estimate_flops(case)
        wu, it = _default_iters(flops)
        if args.warmup is not None:
            wu = args.warmup
        if args.iters is not None:
            it = args.iters

        ref_out, ref_st = bench_fn(
            lambda: _sdpa_varlen_ref(
                q, k, v, case.seqlens_q, case.seqlens_k, case.causal, sm_scale, enable_gqa
            ),
            warmup=wu,
            iters=it,
        )
        amx_out, amx_st = bench_fn(
            lambda: flash_attn_varlen_func(
                q,
                k,
                v,
                cu_q,
                cu_k,
                max_seqlen_q=max_sq,
                max_seqlen_k=max_sk,
                softmax_scale=sm_scale,
                causal=case.causal,
            ),
            warmup=wu,
            iters=it,
        )

        assert torch.isfinite(amx_out).all(), f"Non-finite output in case {case.name}"

        sdpa_ms = ref_st["median_ms"]
        amx_ms = amx_st["median_ms"]
        speedup = sdpa_ms / amx_ms if amx_ms > 0 else float("nan")
        tflops = flops / (amx_ms * 1e-3) / 1e12 if amx_ms > 0 else float("nan")

        shape_str = f"{case.num_heads}/{case.num_heads_kv}/{case.head_dim}/{case.head_dim_v}"
        seq_str = _format_seqlens(case.seqlens_q)
        c_str = "Y" if case.causal else "N"
        row = (
            f"{case.model:<16s} | {case.name:<28s} | {shape_str:<14s} | {seq_str:<12s} | {c_str:>1s} | "
            f"{sdpa_ms:9.3f} | {amx_ms:9.3f} | {speedup:6.2f}x | {tflops:7.2f}"
        )
        max_diff = None
        if args.verify:
            max_diff = (amx_out.float() - ref_out.float()).abs().max().item()
            row += f" | {max_diff:8.4f}"
        print(row)

        records.append(
            {
                "case": case.name,
                "op": "flash_attn_varlen_func",
                "phase": "prefill",
                "model": case.model,
                "category": case.category,
                "causal": case.causal,
                "num_heads": case.num_heads,
                "num_heads_kv": case.num_heads_kv,
                "head_dim": case.head_dim,
                "head_dim_v": case.head_dim_v,
                "seqlens_q": list(case.seqlens_q),
                "seqlens_k": list(case.seqlens_k),
                "sdpa_median_ms": sdpa_ms,
                "speedup_vs_sdpa": speedup,
                "tflops": tflops,
                "max_diff": max_diff,
                **amx_st,
            }
        )

    if args.save_json:
        save_results_json(args.save_json, meta, records)


if __name__ == "__main__":
    main()
