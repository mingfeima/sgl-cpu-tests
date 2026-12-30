#!/usr/bin/env python3
"""Xeon CPU GEMM Benchmark — runs all supported dtypes across [M] x [N, K].

Default usage (runs everything):
    ./run.sh gemm
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import torch

from common import (
    CPUQuantAlgo,
    CPUQuantMethod,
    bench_fn,
    collect_metadata,
    default_iters,
    default_mxfp4_method,
    load_cpu_ops,
    pack_mxfp4_weight,
    parse_dtype,
    parse_dtypes_arg,
    parse_int_list_arg,
    parse_str_list_arg,
    save_results_json,
)
from shapes import GEMM_M_LIST, GEMM_SHAPES

DEFAULT_DTYPES = (
    "onednn_bf16",
    "bf16",
    "int8",
    "fp8",
    "mxfp4",
    "int4_g32",
    "int4_g128",
)

# `mxfp4_w4a16` can still be explicitly selected via `--dtypes` if needed.
ALL_DTYPES = DEFAULT_DTYPES + ("mxfp4_w4a16",)

COL_LABELS = {
    "onednn_bf16": "onednn",
    "bf16": "bf16",
    "int8": "int8",
    "fp8": "fp8",
    "mxfp4": "mxfp4",
    "mxfp4_w4a16": "fp4_a16",
    "int4_g32": "int4_g32",
    "int4_g128": "int4_g128",
}


def make_int4_gemm_weights(
    ops, N: int, K: int, group_size: int, algo: CPUQuantAlgo, is_symmetric: bool, act_dtype: torch.dtype
):
    if algo == CPUQuantAlgo.GPTQ:
        qweight = torch.randint(-128, 128, (K // 8, N), dtype=torch.int32)
        if is_symmetric:
            qzeros = torch.full((K // group_size, N // 8), 0x77777777, dtype=torch.int32)
        else:
            qzeros = torch.randint(0, 10, (K // group_size, N // 8), dtype=torch.int32)
    else:
        qweight = torch.randint(-128, 128, (K, N // 8), dtype=torch.int32)
        qzeros = torch.randint(0, 10, (K // group_size, N // 8), dtype=torch.int32)
    scales = (torch.rand(K // group_size, N) * 0.05 + 0.01).to(act_dtype)
    return ops.convert_weight_packed_scale_zp(
        qweight, qzeros, scales, int(algo), is_symmetric=is_symmetric
    )


def prepare_weights(
    ops,
    N: int,
    K: int,
    dtypes: list[str],
    act_dtype: torch.dtype,
    int4_algo: CPUQuantAlgo,
    is_symmetric: bool,
    seed: int,
) -> dict[str, Any]:
    """Pack weights once per (N, K) so all M values reuse the same packed tensors."""
    torch.manual_seed(seed)
    weights: dict[str, Any] = {}

    if "onednn_bf16" in dtypes or "bf16" in dtypes:
        w_bf16 = torch.randn(N, K, dtype=act_dtype) * 0.1
        if "onednn_bf16" in dtypes:
            weights["onednn_bf16"] = w_bf16.t()
        if "bf16" in dtypes:
            weights["bf16"] = ops.convert_weight_packed(w_bf16)

    if "int8" in dtypes and N % 32 == 0:
        w = torch.randint(-128, 128, (N, K), dtype=torch.int8)
        weights["int8"] = (ops.convert_weight_packed(w), torch.rand(N, dtype=torch.float32) * 0.01)

    if "fp8" in dtypes and N % 16 == 0:
        w = torch.randn(N, K).clamp(-4, 4).to(torch.float8_e4m3fn)
        s = torch.rand(math.ceil(N / 128), math.ceil(K / 128), dtype=torch.float32) * 0.01
        weights["fp8"] = (ops.convert_weight_packed(w), s)

    if ("mxfp4" in dtypes or "mxfp4_w4a16" in dtypes) and N % 32 == 0:
        w4 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
        s4 = torch.randint(120, 130, (N, K // 32), dtype=torch.uint8)
        if "mxfp4" in dtypes:
            qm = default_mxfp4_method(ops)
            wp, sp, sh = pack_mxfp4_weight(ops, w4, s4, qm)
            weights["mxfp4"] = (qm, wp, sp, sh)
        if "mxfp4_w4a16" in dtypes:
            wp, sp, _ = pack_mxfp4_weight(ops, w4, s4, CPUQuantMethod.MXFP4_W4A16)
            weights["mxfp4_w4a16"] = (CPUQuantMethod.MXFP4_W4A16, wp, sp, None)

    for dt, gs in (("int4_g32", 32), ("int4_g128", 128)):
        if dt in dtypes and K % gs == 0 and N % 32 == 0:
            weights[dt] = make_int4_gemm_weights(ops, N, K, gs, int4_algo, is_symmetric, act_dtype)

    return weights


def run_dtype(ops, dt: str, a: torch.Tensor, w_entry: Any, act_dtype: torch.dtype, warmup: int, iters: int):
    if dt == "onednn_bf16":
        fn = lambda: torch.matmul(a, w_entry)
    elif dt == "bf16":
        fn = lambda: ops.weight_packed_linear(a, w_entry, None, True)
    elif dt == "int8":
        wp, s = w_entry
        fn = lambda: ops.int8_scaled_mm_with_quant(a, wp, s, None, act_dtype, True)
    elif dt == "fp8":
        wp, s = w_entry
        fn = lambda: ops.fp8_scaled_mm_cpu(a, wp, s, [128, 128], None, act_dtype, True)
    elif dt in ("mxfp4", "mxfp4_w4a16"):
        qm, wp, sp, sh = w_entry
        if qm == CPUQuantMethod.MXFP4_W4A8_INT8:
            fn = lambda: ops.mxfp4_w4a8_scaled_mm_cpu(a, wp, sp, sh, None)
        else:
            fn = lambda: ops.mxfp4_scaled_mm_cpu(a, wp, sp, None, True)
    elif dt in ("int4_g32", "int4_g128"):
        wp, zp, sp = w_entry
        fn = lambda: ops.int4_scaled_mm_cpu(a, wp, zp, sp, None)
    else:
        raise ValueError(f"Unknown dtype: {dt}")

    out, stats = bench_fn(fn, warmup=warmup, iters=iters)
    if not torch.isfinite(out).all():
        raise RuntimeError(f"Non-finite output detected for {dt}")
    return stats


def parse_gemm_shapes(raw: list[str] | None) -> list[tuple[int, int, str]]:
    """Parse --shapes (`NxK` or `NxK:model`, space/comma-separated). Default: all GEMM_SHAPES."""
    if not raw:
        return list(GEMM_SHAPES)
    known = {(n, k): m for n, k, m in GEMM_SHAPES}
    out: list[tuple[int, int, str]] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" in tok:
                nk_part, model = tok.split(":", 1)
            else:
                nk_part, model = tok, None
            parts = nk_part.lower().replace("/", "x").split("x")
            if len(parts) != 2:
                raise SystemExit(f"Invalid GEMM shape '{tok}'. Expected NxK (e.g. 4096x4096).")
            N, K = int(parts[0]), int(parts[1])
            out.append((N, K, model or known.get((N, K), "custom")))
    return out


def main():
    parser = argparse.ArgumentParser(description="Xeon CPU GEMM Benchmark (all dtypes x shapes)")
    parser.add_argument(
        "--dtypes",
        nargs="+",
        default=None,
        help=f"Optional dtype filter (default: all). Choices: {', '.join(ALL_DTYPES)}",
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=None,
        help="Optional NxK shapes (default: all in shapes.py), e.g. --shapes 4096x4096 2880x2880",
    )
    parser.add_argument("--M", nargs="+", default=None, help="Optional M values (default: all in shapes.py).")
    parser.add_argument("--models", nargs="+", default=None, help="Optional substring filter on model name.")
    parser.add_argument("--int4-algo", choices=["gptq", "awq"], default="gptq")
    parser.add_argument("--asymmetric", action="store_true", help="Use asymmetric INT4 qzeros.")
    parser.add_argument("--act-dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_interop_threads(1)
    ops, loaded_from = load_cpu_ops()
    act_dtype = parse_dtype(args.act_dtype)
    int4_algo = CPUQuantAlgo.GPTQ if args.int4_algo == "gptq" else CPUQuantAlgo.AWQ
    mxfp4_mode = default_mxfp4_method(ops).name

    dtypes = parse_dtypes_arg(args.dtypes, DEFAULT_DTYPES, ALL_DTYPES)
    m_list = parse_int_list_arg(args.M, GEMM_M_LIST)
    shapes = parse_gemm_shapes(args.shapes)
    model_filters = parse_str_list_arg(args.models)
    if model_filters:
        available = sorted({s[2] for s in shapes})
        shapes = [s for s in shapes if any(f.lower() in s[2].lower() for f in model_filters)]
        if not shapes:
            raise SystemExit(
                f"No GEMM shapes matched --models {model_filters}. Available: {', '.join(available)}"
            )

    meta = collect_metadata(loaded_from, ops, label=args.label)
    meta["benchmark"] = "gemm"
    meta["act_dtype"] = args.act_dtype
    meta["mxfp4_mode"] = mxfp4_mode

    print(
        f"GEMM Benchmark (median ms) | Label={meta['label']} | Threads={meta['num_threads']} | "
        f"PyTorch={meta['torch_version']} | Ops={meta['loaded_from']} | MXFP4={mxfp4_mode}"
    )
    col_hdr = " | ".join(f"{COL_LABELS[dt]:>9s}" for dt in dtypes)
    header = f"{'Model':<16s} | {'N x K':<11s} | {'M':>5s} | {col_hdr}"
    print(header)
    print("-" * len(header))

    records: list[dict[str, Any]] = []
    for N, K, model in shapes:
        weights = prepare_weights(
            ops, N, K, dtypes, act_dtype, int4_algo, not args.asymmetric, args.seed
        )
        for M in m_list:
            warmup, iters = default_iters(M, is_moe=False)
            if args.warmup is not None:
                warmup = args.warmup
            if args.iters is not None:
                iters = args.iters

            torch.manual_seed(args.seed)
            a = torch.randn(M, K, dtype=act_dtype) * 0.1

            cells: list[str] = []
            for dt in dtypes:
                if dt not in weights:
                    cells.append(f"{'n/a':>9s}")
                    continue
                stats = run_dtype(ops, dt, a, weights[dt], act_dtype, warmup, iters)
                cells.append(f"{stats['median_ms']:9.3f}")
                records.append({
                    "case": f"{model} {dt} {M}x{N}x{K}",
                    "model": model,
                    "dtype": dt,
                    "M": M,
                    "N": N,
                    "K": K,
                    **stats,
                })
            print(f"{model:<16s} | {f'{N}x{K}':<11s} | {M:5d} | " + " | ".join(cells))
        print("-" * len(header))

    if args.save_json:
        save_results_json(args.save_json, meta, records)


if __name__ == "__main__":
    main()
