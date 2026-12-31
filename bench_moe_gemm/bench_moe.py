#!/usr/bin/env python3
"""Xeon CPU Fused MoE Benchmark — runs all supported dtypes across [M] x [E, topk, N, K].

Default usage (runs everything):
    ./run.sh moe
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
from shapes import MOE_M_LIST, MOE_SHAPES

DEFAULT_DTYPES = (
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
    "bf16": "bf16",
    "int8": "int8",
    "fp8": "fp8",
    "mxfp4": "mxfp4",
    "mxfp4_w4a16": "fp4_a16",
    "int4_g32": "int4_g32",
    "int4_g128": "int4_g128",
}


def make_int4_moe_weights(
    ops,
    E: int,
    K: int,
    N: int,
    group_size: int,
    algo: CPUQuantAlgo,
    is_symmetric: bool,
    act_dtype: torch.dtype,
):
    if algo == CPUQuantAlgo.GPTQ:
        w1 = torch.randint(-128, 128, (E, K // 8, 2 * N), dtype=torch.int32)
        w2 = torch.randint(-128, 128, (E, N // 8, K), dtype=torch.int32)
        if is_symmetric:
            z1 = torch.full((E, K // group_size, 2 * N // 8), 0x77777777, dtype=torch.int32)
            z2 = torch.full((E, N // group_size, K // 8), 0x77777777, dtype=torch.int32)
        else:
            z1 = torch.randint(0, 10, (E, K // group_size, 2 * N // 8), dtype=torch.int32)
            z2 = torch.randint(0, 10, (E, N // group_size, K // 8), dtype=torch.int32)
    else:
        w1 = torch.randint(-128, 128, (E, K, 2 * N // 8), dtype=torch.int32)
        w2 = torch.randint(-128, 128, (E, N, K // 8), dtype=torch.int32)
        z1 = torch.randint(0, 10, (E, K // group_size, 2 * N // 8), dtype=torch.int32)
        z2 = torch.randint(0, 10, (E, N // group_size, K // 8), dtype=torch.int32)

    s1 = (torch.rand(E, K // group_size, 2 * N) * 0.05 + 0.01).to(act_dtype)
    s2 = (torch.rand(E, N // group_size, K) * 0.05 + 0.01).to(act_dtype)

    w1p, z1p, s1p = ops.convert_weight_packed_scale_zp(
        w1, z1, s1, int(algo), is_symmetric=is_symmetric
    )
    w2p, z2p, s2p = ops.convert_weight_packed_scale_zp(
        w2, z2, s2, int(algo), is_symmetric=is_symmetric
    )
    return w1p, w2p, s1p, s2p, z1p, z2p


def make_routing(M: int, E: int, topk: int, routing: str = "uniform", zipf_alpha: float = 1.0):
    logits = torch.randn(M, E, dtype=torch.float32)
    if routing in ("zipf", "zipf_clustered"):
        bias = -zipf_alpha * torch.log(torch.arange(1, E + 1, dtype=torch.float32))
        if routing == "zipf":
            bias = bias[torch.randperm(E)]
        logits = logits + bias
    scores = torch.softmax(logits, dim=-1)
    topk_weights, topk_ids = torch.topk(scores, topk)
    return topk_weights, topk_ids.to(torch.int32)


def prepare_weights(
    ops,
    E: int,
    N: int,
    K: int,
    has_bias: bool,
    dtypes: list[str],
    act_dtype: torch.dtype,
    int4_algo: CPUQuantAlgo,
    is_symmetric: bool,
    seed: int,
) -> dict[str, Any]:
    """Pack MoE weights once per shape so all M values reuse them."""
    torch.manual_seed(seed)
    weights: dict[str, Any] = {}

    if has_bias:
        weights["_bias"] = (
            torch.randn(E, 2 * N, dtype=torch.float32) * 0.05,
            torch.randn(E, K, dtype=torch.float32) * 0.05,
        )

    if "bf16" in dtypes:
        w1 = torch.randn(E, 2 * N, K, dtype=act_dtype) * 0.1
        w2 = torch.randn(E, K, N, dtype=act_dtype) * 0.1
        weights["bf16"] = (ops.convert_weight_packed(w1), ops.convert_weight_packed(w2))

    if "int8" in dtypes:
        w1 = torch.randint(-128, 128, (E, 2 * N, K), dtype=torch.int8)
        w2 = torch.randint(-128, 128, (E, K, N), dtype=torch.int8)
        w1s = torch.rand(E, 2 * N, dtype=torch.float32) * 0.01
        w2s = torch.rand(E, K, dtype=torch.float32) * 0.01
        weights["int8"] = (ops.convert_weight_packed(w1), ops.convert_weight_packed(w2), w1s, w2s)

    if "fp8" in dtypes:
        w1 = torch.randn(E, 2 * N, K).clamp(-4, 4).to(torch.float8_e4m3fn)
        w2 = torch.randn(E, K, N).clamp(-4, 4).to(torch.float8_e4m3fn)
        w1s = torch.rand(E, math.ceil(2 * N / 128), math.ceil(K / 128), dtype=torch.float32) * 0.01
        w2s = torch.rand(E, math.ceil(K / 128), math.ceil(N / 128), dtype=torch.float32) * 0.01
        weights["fp8"] = (ops.convert_weight_packed(w1), ops.convert_weight_packed(w2), w1s, w2s)

    if "mxfp4" in dtypes or "mxfp4_w4a16" in dtypes:
        w1 = torch.randint(0, 256, (E, 2 * N, K // 2), dtype=torch.uint8)
        w2 = torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8)
        s1 = torch.randint(120, 130, (E, 2 * N, K // 32), dtype=torch.uint8)
        s2 = torch.randint(120, 130, (E, K, N // 32), dtype=torch.uint8)
        if "mxfp4" in dtypes:
            qm = default_mxfp4_method(ops)
            w1p, w1s, w1sh = pack_mxfp4_weight(ops, w1, s1, qm)
            w2p, w2s, w2sh = pack_mxfp4_weight(ops, w2, s2, qm)
            weights["mxfp4"] = (qm, w1p, w2p, w1s, w2s, w1sh, w2sh)
        if "mxfp4_w4a16" in dtypes:
            w1p, w1s, _ = pack_mxfp4_weight(ops, w1, s1, CPUQuantMethod.MXFP4_W4A16)
            w2p, w2s, _ = pack_mxfp4_weight(ops, w2, s2, CPUQuantMethod.MXFP4_W4A16)
            weights["mxfp4_w4a16"] = (CPUQuantMethod.MXFP4_W4A16, w1p, w2p, w1s, w2s, None, None)

    for dt, gs in (("int4_g32", 32), ("int4_g128", 128)):
        if dt in dtypes and K % gs == 0 and N % gs == 0:
            weights[dt] = make_int4_moe_weights(
                ops, E, K, N, gs, int4_algo, is_symmetric, act_dtype
            )

    return weights


def run_dtype(
    ops,
    dt: str,
    a: torch.Tensor,
    tw: torch.Tensor,
    tid: torch.Tensor,
    weights: dict[str, Any],
    act_kind: str,
    has_bias: bool,
    warmup: int,
    iters: int,
):
    use_swiglu = act_kind == "swiglu" and dt in ("mxfp4", "mxfp4_w4a16")
    w1_bias, w2_bias = weights["_bias"] if (has_bias and use_swiglu) else (None, None)
    alpha = 1.702 if use_swiglu else None
    limit = 7.0 if use_swiglu else None

    if use_swiglu:
        activation = None
    elif act_kind == "gelu":
        activation = "silu" if dt == "int8" else "gelu"
    else:
        activation = "silu"

    w = weights[dt]
    if dt == "bf16":
        w1p, w2p = w
        fn = lambda: ops.fused_experts_cpu(
            a, w1p, w2p, tw, tid, False, int(CPUQuantMethod.UNQUANT),
            None, None, None, None, None, None, None, None, None, True, activation,
        )
    elif dt == "int8":
        w1p, w2p, w1s, w2s = w
        fn = lambda: ops.fused_experts_cpu(
            a, w1p, w2p, tw, tid, False, int(CPUQuantMethod.INT8_W8A8),
            w1s, w2s, None, None, None, None, None, None, None, True, activation,
        )
    elif dt == "fp8":
        w1p, w2p, w1s, w2s = w
        fn = lambda: ops.fused_experts_cpu(
            a, w1p, w2p, tw, tid, False, int(CPUQuantMethod.FP8_W8A16),
            w1s, w2s, None, None, [128, 128], None, None, None, None, True, activation,
        )
    elif dt in ("mxfp4", "mxfp4_w4a16"):
        qm, w1p, w2p, w1s, w2s, w1sh, w2sh = w
        fn = lambda: ops.fused_experts_cpu(
            a, w1p, w2p, tw, tid, False, int(qm),
            w1s, w2s, w1sh, w2sh, [32], w1_bias, w2_bias, alpha, limit, True, activation,
        )
    elif dt in ("int4_g32", "int4_g128"):
        w1p, w2p, s1p, s2p, z1p, z2p = w
        fn = lambda: ops.fused_experts_cpu(
            a, w1p, w2p, tw, tid, False, int(CPUQuantMethod.INT4_W4A8),
            s1p, s2p, z1p, z2p, None, None, None, None, None, True, activation,
        )
    else:
        raise ValueError(f"Unknown dtype: {dt}")

    out, stats = bench_fn(fn, warmup=warmup, iters=iters)
    if not torch.isfinite(out).all():
        raise RuntimeError(f"Non-finite output detected for {dt}")
    return stats


def parse_moe_shapes(raw: list[str] | None) -> list[tuple[int, int, int, int, str, str, bool]]:
    """Parse --shapes (`E/topk/N/K` or `E/topk/N/K:act`, space/comma-separated). Default: all MOE_SHAPES."""
    if not raw:
        return list(MOE_SHAPES)
    known = {(e, k, n, h): (m, act, bias) for e, k, n, h, m, act, bias in MOE_SHAPES}
    out: list[tuple[int, int, int, int, str, str, bool]] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" in tok:
                dims_part, act_override = tok.split(":", 1)
            else:
                dims_part, act_override = tok, None
            parts = dims_part.lower().replace("x", "/").split("/")
            if len(parts) != 4:
                raise SystemExit(
                    f"Invalid MoE shape '{tok}'. Expected E/topk/N/K (e.g. 128/8/704/2816)."
                )
            E, topk, N, K = (int(p) for p in parts)
            model, act, bias = known.get((E, topk, N, K), ("custom", "silu", False))
            if act_override:
                act = act_override
            out.append((E, topk, N, K, model, act, bias))
    return out


def main():
    parser = argparse.ArgumentParser(description="Xeon CPU Fused MoE Benchmark (all dtypes x shapes)")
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
        help="Optional E/topk/N/K shapes (default: all in shapes.py), e.g. --shapes 128/8/704/2816",
    )
    parser.add_argument("--M", nargs="+", default=None, help="Optional M values (default: all in shapes.py).")
    parser.add_argument("--models", nargs="+", default=None, help="Optional substring filter on model name.")
    parser.add_argument("--int4-algo", choices=["gptq", "awq"], default="gptq")
    parser.add_argument("--asymmetric", action="store_true", help="Use asymmetric INT4 qzeros.")
    parser.add_argument("--act-dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument(
        "--routing",
        nargs="+",
        default=None,
        help="Expert routing distribution(s) (default: uniform zipf). Choices: uniform, zipf, zipf_clustered",
    )
    parser.add_argument(
        "--zipf-alpha",
        type=float,
        default=2.0,
        help="Zipf exponent alpha when --routing includes zipf/zipf_clustered (default: 2.0, matches real heavy-tail MoE skew).",
    )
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
    m_list = parse_int_list_arg(args.M, MOE_M_LIST)
    shapes = parse_moe_shapes(args.shapes)
    model_filters = parse_str_list_arg(args.models)
    if model_filters:
        available = sorted({s[4] for s in shapes})
        shapes = [s for s in shapes if any(f.lower() in s[4].lower() for f in model_filters)]
        if not shapes:
            raise SystemExit(
                f"No MoE shapes matched --models {model_filters}. Available: {', '.join(available)}"
            )

    valid_routings = ("uniform", "zipf", "zipf_clustered")
    routings = parse_str_list_arg(args.routing) if args.routing else ["uniform", "zipf"]
    for r in routings:
        if r not in valid_routings:
            raise SystemExit(f"Unknown routing '{r}'. Choices: {', '.join(valid_routings)}")

    def fmt_routing(r: str) -> str:
        return r if r == "uniform" else f"{r}(a={args.zipf_alpha:g})"

    routing_summary = ", ".join(fmt_routing(r) for r in routings)
    meta = collect_metadata(loaded_from, ops, label=args.label)
    meta["benchmark"] = "moe"
    meta["act_dtype"] = args.act_dtype
    meta["mxfp4_mode"] = mxfp4_mode
    meta["routing"] = routing_summary

    print(
        f"MoE Benchmark (median ms) | Label={meta['label']} | Threads={meta['num_threads']} | "
        f"PyTorch={meta['torch_version']} | Ops={meta['loaded_from']} | MXFP4={mxfp4_mode} | Routing={routing_summary}"
    )
    col_hdr = " | ".join(f"{COL_LABELS[dt]:>9s}" for dt in dtypes)
    header = f"{'Model':<16s} | {'E/k/N/K':<19s} | {'Routing':<14s} | {'M':>5s} | {col_hdr}"
    print(header)
    print("-" * len(header))

    records: list[dict[str, Any]] = []
    for E, topk, N, K, model, act_kind, has_bias in shapes:
        weights = prepare_weights(
            ops, E, N, K, has_bias, dtypes, act_dtype, int4_algo, not args.asymmetric, args.seed
        )
        shape_str = f"{E}/{topk}/{N}/{K}"
        for routing in routings:
            r_desc = fmt_routing(routing)
            for M in m_list:
                warmup, iters = default_iters(M, is_moe=True)
                if args.warmup is not None:
                    warmup = args.warmup
                if args.iters is not None:
                    iters = args.iters

                torch.manual_seed(args.seed)
                a = torch.randn(M, K, dtype=act_dtype) * 0.1
                tw, tid = make_routing(M, E, topk, routing=routing, zipf_alpha=args.zipf_alpha)

                cells: list[str] = []
                for dt in dtypes:
                    if dt not in weights:
                        cells.append(f"{'n/a':>9s}")
                        continue
                    stats = run_dtype(
                        ops, dt, a, tw, tid, weights, act_kind, has_bias, warmup, iters
                    )
                    cells.append(f"{stats['median_ms']:9.3f}")
                    case_name = (
                        f"{model} {dt} {r_desc} M={M} ({shape_str})"
                        if len(routings) > 1 or routing != "uniform"
                        else f"{model} {dt} M={M} ({shape_str})"
                    )
                    records.append({
                        "case": case_name,
                        "model": model,
                        "dtype": dt,
                        "routing": r_desc,
                        "phase": "decode" if M <= 16 else "prefill",
                        "M": M,
                        "E": E,
                        "topk": topk,
                        "N": N,
                        "K": K,
                        **stats,
                    })
                print(f"{model:<16s} | {shape_str:<19s} | {r_desc:<14s} | {M:5d} | " + " | ".join(cells))
        print("-" * len(header))

    if args.save_json:
        save_results_json(args.save_json, meta, records)


if __name__ == "__main__":
    main()
