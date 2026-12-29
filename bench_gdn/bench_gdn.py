#!/usr/bin/env python3
"""Xeon CPU GDN (Qwen3-Next / Qwen3.5) & KDA (GLM-5.3-Flash) Benchmark.

Measures the real linear-attention CPU kernels across Qwen3.5 and GLM-5.3-Flash shapes:
  1. `gdn_prefill`   : chunk_gated_delta_rule_cpu (BF16 q/k/v/beta, FP32 g/state)
  2. `kda_prefill`   : chunk_kda_cpu (BF16 q/k/v/g/beta, FP32 state, lower_bound=-5.0)
                       (also benchmarks in-place `out=v` when supported)
  3. `gdn_decode`    : fused_sigmoid_gating_delta_rule_update_cpu (is_kda=False)
  4. `kda_decode`    : fused_sigmoid_gating_delta_rule_update_cpu (is_kda=True, decode + MTP verify)
  5. `conv1d_prefill`: causal_conv1d_fwd_cpu (BF16 weight for GDN, FP32 weight for KDA)
  6. `conv1d_decode` : causal_conv1d_update_cpu (BF16 weight for GDN, FP32 weight for KDA)

Default usage:
    ./run.sh gdn
"""

from __future__ import annotations

import argparse
from typing import Any

import torch

from common import (
    bench_fn,
    collect_metadata,
    default_decode_iters,
    default_prefill_iters,
    load_cpu_ops,
    parse_int_list_arg,
    parse_str_list_arg,
    save_results_json,
)
from shapes import (
    ACT_DTYPE,
    CHUNK_SIZE,
    CONV_WIDTH,
    DECODE_CASES,
    GDN_SHAPES,
    KDA_SHAPES,
    PREFILL_T_LIST,
    STATE_DTYPE,
    LinearAttnShape,
)

DEFAULT_OPS = (
    "gdn_prefill",
    "kda_prefill",
    "gdn_decode",
    "kda_decode",
    "conv1d_prefill",
    "conv1d_decode",
)


def _filter_shapes(
    shapes: list[LinearAttnShape],
    model_filters: list[str] | None,
    tp_filters: list[int] | None,
) -> list[LinearAttnShape]:
    out = []
    for s in shapes:
        if model_filters and not any(mf in s.model.lower() or mf in s.tag.lower() for mf in model_filters):
            continue
        if tp_filters and s.tp not in tp_filters:
            continue
        out.append(s)
    return out


def _estimate_prefill_flops(family: str, T: int, H: int, Hv: int, D: int) -> float:
    """Approximate GEMM FLOPs per call for chunk_size=64 (D=128)."""
    num_chunks = (T + CHUNK_SIZE - 1) // CHUNK_SIZE
    C = CHUNK_SIZE
    if family == "gdn":
        # Intra: H * (2*C*C*D) + Hv * 2*(2*C*D*C)
        # Inter: Hv * (2*C*C*D + 3*(2*C*D*D) + 2*D*D*C)
        intra = H * (2 * C * C * D) + Hv * (4 * C * C * D)
        inter = Hv * (2 * C * C * D + 4 * C * D * D + 2 * C * C * D + 2 * D * D * C)
        return float(num_chunks * (intra + inter))
    # KDA: 10.75M FLOPs per (chunk, head) at C=64, D=128
    # Intra: 2*(BC sub-chunks: Aqk+Akk = 2*(C*(C+BC)/2)*2*D) + w + u = 4*C*C*D
    # Inter: w@S + qg@S + Aqk@v2' + kg_T@v2' = 2*(2*C*D*D) + 2*C*C*D + 2*D*D*C
    sub_flops = 2 * (16 * 16 + 16 * 32 + 16 * 48 + 16 * 64) * 2 * D
    intra = Hv * (sub_flops + 4 * C * C * D)
    inter = Hv * (4 * C * D * D + 2 * C * C * D + 2 * D * D * C)
    return float(num_chunks * (intra + inter))


def _gdn_supports_out(ops) -> bool:
    if not hasattr(ops, "chunk_gated_delta_rule_cpu"):
        return False
    try:
        schema = str(ops.chunk_gated_delta_rule_cpu.default._schema)
        return "Tensor(b!)? out" in schema or "out=" in schema
    except Exception:
        return False


def _kda_supports_out(ops) -> bool:
    if not hasattr(ops, "chunk_kda_cpu"):
        return False
    try:
        schema = str(ops.chunk_kda_cpu.default._schema)
        return "Tensor(c!)? out" in schema or "out=" in schema
    except Exception:
        return False


def _conv_supports_fp32_weight(ops) -> bool:
    try:
        w = torch.randn(32, CONV_WIDTH, dtype=torch.float32)
        ops.causal_conv1d_weight_pack(w)
        return True
    except Exception:
        return False


def bench_gdn_prefill(
    ops,
    shapes: list[LinearAttnShape],
    t_list: list[int],
    args,
    records: list[dict[str, Any]],
) -> None:
    if not shapes:
        return
    has_out = _gdn_supports_out(ops)
    print(f"\n[1] GDN Prefill (chunk_gated_delta_rule_cpu, out_support={has_out}) — Qwen3-Next / Qwen3.5 / Qwen3.8")
    hdr = (
        f"{'Config':<18s} | {'H/Hv/D':<11s} | {'T':>5s} | "
        f"{'Default(ms)':>11s} | {'InPlace(ms)':>11s} | {'Model(ms)':>9s} | "
        f"{'tok/s':>10s} | {'TFLOP/s':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for s in shapes:
        for T in t_list:
            torch.manual_seed(args.seed)
            cu = torch.tensor([0, T], dtype=torch.int32)
            idx = torch.tensor([0], dtype=torch.int32)
            q_dim, k_dim, v_dim = s.H * s.D, s.H * s.D, s.Hv * s.D
            qkv = torch.randn(T, q_dim + k_dim + v_dim, dtype=ACT_DTYPE)
            q, k, v = qkv.split([q_dim, k_dim, v_dim], dim=-1)
            q = q.unflatten(-1, (s.H, s.D)).unsqueeze(0)
            k = k.unflatten(-1, (s.H, s.D)).unsqueeze(0)
            v = v.unflatten(-1, (s.Hv, s.D)).unsqueeze(0)
            g = -torch.rand(1, T, s.Hv, dtype=STATE_DTYPE) * 2.0
            beta = torch.rand(1, T, s.Hv, dtype=ACT_DTYPE)
            state = torch.zeros(4, s.Hv, s.D, s.D, dtype=STATE_DTYPE)

            wu, it = default_prefill_iters(T)
            if args.warmup is not None:
                wu = args.warmup
            if args.iters is not None:
                it = args.iters

            _, st_def = bench_fn(
                lambda: ops.chunk_gated_delta_rule_cpu(
                    q, k, v, g, beta, state, True, cu, False, True, idx, 1e-6
                ),
                wu,
                it,
            )

            st_inp = None
            if has_out:
                out_buf = torch.empty(1, T, s.Hv, s.D, dtype=ACT_DTYPE)
                _, st_inp = bench_fn(
                    lambda: ops.chunk_gated_delta_rule_cpu(
                        q, k, v, g, beta, state, True, cu, False, True, idx, 1e-6, out_buf
                    ),
                    wu,
                    it,
                )

            best_med = st_inp["median_ms"] if st_inp is not None else st_def["median_ms"]
            flops = _estimate_prefill_flops("gdn", T, s.H, s.Hv, s.D)
            tflops = flops / (best_med * 1e-3) / 1e12
            toks_s = T / (best_med * 1e-3)
            inp_str = f"{st_inp['median_ms']:11.3f}" if st_inp is not None else f"{'N/A':>11s}"
            print(
                f"{s.tag:<18s} | {f'{s.H}/{s.Hv}/{s.D}':<11s} | {T:5d} | "
                f"{st_def['median_ms']:11.3f} | {inp_str} | {best_med * s.num_layers:9.1f} | "
                f"{toks_s:10.0f} | {tflops:7.2f}"
            )
            records.append({
                "case": f"gdn_prefill {s.tag} T={T}",
                "op": "gdn_prefill",
                "family": "gdn",
                "model": s.model,
                "tp": s.tp,
                "H": s.H,
                "Hv": s.Hv,
                "D": s.D,
                "phase": "prefill",
                "T": T,
                "tflops": flops / (st_def["median_ms"] * 1e-3) / 1e12,
                "toks_per_sec": T / (st_def["median_ms"] * 1e-3),
                **st_def,
            })
            if st_inp is not None:
                records.append({
                    "case": f"gdn_prefill_out {s.tag} T={T}",
                    "op": "gdn_prefill",
                    "family": "gdn",
                    "model": s.model,
                    "tp": s.tp,
                    "H": s.H,
                    "Hv": s.Hv,
                    "D": s.D,
                    "phase": "prefill",
                    "T": T,
                    "tflops": tflops,
                    "toks_per_sec": toks_s,
                    **st_inp,
                })


def bench_kda_prefill(
    ops,
    shapes: list[LinearAttnShape],
    t_list: list[int],
    args,
    records: list[dict[str, Any]],
) -> None:
    if not shapes:
        return
    if not hasattr(ops, "chunk_kda_cpu"):
        print("\n[2] KDA Prefill (chunk_kda_cpu) — SKIPPED (op not available in this build)")
        return

    has_out = _kda_supports_out(ops)
    print(f"\n[2] KDA Prefill (chunk_kda_cpu, out_support={has_out}) — GLM-5.3-Flash")
    hdr = (
        f"{'Config':<18s} | {'H/Hv/D':<11s} | {'T':>5s} | "
        f"{'Default(ms)':>11s} | {'InPlace(ms)':>11s} | {'34L(ms)':>8s} | "
        f"{'tok/s':>10s} | {'TFLOP/s':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for s in shapes:
        for T in t_list:
            torch.manual_seed(args.seed)
            cu = torch.tensor([0, T], dtype=torch.int32)
            idx = torch.tensor([0], dtype=torch.int32)
            dim = s.H * s.D
            qkv = torch.randn(T, dim * 3, dtype=ACT_DTYPE)
            q, k, v = [x.unflatten(-1, (s.H, s.D)).unsqueeze(0) for x in qkv.split([dim] * 3, dim=-1)]
            g = torch.randn(1, T, s.Hv, s.D, dtype=ACT_DTYPE)
            beta = torch.randn(1, T, s.Hv, dtype=ACT_DTYPE)
            A_log = torch.randn(1, 1, s.Hv, 1, dtype=STATE_DTYPE) * 0.1
            dt_bias = torch.randn(s.Hv, s.D, dtype=STATE_DTYPE)
            state = torch.zeros(4, s.Hv, s.D, s.D, dtype=STATE_DTYPE)

            wu, it = default_prefill_iters(T)
            if args.warmup is not None:
                wu = args.warmup
            if args.iters is not None:
                it = args.iters

            _, st_def = bench_fn(
                lambda: ops.chunk_kda_cpu(
                    q, k, v, g, beta, None, state, idx, cu, True, A_log, dt_bias, s.lower_bound, True, None, None, 1e-6
                ),
                wu,
                it,
            )

            st_inp = None
            if has_out:
                out_buf = torch.empty(1, T, s.Hv, s.D, dtype=ACT_DTYPE)
                _, st_inp = bench_fn(
                    lambda: ops.chunk_kda_cpu(
                        q, k, v, g, beta, None, state, idx, cu, True, A_log, dt_bias, s.lower_bound, True, None, None, 1e-6, out_buf
                    ),
                    wu,
                    it,
                )

            best_med = st_inp["median_ms"] if st_inp is not None else st_def["median_ms"]
            flops = _estimate_prefill_flops("kda", T, s.H, s.Hv, s.D)
            tflops = flops / (best_med * 1e-3) / 1e12
            toks_s = T / (best_med * 1e-3)
            inp_str = f"{st_inp['median_ms']:11.3f}" if st_inp is not None else f"{'N/A':>11s}"
            print(
                f"{s.tag:<18s} | {f'{s.H}/{s.Hv}/{s.D}':<11s} | {T:5d} | "
                f"{st_def['median_ms']:11.3f} | {inp_str} | {best_med * s.num_layers:8.1f} | "
                f"{toks_s:10.0f} | {tflops:7.2f}"
            )
            records.append({
                "case": f"kda_prefill {s.tag} T={T}",
                "op": "kda_prefill",
                "family": "kda",
                "model": s.model,
                "tp": s.tp,
                "H": s.H,
                "Hv": s.Hv,
                "D": s.D,
                "phase": "prefill",
                "T": T,
                "tflops": flops / (st_def["median_ms"] * 1e-3) / 1e12,
                "toks_per_sec": T / (st_def["median_ms"] * 1e-3),
                **st_def,
            })
            if st_inp is not None:
                records.append({
                    "case": f"kda_prefill_out {s.tag} T={T}",
                    "op": "kda_prefill",
                    "family": "kda",
                    "model": s.model,
                    "tp": s.tp,
                    "H": s.H,
                    "Hv": s.Hv,
                    "D": s.D,
                    "phase": "prefill",
                    "T": T,
                    "tflops": tflops,
                    "toks_per_sec": toks_s,
                    **st_inp,
                })


def bench_recurrent_decode(
    ops,
    op_name: str,
    is_kda: bool,
    shapes: list[LinearAttnShape],
    decode_cases: list[tuple[int, int, str]],
    args,
    records: list[dict[str, Any]],
) -> None:
    if not shapes:
        return
    title = "KDA Decode/Verify" if is_kda else "GDN Decode"
    sec_num = 4 if is_kda else 3
    print(f"\n[{sec_num}] {title} (fused_sigmoid_gating_delta_rule_update_cpu, is_kda={is_kda})")
    hdr = (
        f"{'Config':<18s} | {'H/Hv/D':<11s} | {'Workload':<15s} | "
        f"{'Median(us)':>10s} | {'Min(us)':>8s} | {'Model(ms)':>9s} | {'BW(GB/s)':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for s in shapes:
        for bs, steps, note in decode_cases:
            # GDN decode doesn't use verify mode in standard serving; still supported if steps==1
            if not is_kda and steps > 1:
                continue
            torch.manual_seed(args.seed + bs * 10 + steps)
            total_tokens = bs * steps
            q = torch.randn(1, total_tokens, s.H, s.D, dtype=ACT_DTYPE)
            k = torch.randn(1, total_tokens, s.H, s.D, dtype=ACT_DTYPE)
            v = torch.randn(1, total_tokens, s.Hv, s.D, dtype=ACT_DTYPE)
            A_log = torch.randn(s.Hv, dtype=STATE_DTYPE) * 0.1
            if is_kda:
                a = torch.randn(total_tokens, s.Hv, s.D, dtype=ACT_DTYPE)
                dt_bias = torch.randn(s.Hv, s.D, dtype=STATE_DTYPE)
            else:
                a = torch.randn(total_tokens, s.Hv, dtype=ACT_DTYPE)
                dt_bias = torch.randn(s.Hv, dtype=ACT_DTYPE)
            b = torch.randn(total_tokens, s.Hv, dtype=ACT_DTYPE)
            pool_slots = max(bs + 4, 64)
            state = torch.zeros(pool_slots, s.Hv, s.D, s.D, dtype=STATE_DTYPE)
            state_idx = torch.arange(bs, dtype=torch.int32)
            cu = torch.arange(0, (bs + 1) * steps, steps, dtype=torch.int32)

            if steps > 1:
                scratch = torch.zeros(bs, steps, s.Hv, s.D, s.D, dtype=STATE_DTYPE)
                scratch_idx = torch.arange(bs, dtype=torch.int32)
                disable_update = True
            else:
                scratch = None
                scratch_idx = None
                disable_update = False

            wu, it = default_decode_iters(bs, steps)
            if args.warmup is not None:
                wu = args.warmup
            if args.iters is not None:
                it = args.iters

            _, st = bench_fn(
                lambda: ops.fused_sigmoid_gating_delta_rule_update_cpu(
                    A_log,
                    dt_bias,
                    q,
                    k,
                    v,
                    a,
                    b,
                    state,
                    state_idx,
                    cu,
                    True,
                    1.0,
                    20.0,
                    is_kda,
                    s.lower_bound,
                    disable_update,
                    scratch,
                    scratch_idx,
                    steps if steps > 1 else None,
                    None,
                ),
                wu,
                it,
            )
            med_ms = st["median_ms"]
            # State read + write bytes: 2 * bs * steps * Hv * D * D * 4B
            state_bytes = 2.0 * bs * steps * s.Hv * s.D * s.D * 4.0
            bw_gbs = state_bytes / (med_ms * 1e-3) / 1e9
            print(
                f"{s.tag:<18s} | {f'{s.H}/{s.Hv}/{s.D}':<11s} | {note:<15s} | "
                f"{med_ms * 1e3:10.1f} | {st['min_ms'] * 1e3:8.1f} | {med_ms * s.num_layers:9.2f} | {bw_gbs:8.1f}"
            )
            case_suffix = f"bs={bs}" if steps == 1 else f"bs={bs}_K={steps - 1}"
            records.append({
                "case": f"{op_name} {s.tag} {case_suffix}",
                "op": op_name,
                "family": s.family,
                "model": s.model,
                "tp": s.tp,
                "H": s.H,
                "Hv": s.Hv,
                "D": s.D,
                "phase": "decode",
                "bs": bs,
                "steps": steps,
                "bw_gbs": bw_gbs,
                **st,
            })


def bench_conv1d_prefill(
    ops,
    shapes: list[LinearAttnShape],
    t_list: list[int],
    args,
    records: list[dict[str, Any]],
) -> None:
    if not shapes:
        return
    fp32_ok = _conv_supports_fp32_weight(ops)
    print(f"\n[5] Causal Conv1d Prefill (causal_conv1d_fwd_cpu, fp32_weight={fp32_ok})")
    hdr = (
        f"{'Config':<18s} | {'Dim':>6s} | {'W_dtype':<7s} | {'T':>5s} | "
        f"{'Median(ms)':>10s} | {'Min(ms)':>8s} | {'Model(ms)':>9s} | {'BW(GB/s)':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for s in shapes:
        if s.conv_weight_dtype == torch.float32 and not fp32_ok:
            print(f"{s.tag:<18s} | {s.conv_dim:6d} | {'fp32':<7s} | {'SKIP (fp32 weight unsupported in this build)':<44s}")
            continue
        w_str = "fp32" if s.conv_weight_dtype == torch.float32 else "bf16"
        dim = s.conv_dim
        torch.manual_seed(args.seed)
        weight = torch.randn(dim, CONV_WIDTH, dtype=s.conv_weight_dtype)
        weight_packed = ops.causal_conv1d_weight_pack(weight)

        for T in t_list:
            x = torch.randn(T, dim, dtype=ACT_DTYPE).transpose(0, 1)
            conv_pool = torch.zeros(4, CONV_WIDTH - 1, dim, dtype=ACT_DTYPE)
            cu = torch.tensor([0, T], dtype=torch.int32)
            cache_idx = torch.tensor([0], dtype=torch.int32)
            has_init = torch.tensor([False], dtype=torch.bool)

            wu, it = default_prefill_iters(T)
            if args.warmup is not None:
                wu = args.warmup
            if args.iters is not None:
                it = args.iters

            _, st = bench_fn(
                lambda: ops.causal_conv1d_fwd_cpu(
                    x, weight_packed, None, conv_pool.transpose(-1, -2), cu, cache_idx, has_init, True, -1, True
                ),
                wu,
                it,
            )
            med = st["median_ms"]
            # Read x + write out: 2 * T * dim * 2B
            bw_gbs = (2.0 * T * dim * 2.0) / (med * 1e-3) / 1e9
            print(
                f"{s.tag:<18s} | {dim:6d} | {w_str:<7s} | {T:5d} | "
                f"{med:10.3f} | {st['min_ms']:8.3f} | {med * s.num_layers:9.2f} | {bw_gbs:8.1f}"
            )
            records.append({
                "case": f"conv1d_prefill {s.tag} T={T}",
                "op": "conv1d_prefill",
                "family": s.family,
                "model": s.model,
                "tp": s.tp,
                "dim": dim,
                "w_dtype": w_str,
                "phase": "prefill",
                "T": T,
                "bw_gbs": bw_gbs,
                **st,
            })


def bench_conv1d_decode(
    ops,
    shapes: list[LinearAttnShape],
    b_list: list[int],
    args,
    records: list[dict[str, Any]],
) -> None:
    if not shapes:
        return
    fp32_ok = _conv_supports_fp32_weight(ops)
    print(f"\n[6] Causal Conv1d Decode (causal_conv1d_update_cpu, fp32_weight={fp32_ok})")
    hdr = (
        f"{'Config':<18s} | {'Dim':>6s} | {'W_dtype':<7s} | {'B':>5s} | "
        f"{'Median(us)':>10s} | {'Min(us)':>8s} | {'Model(ms)':>9s} | {'BW(GB/s)':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for s in shapes:
        if s.conv_weight_dtype == torch.float32 and not fp32_ok:
            print(f"{s.tag:<18s} | {s.conv_dim:6d} | {'fp32':<7s} | {'SKIP (fp32 weight unsupported in this build)':<44s}")
            continue
        w_str = "fp32" if s.conv_weight_dtype == torch.float32 else "bf16"
        dim = s.conv_dim
        torch.manual_seed(args.seed)
        weight = torch.randn(dim, CONV_WIDTH, dtype=s.conv_weight_dtype)
        weight_packed = ops.causal_conv1d_weight_pack(weight)

        for bs in b_list:
            x = torch.randn(bs, dim, dtype=ACT_DTYPE)
            pool_slots = max(bs + 4, 64)
            conv_pool = torch.zeros(pool_slots, CONV_WIDTH - 1, dim, dtype=ACT_DTYPE)
            cache_idx = torch.arange(bs, dtype=torch.int32)

            wu, it = default_decode_iters(bs, 1)
            if args.warmup is not None:
                wu = args.warmup
            if args.iters is not None:
                it = args.iters

            _, st = bench_fn(
                lambda: ops.causal_conv1d_update_cpu(
                    x, conv_pool.transpose(-1, -2), weight_packed, None, True, None, cache_idx, -1, True
                ),
                wu,
                it,
            )
            med_ms = st["median_ms"]
            # Read x + read/write conv_state + write out: bs * (2 + 2*(width-1)) * dim * 2B
            bytes_rw = bs * (2 + 2 * (CONV_WIDTH - 1)) * dim * 2.0
            bw_gbs = bytes_rw / (med_ms * 1e-3) / 1e9
            print(
                f"{s.tag:<18s} | {dim:6d} | {w_str:<7s} | {bs:5d} | "
                f"{med_ms * 1e3:10.1f} | {st['min_ms'] * 1e3:8.1f} | {med_ms * s.num_layers:9.2f} | {bw_gbs:8.1f}"
            )
            records.append({
                "case": f"conv1d_decode {s.tag} bs={bs}",
                "op": "conv1d_decode",
                "family": s.family,
                "model": s.model,
                "tp": s.tp,
                "dim": dim,
                "w_dtype": w_str,
                "phase": "decode",
                "bs": bs,
                **st,
                "bw_gbs": bw_gbs,
            })


def main():
    parser = argparse.ArgumentParser(
        description="Xeon CPU GDN (Qwen3-Next/Qwen3.5) & KDA (GLM-5.3-Flash) Benchmark"
    )
    parser.add_argument(
        "--ops",
        nargs="+",
        default=None,
        help=f"Optional op filter (default: all). Choices: {', '.join(DEFAULT_OPS)}",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional model substring filter (e.g. qwen3.5-35b, qwen3.5-397b, glm5.3-flash).",
    )
    parser.add_argument(
        "--tp",
        nargs="+",
        default=None,
        help="Optional TP degree filter (e.g. 1,2,4,8).",
    )
    parser.add_argument(
        "--T",
        nargs="+",
        default=None,
        help="Optional prefill sequence lengths T (default: 1024,2048,4096,8192).",
    )
    parser.add_argument(
        "--B",
        nargs="+",
        default=None,
        help="Optional decode batch sizes (default: 1,8,20,32,64).",
    )
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_interop_threads(1)
    ops, loaded_from = load_cpu_ops()

    selected_ops = parse_str_list_arg(args.ops, DEFAULT_OPS, DEFAULT_OPS)
    model_filters = parse_str_list_arg(args.models, ()) if args.models else None
    tp_filters = parse_int_list_arg(args.tp, []) if args.tp else None
    t_list = parse_int_list_arg(args.T, PREFILL_T_LIST)
    b_list = parse_int_list_arg(args.B, [1, 8, 20, 32, 64])

    gdn_shapes = _filter_shapes(GDN_SHAPES, model_filters, tp_filters)
    kda_shapes = _filter_shapes(KDA_SHAPES, model_filters, tp_filters)
    all_shapes = gdn_shapes + kda_shapes

    if args.B:
        decode_cases = [(b, 1, f"bs={b} decode") for b in b_list]
    else:
        decode_cases = DECODE_CASES

    meta = collect_metadata(loaded_from, label=args.label)
    meta["benchmark"] = "gdn_kda"
    meta["ops"] = selected_ops

    print(
        f"GDN / KDA Benchmark (Qwen3.5 + GLM-5.3-Flash, BF16) | "
        f"Label={meta['label']} | Threads={meta['num_threads']} | "
        f"PyTorch={meta['torch_version']} | Ops={meta['loaded_from']}"
    )

    # Warm up CPU frequency and OpenMP thread pool
    _w = torch.randn(1024, 1024, dtype=ACT_DTYPE)
    for _ in range(5):
        torch.mm(_w, _w)

    records: list[dict[str, Any]] = []

    if "gdn_prefill" in selected_ops:
        bench_gdn_prefill(ops, gdn_shapes, t_list, args, records)
    if "kda_prefill" in selected_ops:
        bench_kda_prefill(ops, kda_shapes, t_list, args, records)
    if "gdn_decode" in selected_ops:
        bench_recurrent_decode(ops, "gdn_decode", False, gdn_shapes, decode_cases, args, records)
    if "kda_decode" in selected_ops:
        bench_recurrent_decode(ops, "kda_decode", True, kda_shapes, decode_cases, args, records)
    if "conv1d_prefill" in selected_ops:
        bench_conv1d_prefill(ops, all_shapes, t_list, args, records)
    if "conv1d_decode" in selected_ops:
        bench_conv1d_decode(ops, all_shapes, b_list, args, records)

    if args.save_json:
        save_results_json(args.save_json, meta, records)


if __name__ == "__main__":
    main()
