#!/usr/bin/env python3
"""Xeon CPU `dequantize_k_cache_paged_dsa_cpu` benchmark.

Measures `torch.ops.sgl_kernel.dequantize_k_cache_paged_dsa_cpu` vs PyTorch native
dequantization across GLM-5-Next (256+0), NoPE-512 (512+0), and DeepSeek-V3.2 (512+64)
packed FP8 DSA KV layouts with cold-cache ring buffers.

Default usage:
    ./run.sh dequant
    ./run.sh dequant --pattern sequential --tokens 16,128,512,2048
    ./run.sh dequant --label base --save-json results/dequant_base.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(_ROOT / "bench_gdn"))

from common import (  # noqa: E402
    collect_metadata,
    load_cpu_ops,
    parse_int_list_arg,
    save_results_json,
)


def dequantize_k_cache_paged_dsa_torch(
    quant_k_cache: torch.Tensor,
    page_table_1_flattened: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    dim_quant = quant_k_cache.shape[-1]
    dim_nope, dim_rope = None, None
    for candidate_rope in (0, 64):
        scaled = (dim_quant - 2 * candidate_rope) * group_size
        if scaled > 0 and scaled % (group_size + 4) == 0:
            candidate_nope = scaled // (group_size + 4)
            if candidate_nope > 0 and candidate_nope % group_size == 0:
                dim_nope, dim_rope = candidate_nope, candidate_rope
                break
    assert dim_nope is not None

    num_tiles = dim_nope // group_size
    idx = page_table_1_flattened.to(torch.long)
    if quant_k_cache.ndim == 4:
        block_size = quant_k_cache.shape[1]
        page_idx = torch.div(idx, block_size, rounding_mode="floor")
        row_idx = idx % block_size
        gathered = quant_k_cache[page_idx, row_idx, 0]
    else:
        gathered = quant_k_cache.reshape(-1, dim_quant)[idx]

    nope_q = gathered[:, :dim_nope].to(torch.float32).view(-1, num_tiles, group_size)
    nope_s = (
        gathered[:, dim_nope : dim_nope + num_tiles * 4]
        .contiguous()
        .view(torch.float32)
        .unsqueeze(-1)
    )
    nope_bf16 = (nope_q * nope_s).to(torch.bfloat16).view(-1, dim_nope)
    if dim_rope > 0:
        rope_bf16 = (
            gathered[:, dim_nope + num_tiles * 4 :].contiguous().view(torch.bfloat16)
        )
        out = torch.cat([nope_bf16, rope_bf16], dim=-1)
    else:
        out = nope_bf16
    return out.unsqueeze(1)


def make_packed_kv(
    pool_tokens: int, d_nope: int, d_rope: int, group_size: int = 128
) -> torch.Tensor:
    num_tiles = d_nope // group_size
    dim_quant = d_nope + num_tiles * 4 + d_rope * 2
    packed_u8 = torch.empty((pool_tokens, dim_quant), dtype=torch.uint8)
    nope_fp8 = (
        torch.randn(pool_tokens, d_nope, dtype=torch.float32)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )
    scales = torch.rand(pool_tokens, num_tiles, dtype=torch.float32) * 0.5 + 0.01
    packed_u8[:, :d_nope] = nope_fp8.view(torch.uint8)
    packed_u8[:, d_nope : d_nope + num_tiles * 4] = scales.view(torch.uint8)
    if d_rope > 0:
        rope = torch.randn(pool_tokens, d_rope, dtype=torch.bfloat16)
        packed_u8[:, d_nope + num_tiles * 4 :] = rope.view(torch.uint8)
    return packed_u8.view(torch.float8_e4m3fn).unsqueeze(1)


def bench_ring(fn, args_ring: list[tuple], warmup: int, iters: int) -> float:
    ring_len = len(args_ring)
    with torch.inference_mode():
        for i in range(warmup):
            fn(*args_ring[i % ring_len])
        times: list[float] = []
        for i in range(iters):
            a = args_ring[(warmup + i) % ring_len]
            t0 = time.perf_counter()
            fn(*a)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1e6)
    times.sort()
    return times[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Xeon CPU dequantize_k_cache_paged_dsa_cpu benchmark."
    )
    parser.add_argument("--pool-tokens", type=int, default=65536)
    parser.add_argument("--cold-mb", type=int, default=256)
    parser.add_argument("--tokens", nargs="*", default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--pattern", choices=["random", "sequential"], default="random")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip-torch", action="store_true")
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    ops, loaded_from = load_cpu_ops()
    dequant_cpu = ops.dequantize_k_cache_paged_dsa_cpu

    configs = [
        ("glm5-next-256+0", "GLM5-Next 256+0 (264B)", 256, 0),
        ("nope-512+0", "NoPE-512  512+0 (528B)", 512, 0),
        ("dsv32-512+64", "DSV3.2   512+64 (656B)", 512, 64),
    ]
    token_counts = parse_int_list_arg(args.tokens, [16, 128, 512, 2048, 8192, 32768])

    meta = collect_metadata(loaded_from, args.label)
    print(
        f"Label: {meta['label']} | Threads: {meta['num_threads']} | "
        f"PyTorch: {meta['torch_version']} | Ops: {loaded_from} | "
        f"pool_tokens={args.pool_tokens} | pattern={args.pattern} | cold_mb={args.cold_mb}"
    )

    hdr = (
        f"{'Config':<24s} | {'Tokens':>7s} | {'CPU(us)':>10s} | {'Torch(us)':>11s} | "
        f"{'Speedup':>8s} | {'BW(GB/s)':>10s}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))

    records: list[dict[str, Any]] = []

    for slug, label, d_nope, d_rope in configs:
        dim_quant = d_nope + (d_nope // 128) * 4 + d_rope * 2
        pool_bytes = args.pool_tokens * dim_quant
        num_copies = max(1, (args.cold_mb * 1024 * 1024 + pool_bytes - 1) // pool_bytes)
        kv_pools = [
            make_packed_kv(args.pool_tokens, d_nope, d_rope) for _ in range(num_copies)
        ]

        for num_tokens in token_counts:
            if args.pattern == "random":
                page_tables = [
                    torch.randint(0, args.pool_tokens, (num_tokens,), dtype=torch.int32)
                    for _ in range(num_copies)
                ]
            else:
                base = torch.arange(num_tokens, dtype=torch.int32) % args.pool_tokens
                page_tables = [base.clone() for _ in range(num_copies)]

            # Bit-exactness verification against PyTorch reference
            out_cpu = dequant_cpu(kv_pools[0], page_tables[0], 128)
            out_ref = dequantize_k_cache_paged_dsa_torch(
                kv_pools[0], page_tables[0], 128
            )
            torch.testing.assert_close(out_cpu, out_ref, rtol=0, atol=0)

            ring = [(kv_pools[i], page_tables[i], 128) for i in range(num_copies)]
            t_cpu_us = bench_ring(dequant_cpu, ring, args.warmup, args.iters)

            if args.skip_torch:
                t_torch_us = float("nan")
                speedup = float("nan")
                torch_str = f"{'N/A':>11s}"
                sp_str = f"{'N/A':>8s}"
            else:
                t_torch_us = bench_ring(
                    dequantize_k_cache_paged_dsa_torch,
                    ring,
                    max(2, args.warmup // 2),
                    max(10, args.iters // 2),
                )
                speedup = t_torch_us / t_cpu_us
                torch_str = f"{t_torch_us:11.2f}"
                sp_str = f"{speedup:7.2f}x"

            total_bytes = num_tokens * (dim_quant + 2 * (d_nope + d_rope) + 4)
            bw_gbs = (total_bytes / 1e9) / (t_cpu_us * 1e-6)
            print(
                f"{label:<24s} | {num_tokens:7d} | {t_cpu_us:10.2f} | {torch_str} | "
                f"{sp_str} | {bw_gbs:10.1f}"
            )

            records.append(
                {
                    "case": f"{slug}-t{num_tokens}-{args.pattern}",
                    "op": "dequantize_k_cache_paged_dsa_cpu",
                    "config": slug,
                    "num_tokens": num_tokens,
                    "pattern": args.pattern,
                    "median_ms": t_cpu_us * 1e-3,
                    "torch_ms": t_torch_us * 1e-3,
                    "speedup": speedup,
                    "eff_bw_gbs": bw_gbs,
                }
            )

    if args.save_json:
        save_results_json(args.save_json, meta, records)
        print(f"\nSaved JSON to {args.save_json}")


if __name__ == "__main__":
    main()
