#!/usr/bin/env python3
"""Unit benchmark for SGLang CPU SHM collectives (shm_allreduce, etc.).

Reproduces Qwen3.8-27B, gemma-4-26B-A4B, and Qwen3.6-35B-A3B TP=2..6
communication shapes across Decode (4 KB - 160 KB) and Prefill (2.5 MB - 40 MB).
"""

import argparse
import json
import os
import socket
import statistics
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


@dataclass(frozen=True)
class ShapeCase:
    name: str
    model: str
    phase: str
    M: int
    H: int
    calls_per_step: int


DEFAULT_CASES: List[ShapeCase] = [
    # Qwen3.8-27B (64L * 2 = 128 AR/step, H=5120)
    ShapeCase("qwen3.8-dec-m1", "Qwen3.8-27B", "decode", 1, 5120, 128),
    ShapeCase("qwen3.8-dec-m3", "Qwen3.8-27B", "decode", 3, 5120, 128),
    ShapeCase("qwen3.8-dec-m4", "Qwen3.8-27B", "decode", 4, 5120, 128),
    ShapeCase("qwen3.8-dec-m16", "Qwen3.8-27B", "decode", 16, 5120, 128),
    ShapeCase("qwen3.8-thresh-m64", "Qwen3.8-27B", "thresh", 64, 5120, 128),
    ShapeCase("qwen3.8-thresh-m128", "Qwen3.8-27B", "thresh", 128, 5120, 128),
    ShapeCase("qwen3.8-pref-m256", "Qwen3.8-27B", "prefill", 256, 5120, 128),
    ShapeCase("qwen3.8-pref-m512", "Qwen3.8-27B", "prefill", 5120 // 10, 5120, 128),
    ShapeCase("qwen3.8-pref-m1024", "Qwen3.8-27B", "prefill", 1024, 5120, 128),
    ShapeCase("qwen3.8-pref-m2048", "Qwen3.8-27B", "prefill", 2048, 5120, 128),
    ShapeCase("qwen3.8-pref-m4096", "Qwen3.8-27B", "prefill", 4096, 5120, 128),
    # gemma-4-26B-A4B (30L * 3 = 90 AR/step: Attn + MoE + Dense MLP, H=2816)
    ShapeCase("gemma4-dec-m1", "gemma-4-26B", "decode", 1, 2816, 90),
    ShapeCase("gemma4-dec-m3", "gemma-4-26B", "decode", 3, 2816, 90),
    ShapeCase("gemma4-dec-m4", "gemma-4-26B", "decode", 4, 2816, 90),
    ShapeCase("gemma4-dec-m16", "gemma-4-26B", "decode", 16, 2816, 90),
    ShapeCase("gemma4-pref-m512", "gemma-4-26B", "prefill", 512, 2816, 90),
    ShapeCase("gemma4-pref-m2048", "gemma-4-26B", "prefill", 2048, 2816, 90),
    # Qwen3.6-35B-A3B (40L * 2 = 80 AR/step, H=2048)
    ShapeCase("qwen3.6-dec-m1", "Qwen3.6-35B", "decode", 1, 2048, 80),
    ShapeCase("qwen3.6-dec-m3", "Qwen3.6-35B", "decode", 3, 2048, 80),
    ShapeCase("qwen3.6-pref-m2048", "Qwen3.6-35B", "prefill", 2048, 2048, 80),
]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dtype_from_str(name: str) -> torch.dtype:
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[name]


def _iters_for_bytes(nbytes: int, args) -> Tuple[int, int]:
    if args.warmup is not None and args.iters is not None:
        return args.warmup, args.iters
    if nbytes <= 128 * 1024:
        return args.warmup or 200, args.iters or 2000
    if nbytes <= 2 * 1024 * 1024:
        return args.warmup or 50, args.iters or 400
    return args.warmup or 20, args.iters or 100


def _verify_allreduce(rank: int, world_size: int, dtype: torch.dtype):
    op = dist.ReduceOp.SUM
    for shape in [(1, 2816), (3, 5120), (3, 2817), (128, 5120), (2048, 2816), (2048, 5120)]:
        torch.manual_seed(1234 + rank)
        x = torch.randn(shape, dtype=dtype)
        # shm_allreduce accumulates all ranks in fp32 then casts back to dtype.
        ref_fp32 = x.float()
        dist.all_reduce(ref_fp32, op=op)
        ref = ref_fp32.to(dtype)
        got = x.clone()
        torch.ops.sgl_kernel.shm_allreduce(got, op)
        atol = 1e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4
        rtol = 1e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)


def _worker(rank: int, world_size: int, master_port: int, cpu_binds: List[str], args, result_queue):
    import sgl_kernel  # noqa: F401

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)

    local_cpuid = cpu_binds[rank]
    torch.ops.sgl_kernel.init_cpu_threads_env(local_cpuid)

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )
    torch.ops.sgl_kernel.initialize(world_size, rank)

    dtype = _dtype_from_str(args.dtype)
    op_sum = dist.ReduceOp.SUM

    if args.verify:
        _verify_allreduce(rank, world_size, dtype)
        dist.barrier()
        if rank == 0:
            print(f"[verify] shm_allreduce ({args.dtype}, TP={world_size}) PASSED", flush=True)

    cases = DEFAULT_CASES
    if args.filter:
        pats = [p.strip() for p in args.filter.split(",") if p.strip()]
        cases = [c for c in cases if any(p in c.name or p in c.model or p in c.phase for p in pats)]

    results = []
    for case in cases:
        numel = case.M * case.H
        nbytes = numel * torch.tensor([], dtype=dtype).element_size()
        warmup, iters = _iters_for_bytes(nbytes, args)

        # Allocate input tensor on local NUMA node (after init_cpu_threads_env).
        # Use small values so repeated in-place summation doesn't overflow to inf/nan.
        base = torch.randn((case.M, case.H), dtype=dtype) * 1e-4
        buf = base.clone()
        weight = torch.ones((case.H,), dtype=dtype) if args.op == "allreduce_gemma_norm" else None

        # Sync ranks before warmup
        dist.barrier()

        if args.op == "allreduce":
            for _ in range(warmup):
                torch.ops.sgl_kernel.shm_allreduce(buf, op_sum)
            dist.barrier()
            # Re-init finite values so measured iterations never hit Inf/NaN
            buf.copy_(base)
            dist.barrier()

            times_us = []
            for i in range(iters):
                if (i & 31) == 0:
                    # Keep values finite (each AR multiplies magnitude by TP)
                    buf.copy_(base)
                t0 = time.perf_counter_ns()
                torch.ops.sgl_kernel.shm_allreduce(buf, op_sum)
                t1 = time.perf_counter_ns()
                times_us.append((t1 - t0) / 1e3)
        elif args.op == "allreduce_gemma_norm":
            for _ in range(warmup):
                torch.ops.sgl_kernel.shm_allreduce(buf, op_sum)
                _ = torch.ops.sgl_kernel.gemma_rmsnorm_cpu(buf, weight, 1e-6)
            dist.barrier()
            buf.copy_(base)
            dist.barrier()

            times_us = []
            ar_times_us = []
            norm_times_us = []
            for i in range(iters):
                if (i & 31) == 0:
                    buf.copy_(base)
                t0 = time.perf_counter_ns()
                torch.ops.sgl_kernel.shm_allreduce(buf, op_sum)
                t1 = time.perf_counter_ns()
                _ = torch.ops.sgl_kernel.gemma_rmsnorm_cpu(buf, weight, 1e-6)
                t2 = time.perf_counter_ns()
                ar_times_us.append((t1 - t0) / 1e3)
                norm_times_us.append((t2 - t1) / 1e3)
                times_us.append((t2 - t0) / 1e3)
        else:
            raise ValueError(f"Unsupported op: {args.op}")

        times_us.sort()
        med_us = statistics.median(times_us)
        p95_us = times_us[int(0.95 * (len(times_us) - 1))]
        min_us = times_us[0]
        mean_us = statistics.fmean(times_us)

        # Gather rank medians to see cross-rank skew
        med_tensor = torch.tensor([med_us], dtype=torch.float64)
        gathered = [torch.zeros_like(med_tensor) for _ in range(world_size)]
        dist.all_gather(gathered, med_tensor)
        rank_meds = [float(g.item()) for g in gathered]

        if rank == 0:
            step_ms = case.calls_per_step * med_us / 1000.0
            bw_gbs = (nbytes / 1e9) / (med_us / 1e6) if med_us > 0 else 0.0
            entry = {
                "name": case.name,
                "model": case.model,
                "phase": case.phase,
                "M": case.M,
                "H": case.H,
                "bytes": nbytes,
                "calls_per_step": case.calls_per_step,
                "iters": iters,
                "median_us": round(med_us, 3),
                "min_us": round(min_us, 3),
                "p95_us": round(p95_us, 3),
                "mean_us": round(mean_us, 3),
                "rank_medians_us": [round(x, 3) for x in rank_meds],
                "step_ms": round(step_ms, 3),
                "alg_bw_gbs": round(bw_gbs, 2),
            }
            if args.op == "allreduce_gemma_norm":
                entry["ar_median_us"] = round(statistics.median(ar_times_us), 3)
                entry["norm_median_us"] = round(statistics.median(norm_times_us), 3)
            results.append(entry)

    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        result_queue.put(results)


def _format_bytes(nbytes: int) -> str:
    if nbytes >= 1024 * 1024:
        return f"{nbytes / (1024 * 1024):.2f} MiB"
    return f"{nbytes / 1024:.1f} KiB"


def _print_table(results: List[dict], args, cpu_binds: List[str]):
    print()
    print(f"=== SHM Collective Benchmark: op={args.op}, TP={args.tp}, dtype={args.dtype}, bind={'|'.join(cpu_binds)} ===")
    if args.op == "allreduce_gemma_norm":
        hdr = (
            f"{'Case':<22} {'Shape':<12} {'Bytes':>10} {'Calls':>5} "
            f"{'AR(us)':>9} {'Norm(us)':>9} {'Tot(us)':>9} {'Step(ms)':>9} {'AlgBW':>9}"
        )
    else:
        hdr = (
            f"{'Case':<22} {'Shape':<12} {'Bytes':>10} {'Calls':>5} "
            f"{'Min(us)':>9} {'Med(us)':>9} {'P95(us)':>9} {'Step(ms)':>9} {'AlgBW':>9}"
        )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        shape_s = f"{r['M']}x{r['H']}"
        bytes_s = _format_bytes(r["bytes"])
        if args.op == "allreduce_gemma_norm":
            print(
                f"{r['name']:<22} {shape_s:<12} {bytes_s:>10} {r['calls_per_step']:>5d} "
                f"{r['ar_median_us']:>9.2f} {r['norm_median_us']:>9.2f} {r['median_us']:>9.2f} "
                f"{r['step_ms']:>9.3f} {r['alg_bw_gbs']:>7.2f}GB/s"
            )
        else:
            print(
                f"{r['name']:<22} {shape_s:<12} {bytes_s:>10} {r['calls_per_step']:>5d} "
                f"{r['min_us']:>9.2f} {r['median_us']:>9.2f} {r['p95_us']:>9.2f} "
                f"{r['step_ms']:>9.3f} {r['alg_bw_gbs']:>7.2f}GB/s"
            )
    print()


def _compare_json(base_path: str, cur_path: str):
    with open(base_path) as f:
        base = json.load(f)
    with open(cur_path) as f:
        cur = json.load(f)
    bmap = {r["name"]: r for r in base["results"]}
    print(f"\n=== Compare: {base.get('label', base_path)} -> {cur.get('label', cur_path)} ===")
    hdr = f"{'Case':<22} {'Bytes':>10} {'Base(us)':>10} {'Cur(us)':>10} {'Speedup':>9} {'StepDelta(ms)':>14}"
    print(hdr)
    print("-" * len(hdr))
    for r in cur["results"]:
        b = bmap.get(r["name"])
        if not b:
            continue
        sp = b["median_us"] / r["median_us"] if r["median_us"] > 0 else 0.0
        d_ms = r["step_ms"] - b["step_ms"]
        print(
            f"{r['name']:<22} {_format_bytes(r['bytes']):>10} {b['median_us']:>10.2f} "
            f"{r['median_us']:>10.2f} {sp:>8.2f}x {d_ms:>+14.3f}"
        )
    print()


def main():
    parser = argparse.ArgumentParser(description="Benchmark SGLang CPU SHM collectives")
    parser.add_argument("--tp", type=int, default=2, help="Tensor parallel world size (default: 2)")
    parser.add_argument(
        "--bind",
        type=str,
        default=os.environ.get("SGLANG_CPU_OMP_THREADS_BIND", "40-79|80-119"),
        help="Pipe-separated CPU core ranges per rank (default: 40-79|80-119)",
    )
    parser.add_argument("--dtype", type=str, choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument(
        "--op",
        type=str,
        choices=["allreduce", "allreduce_gemma_norm"],
        default="allreduce",
    )
    parser.add_argument("--filter", type=str, default="", help="Comma-separated substring filter on case/model/phase")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--no-verify", dest="verify", action="store_false", default=True)
    parser.add_argument("--label", type=str, default="current")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "CUR_JSON"), default=None)
    args = parser.parse_args()

    if args.compare:
        _compare_json(args.compare[0], args.compare[1])
        return

    cpu_binds = [b.strip() for b in args.bind.split("|") if b.strip()]
    if len(cpu_binds) < args.tp:
        raise ValueError(f"--bind has {len(cpu_binds)} entries, need at least --tp={args.tp}: {args.bind}")
    cpu_binds = cpu_binds[: args.tp]

    master_port = _find_free_port()
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()

    mp.spawn(
        _worker,
        args=(args.tp, master_port, cpu_binds, args, result_queue),
        nprocs=args.tp,
        join=True,
    )

    results = result_queue.get()
    _print_table(results, args, cpu_binds)

    if args.save_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_json)), exist_ok=True)
        payload = {
            "label": args.label,
            "op": args.op,
            "tp": args.tp,
            "dtype": args.dtype,
            "bind": cpu_binds,
            "results": results,
        }
        with open(args.save_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved results to {args.save_json}")


if __name__ == "__main__":
    main()
