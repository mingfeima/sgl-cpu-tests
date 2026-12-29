#!/usr/bin/env python3
"""Xeon CPU Activation benchmarks (gelu_tanh_and_mul_cpu, silu_and_mul_cpu, gelu_and_mul_cpu)."""

from __future__ import annotations

import argparse
import os
import statistics
import time

import torch
import torch.nn.functional as F

import sgl_kernel  # noqa: F401

# (name, model, N_out, num_layers, default_op)
ACTIVATION_SHAPES = [
    ("gemma4-dense-mlp", "gemma4-26b-a4b", 1056, 30, "gelu_tanh_and_mul"),
    ("qwen3.8-mlp", "qwen3.8-27b", 8704, 64, "silu_and_mul"),
    ("qwen3.6-shared-mlp", "qwen3.6-35b-a3b", 256, 40, "silu_and_mul"),
]

M_LIST = [1, 3, 4, 16, 256, 512, 1024, 2048]

OP_MAP = {
    "gelu_tanh_and_mul": (
        torch.ops.sgl_kernel.gelu_tanh_and_mul_cpu,
        lambda x, n: F.gelu(x[:, :n].float(), approximate="tanh") * x[:, n:].float(),
    ),
    "silu_and_mul": (
        torch.ops.sgl_kernel.silu_and_mul_cpu,
        lambda x, n: F.silu(x[:, :n].float()) * x[:, n:].float(),
    ),
    "gelu_and_mul": (
        torch.ops.sgl_kernel.gelu_and_mul_cpu,
        lambda x, n: F.gelu(x[:, :n].float(), approximate="none") * x[:, n:].float(),
    ),
}


def main():
    parser = argparse.ArgumentParser(description="Xeon CPU activation kernel benchmark")
    parser.add_argument("--ops", nargs="+", default=None, choices=list(OP_MAP.keys()))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    nth = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    torch.set_num_threads(nth)
    print(f"activation | torch={torch.__version__}, threads={torch.get_num_threads()}")

    for name, model, N, num_layers, default_op in ACTIVATION_SHAPES:
        if args.models and model not in args.models:
            continue
        ops = args.ops if args.ops else [default_op]
        for op_name in ops:
            fn, ref_fn = OP_MAP[op_name]
            print(f"\n--- {name} ({op_name}, N={N}, {num_layers}L) ---")
            for M in M_LIST:
                torch.manual_seed(1111)
                x = torch.randn(M, 2 * N, dtype=torch.bfloat16)
                ref = ref_fn(x, N)
                out = fn(x)
                max_err = (out.float() - ref).abs().max().item()
                it = args.iters if M >= 256 else args.iters * 5
                for _ in range(args.warmup):
                    fn(x)
                times = []
                for _ in range(it):
                    t0 = time.perf_counter()
                    fn(x)
                    t1 = time.perf_counter()
                    times.append((t1 - t0) * 1000.0)
                med = statistics.median(times)
                mn = min(times)
                bw = (3 * M * N * 2 / (med * 1e-3)) / 1e9
                print(
                    f"  M={M:4d}, N={N:4d}: median={med*1000:7.2f} us (min={mn*1000:7.2f} us) | "
                    f"{num_layers:2d}L={med*num_layers:6.3f} ms | BW={bw:6.1f} GB/s | max_err={max_err:.4f}"
                )


if __name__ == "__main__":
    main()
