import os
from time import time

import torch

import sgl_kernel  # noqa: F401  # load torch.ops.sgl_kernel


torch.manual_seed(1111)

DTYPES = [torch.bfloat16]

# (batch_size, num_q_heads, num_kv_heads, head_dim)
CASES = [
    # Decode-like workload.
    (1, 16, 4, 256),
    # Long prefill workload.
    (4000, 16, 4, 256),
]


def _gemma_rmsnorm_native_per_head(x: torch.Tensor, weight: torch.Tensor, head_dim: int, eps: float) -> torch.Tensor:
    x_f = x.float().reshape(-1, head_dim)
    variance = x_f.pow(2).mean(dim=-1, keepdim=True)
    out_f = x_f * torch.rsqrt(variance + eps)
    out_f = out_f * (weight.float() + 1.0)
    return out_f.to(x.dtype).reshape_as(x)


def native_fused_qk_gemma_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    head_dim: int,
):
    q_out = _gemma_rmsnorm_native_per_head(q, q_weight, head_dim, eps)
    k_out = _gemma_rmsnorm_native_per_head(k, k_weight, head_dim, eps)
    return q_out, k_out


def bench_one(batch_size: int, num_q_heads: int, num_kv_heads: int, head_dim: int, dtype: torch.dtype):
    q_size = num_q_heads * head_dim
    k_size = num_kv_heads * head_dim
    eps = 1e-6

    q = torch.randn([batch_size, q_size], dtype=dtype)
    k = torch.randn([batch_size, k_size], dtype=dtype)
    q_weight = torch.randn([head_dim], dtype=dtype)
    k_weight = torch.randn([head_dim], dtype=dtype)

    q_ref, k_ref = native_fused_qk_gemma_rmsnorm(q, k, q_weight, k_weight, eps, head_dim)
    q_out, k_out = torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_cpu(
        q, k, q_weight, k_weight, eps, head_dim
    )

    atol = 1e-2 if dtype is torch.bfloat16 else 1e-3
    rtol = 1e-2 if dtype is torch.bfloat16 else 1e-3
    torch.testing.assert_close(q_out, q_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(k_out, k_ref, atol=atol, rtol=rtol)

    # Keep total work stable across decode/prefill scales.
    if batch_size == 1:
        default_niters = 20000
    elif batch_size < 256:
        default_niters = 2000
    else:
        default_niters = 200
    niters = int(os.environ.get("NITERS", default_niters))
    warmup = int(os.environ.get("WARMUP", min(20, niters // 10)))

    for _ in range(warmup):
        torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_cpu(q, k, q_weight, k_weight, eps, head_dim)
    t0 = time()
    for _ in range(niters):
        torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_cpu(q, k, q_weight, k_weight, eps, head_dim)
    t1 = time()
    fused_us = (t1 - t0) * 1_000_000 / niters

    for _ in range(warmup):
        native_fused_qk_gemma_rmsnorm(q, k, q_weight, k_weight, eps, head_dim)
    t0 = time()
    for _ in range(niters):
        native_fused_qk_gemma_rmsnorm(q, k, q_weight, k_weight, eps, head_dim)
    t1 = time()
    native_us = (t1 - t0) * 1_000_000 / niters

    speedup = native_us / fused_us
    print(
        "### fused_qk_gemma_rmsnorm_cpu: "
        f"batch={batch_size}, q_heads={num_q_heads}, kv_heads={num_kv_heads}, "
        f"head_dim={head_dim}, dtype={dtype}, niters={niters}, "
        f"fused={fused_us:.3f} us, native={native_us:.3f} us, speedup={speedup:.3f}x"
    )


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads())))
    print(f"torch_num_threads={torch.get_num_threads()}")
    for dtype in DTYPES:
        for case in CASES:
            bench_one(*case, dtype)


if __name__ == "__main__":
    main()
