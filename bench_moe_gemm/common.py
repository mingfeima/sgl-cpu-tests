"""Shared utilities for Xeon CPU MoE & GEMM benchmark suite.

Compatible with both pre-PR#57155 (`main`) and post-PR#57155 (`opt/mxfp4_w4a8`+)
CPU kernel builds, whether loaded via pip-installed `sgl_kernel` or a local
CMake/Ninja `common_ops` build directory on `PYTHONPATH`.
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import subprocess
import time
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable

import torch


class CPUQuantMethod(IntEnum):
    UNQUANT = 0
    INT8_W8A8 = 1
    FP8_W8A16 = 2
    INT4_W4A8 = 3
    MXFP4_W4A16 = 4
    MXFP4_W4A8_INT8 = 5


class CPUQuantAlgo(IntEnum):
    AWQ = 0
    GPTQ = 1


def load_cpu_ops():
    """Import SGLang CPU ops via `sgl_kernel` or `common_ops` and return namespace."""
    loaded_from = None
    for mod_name in ("sgl_kernel", "common_ops"):
        try:
            __import__(mod_name)
            loaded_from = mod_name
            break
        except ImportError:
            continue
    if loaded_from is None:
        raise ImportError(
            "Could not import `sgl_kernel` or `common_ops`. "
            "Set PYTHONPATH=\"$REPO_DIR/python:$REPO_DIR/python/sglang/kernels/aot/python:$BUILD_DIR\" "
            "or install sgl-kernel."
        )
    return torch.ops.sgl_kernel, loaded_from


def has_mxfp4_w4a8(ops) -> bool:
    return hasattr(ops, "convert_mxfp4_weight_packed") and hasattr(
        ops, "mxfp4_w4a8_scaled_mm_cpu"
    )


def default_mxfp4_method(ops) -> CPUQuantMethod:
    """Resolve active MXFP4 method: W4A8_INT8 by default when supported (PR#57155+), else W4A16."""
    env_flag = os.environ.get("SGLANG_ENABLE_CPU_MXFP4_W4A8", "1").lower()
    if has_mxfp4_w4a8(ops) and env_flag not in ("0", "false", "no"):
        return CPUQuantMethod.MXFP4_W4A8_INT8
    return CPUQuantMethod.MXFP4_W4A16


def parse_dtypes_arg(raw: list[str] | None, default: tuple[str, ...], allowed: tuple[str, ...]) -> list[str]:
    """Parse --dtypes accepting both space-separated (`bf16 fp8`) and comma-separated (`bf16,fp8`)."""
    if not raw:
        return list(default)
    parsed: list[str] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok not in allowed:
                raise SystemExit(f"Unsupported dtype '{tok}'. Choices: {', '.join(allowed)}")
            if tok not in parsed:
                parsed.append(tok)
    return parsed


def parse_int_list_arg(raw: list[str] | None, default: list[int]) -> list[int]:
    """Parse --M accepting both space-separated (`1 16 256`) and comma-separated (`1,16,256`)."""
    if not raw:
        return list(default)
    out: list[int] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                out.append(int(tok))
    return out


def parse_str_list_arg(raw: list[str] | None) -> list[str]:
    """Parse string list flags accepting both space- and comma-separated values."""
    if not raw:
        return []
    out: list[str] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                out.append(tok)
    return out


def pack_mxfp4_weight(ops, weight_u8: torch.Tensor, scale_u8: torch.Tensor, quant_method: CPUQuantMethod):
    """Pack MXFP4 weight + E8M0 scale, working on both `main` and PR#57155+."""
    if hasattr(ops, "convert_mxfp4_weight_packed"):
        return ops.convert_mxfp4_weight_packed(weight_u8, scale_u8, int(quant_method))
    if quant_method == CPUQuantMethod.MXFP4_W4A8_INT8:
        raise NotImplementedError("MXFP4_W4A8_INT8 requires PR#57155+ (`convert_mxfp4_weight_packed`).")
    return ops.convert_weight_packed(weight_u8), ops.convert_scale_packed(scale_u8), None


def default_iters(M: int, is_moe: bool = False) -> tuple[int, int]:
    """Return (warmup, iters) matching the PR#57155 benchmark protocol."""
    if is_moe:
        if M >= 4096:
            return 3, 5
        if M >= 1024:
            return 3, 9
        if M >= 64:
            return 4, 15
        return 5, 25
    else:
        if M >= 1024:
            return 4, 9
        if M >= 64:
            return 4, 21
        return 5, 31


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def bench_fn(
    fn: Callable[[], torch.Tensor],
    warmup: int,
    iters: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run `fn` under inference_mode and return (last_output, stats_ms)."""
    with torch.inference_mode():
        out = None
        for _ in range(warmup):
            out = fn()
        ts_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = fn()
            ts_ms.append((time.perf_counter() - t0) * 1e3)
    ts_sorted = sorted(ts_ms)
    stats = {
        "median_ms": statistics.median(ts_sorted),
        "p10_ms": percentile(ts_sorted, 10.0),
        "min_ms": ts_sorted[0],
        "max_ms": ts_sorted[-1],
        "mean_ms": statistics.fmean(ts_sorted),
        "iters": iters,
        "warmup": warmup,
    }
    return out, stats


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    denom = bf.norm().item()
    if denom == 0.0:
        return (af - bf).norm().item()
    return (af - bf).norm().item() / denom


def parse_dtype(name: str) -> torch.dtype:
    key = name.lower()
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp16", "float16", "half"):
        return torch.float16
    raise ValueError(f"Unsupported activation dtype: {name}")


def _git_rev(repo_dir: str | None) -> str | None:
    if not repo_dir or not Path(repo_dir).exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "--short=10", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{branch}@{out}"
    except Exception:
        return None


def collect_metadata(loaded_from: str, ops, label: str | None = None) -> dict[str, Any]:
    repo_dir = os.environ.get("REPO_DIR")
    return {
        "label": label or _git_rev(repo_dir) or "run",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": platform.node(),
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "loaded_from": loaded_from,
        "has_mxfp4_w4a8": has_mxfp4_w4a8(ops),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "ld_preload": os.environ.get("LD_PRELOAD"),
        "git_rev": _git_rev(repo_dir),
    }


def save_results_json(path: str, metadata: dict[str, Any], records: list[dict[str, Any]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": metadata, "results": records}
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved {len(records)} records to {out_path}")


def format_latency(ms: float, unit: str = "ms") -> str:
    if unit == "us":
        return f"{ms * 1e3:9.1f}"
    return f"{ms:9.3f}"


def print_header(metadata: dict[str, Any], unit: str = "ms") -> None:
    print(
        f"Label={metadata['label']} | Threads={metadata['num_threads']} | "
        f"PyTorch={metadata['torch_version']} | Ops={metadata['loaded_from']} | "
        f"MXFP4_W4A8={metadata['has_mxfp4_w4a8']}"
    )
    u = "us" if unit == "us" else "ms"
    print(
        f"{'Case':<52s} | {f'med ({u})':>9s} | {f'p10 ({u})':>9s} | "
        f"{f'min-max ({u})':>17s} | {'extra':<16s}"
    )
    print("-" * 114)


def print_row(name: str, stats: dict[str, float], unit: str = "ms", extra: str = "") -> None:
    scale = 1e3 if unit == "us" else 1.0
    med = stats["median_ms"] * scale
    p10 = stats["p10_ms"] * scale
    lo = stats["min_ms"] * scale
    hi = stats["max_ms"] * scale
    if unit == "us":
        rng = f"{lo:7.1f}-{hi:7.1f}"
        print(f"{name:<52s} | {med:9.1f} | {p10:9.1f} | {rng:>17s} | {extra:<16s}")
    else:
        rng = f"{lo:7.3f}-{hi:7.3f}"
        print(f"{name:<52s} | {med:9.3f} | {p10:9.3f} | {rng:>17s} | {extra:<16s}")
