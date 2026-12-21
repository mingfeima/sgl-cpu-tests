"""Shared utilities for Xeon CPU GDN / KDA benchmark suite.

Compatible with SGLang CPU kernel builds loaded either via pip-installed
`sgl_kernel` or a local CMake/Ninja `common_ops` build directory on `PYTHONPATH`.
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import torch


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
            'Set PYTHONPATH="$REPO_DIR/python:$REPO_DIR/python/sglang/kernels/aot/python:$BUILD_DIR" '
            "or install sgl-kernel."
        )
    return torch.ops.sgl_kernel, loaded_from


def parse_int_list_arg(raw: list[str] | None, default: list[int]) -> list[int]:
    """Parse integer list flags accepting both space- and comma-separated values."""
    if not raw:
        return list(default)
    out: list[int] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip()
            if tok:
                out.append(int(tok))
    return out


def parse_str_list_arg(
    raw: list[str] | None,
    default: tuple[str, ...],
    allowed: tuple[str, ...] | None = None,
) -> list[str]:
    """Parse string list flags accepting both space- and comma-separated values."""
    if not raw:
        return list(default)
    parsed: list[str] = []
    for item in raw:
        for tok in item.split(","):
            tok = tok.strip().lower()
            if not tok:
                continue
            if allowed is not None and tok not in allowed:
                raise SystemExit(f"Unsupported value '{tok}'. Choices: {', '.join(allowed)}")
            if tok not in parsed:
                parsed.append(tok)
    return parsed


def default_prefill_iters(T: int) -> tuple[int, int]:
    """Return (warmup, iters) scaled by prefill token count T."""
    if T >= 16384:
        return 3, 5
    if T >= 8192:
        return 3, 8
    if T >= 4096:
        return 3, 10
    if T >= 2048:
        return 4, 12
    return 5, 15


def default_decode_iters(bs: int, steps: int = 1) -> tuple[int, int]:
    """Return (warmup, iters) scaled by decode batch size and steps."""
    tokens = bs * steps
    if tokens >= 64:
        return 10, 40
    if tokens >= 20:
        return 10, 60
    return 15, 100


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
    fn: Callable[[], Any],
    warmup: int,
    iters: int,
) -> tuple[Any, dict[str, float]]:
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


def collect_metadata(loaded_from: str, label: str | None = None) -> dict[str, Any]:
    repo_dir = os.environ.get("REPO_DIR")
    return {
        "label": label or _git_rev(repo_dir) or "run",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": platform.node(),
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "loaded_from": loaded_from,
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
