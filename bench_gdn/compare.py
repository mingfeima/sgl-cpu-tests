#!/usr/bin/env python3
"""Compare 2+ saved JSON GDN/KDA benchmark runs and emit a Markdown speedup table."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def load_run(path: str):
    data = json.loads(Path(path).read_text())
    meta = data.get("metadata", {})
    label = meta.get("label") or Path(path).stem
    by_case = {r["case"]: r for r in data.get("results", [])}
    return label, meta, by_case


def main():
    parser = argparse.ArgumentParser(
        description="Compare CPU GDN/KDA benchmark JSON files."
    )
    parser.add_argument("files", nargs="+", help="2 or more JSON result files (first is baseline).")
    parser.add_argument("--metric", choices=["median_ms", "p10_ms", "min_ms", "mean_ms"], default="median_ms")
    parser.add_argument("--unit", choices=["auto", "ms", "us"], default="auto", help="auto = us for decode, ms for prefill.")
    parser.add_argument("--phase", choices=["decode", "prefill"], default=None, help="Filter by phase.")
    parser.add_argument(
        "--op",
        choices=["gdn_prefill", "kda_prefill", "gdn_decode", "kda_decode", "conv1d_prefill", "conv1d_decode"],
        default=None,
        help="Filter by op.",
    )
    parser.add_argument("--filter", type=str, default=None, help="Only include cases containing this substring.")
    parser.add_argument("--labels", nargs="*", default=None, help="Override column labels.")
    args = parser.parse_args()

    if len(args.files) < 2:
        raise SystemExit("Provide at least 2 JSON files to compare.")

    runs = [load_run(f) for f in args.files]
    if args.labels:
        if len(args.labels) != len(runs):
            raise SystemExit("--labels count must match number of files.")
        runs = [(lbl, meta, by_case) for lbl, (_, meta, by_case) in zip(args.labels, runs)]

    all_cases: list[str] = []
    case_phase: dict[str, str] = {}
    case_op: dict[str, str] = {}
    seen: set[str] = set()
    for _, _, by_case in runs:
        for c, rec in by_case.items():
            if c in seen:
                continue
            if args.phase and rec.get("phase") != args.phase:
                continue
            if args.op and rec.get("op") != args.op:
                continue
            if args.filter and args.filter not in c:
                continue
            seen.add(c)
            all_cases.append(c)
            case_phase[c] = rec.get("phase", "unknown")
            case_op[c] = rec.get("op", "unknown")

    base_label, _, base_map = runs[0]
    unit_hdr = "us/ms" if args.unit == "auto" else args.unit
    headers = ["Case", f"{base_label} ({unit_hdr})"]
    for label, _, _ in runs[1:]:
        headers.append(f"{label} ({unit_hdr})")
        headers.append(f"{label} vs {base_label}")

    print("| " + " | ".join(headers) + " |")
    print("|---" + "|---:" * (len(headers) - 1) + "|")

    speedups_all: list[list[float]] = [[] for _ in runs[1:]]
    speedups_by_op: dict[str, list[list[float]]] = {}

    for case in all_cases:
        ph = case_phase[case]
        op = case_op[case]
        u = ("us" if ph == "decode" else "ms") if args.unit == "auto" else args.unit
        scale = 1e3 if u == "us" else 1.0
        suffix = f" {u}" if args.unit == "auto" else ""
        fmt = (lambda v: f"{v:.1f}{suffix}") if u == "us" else (lambda v: f"{v:.3f}{suffix}")

        base_rec = base_map.get(case)
        base_val = base_rec[args.metric] if base_rec else None
        row = [f"`{case}`", fmt(base_val * scale) if base_val is not None else "—"]
        for idx, (_, _, m) in enumerate(runs[1:]):
            rec = m.get(case)
            val = rec[args.metric] if rec else None
            if val is None:
                row.extend(["—", "—"])
            else:
                row.append(fmt(val * scale))
                if base_val is not None and val > 0:
                    sp = base_val / val
                    speedups_all[idx].append(sp)
                    speedups_by_op.setdefault(op, [[] for _ in runs[1:]])[idx].append(sp)
                    sp_str = f"**{sp:.2f}x**" if sp >= 1.05 else f"{sp:.2f}x"
                    row.append(sp_str)
                else:
                    row.append("—")
        print("| " + " | ".join(row) + " |")

    print()
    for idx, (label, _, _) in enumerate(runs[1:]):
        sps = speedups_all[idx]
        if not sps:
            continue
        gm = math.exp(sum(math.log(x) for x in sps) / len(sps))
        parts = [f"overall **{gm:.2f}x** ({len(sps)} shared cases)"]
        for op, op_lists in speedups_by_op.items():
            osps = op_lists[idx]
            if osps:
                ogm = math.exp(sum(math.log(x) for x in osps) / len(osps))
                parts.append(f"{op} **{ogm:.2f}x** ({len(osps)})")
        print(f"- **{label} vs {base_label}**: " + ", ".join(parts))


if __name__ == "__main__":
    main()
