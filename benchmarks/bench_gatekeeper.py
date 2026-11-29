#!/usr/bin/env python3
"""Benchmark: gatekeeper per-frame latency (model required).

Usage: .venv/bin/python benchmarks/bench_gatekeeper.py [--provider cpu] [--runs 100]

On CUDA/ROCm the 450MB gpu_mem_limit from RULES.md is applied automatically.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from vision_sentry.detector.onnx_gatekeeper import ONNXGatekeeper  # noqa: E402

console = Console()
MODEL = Path("models/yolov8n.onnx")


def synthetic_jpegs(count: int, width: int = 640, height: int = 480) -> list[bytes]:
    rng = np.random.default_rng(1)
    jpegs: list[bytes] = []
    for i in range(count):
        frame = rng.integers(0, 64, (height, width, 3), dtype=np.uint8)
        x = (i * 40) % max(width - 100, 1)
        cv2.rectangle(frame, (x, 50), (x + 100, 350), (255, 255, 255), -1)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        assert ok
        jpegs.append(buf.tobytes())
    return jpegs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", default="cpu", choices=("cpu", "auto", "cuda", "rocm"))
    ap.add_argument("--runs", type=int, default=100)
    args = ap.parse_args()
    if not MODEL.exists():
        console.print(f"[red]model missing: {MODEL} (run scripts/fetch_model.py)[/red]")
        return 2

    gatekeeper = ONNXGatekeeper(MODEL, provider=args.provider)
    jpegs = synthetic_jpegs(10)

    for jpeg in jpegs[:5]:  # warmup
        gatekeeper.infer_jpeg(jpeg)

    latencies: list[float] = []
    detections = 0
    for i in range(args.runs):
        result = gatekeeper.infer_jpeg(jpegs[i % len(jpegs)])
        latencies.append(result.latency_ms)
        detections += len(result.detections)

    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    mean = statistics.fmean(latencies)

    table = Table(
        title=f"bench: gatekeeper ({'/'.join(gatekeeper.providers)})", title_justify="left"
    )
    table.add_column("metric")
    table.add_column("value", justify="right")
    rows = [
        ("runs", f"{args.runs}"),
        ("mean latency (ms)", f"{mean:.1f}"),
        ("p50 (ms)", f"{p50:.1f}"),
        ("p95 (ms)", f"{p95:.1f}"),
        ("max (ms)", f"{max(latencies):.1f}"),
        ("throughput (fps)", f"{1000.0 / mean:.1f}"),
        ("detections (sum)", f"{detections}"),
    ]
    for metric, value in rows:
        table.add_row(metric, value)
    console.print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
