#!/usr/bin/env python3
"""Benchmark: ingest throughput, queue health, ring RAM. No camera needed.

Usage: .venv/bin/python benchmarks/bench_ingest.py [--duration 10] [--fps 30]
"""

from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rich.console import Console  # noqa: E402
from rich.table import Table  # noqa: E402

from vision_sentry.ingest.ring_buffer import RingBuffer  # noqa: E402
from vision_sentry.ingest.stream import StreamGrabber  # noqa: E402
from vision_sentry.state import StatusBus  # noqa: E402

console = Console()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    bus = StatusBus()
    ring = RingBuffer(seconds=30.0, max_bytes=512 * 1024 * 1024)
    grabber = StreamGrabber(
        source="synthetic",
        width=1280,
        height=720,
        fps=args.fps,
        jpeg_quality=82,
        max_queue=8,
        bus=bus,
    )

    grabber.start()
    start = time.monotonic()
    frames = 0
    max_queue_depth = 0
    deadline = start + args.duration
    while time.monotonic() < deadline:
        pkt = grabber.get(0.5)
        if pkt is None:
            if grabber.ended:
                break
            continue
        ring.push(pkt.jpeg, pkt.ts)
        frames += 1
        max_queue_depth = max(max_queue_depth, grabber.queue_depth)
    elapsed = time.monotonic() - start
    grabber.stop()

    ring_frames, ring_bytes = ring.stats()
    table = Table(title="bench: ingest", title_justify="left")
    table.add_column("metric")
    table.add_column("value", justify="right")
    rows = [
        ("duration (s)", f"{elapsed:.1f}"),
        ("frames", f"{frames}"),
        ("ingest fps", f"{frames / elapsed:.1f}"),
        ("dropped (queue full)", f"{grabber.dropped}"),
        ("max queue depth", f"{max_queue_depth}"),
        ("ring frames (30s window)", f"{ring_frames}"),
        ("ring RAM (MB)", f"{ring_bytes / (1024 * 1024):.1f}"),
        ("peak RSS (MB)", f"{rss_mb():.1f}"),
    ]
    for metric, value in rows:
        table.add_row(metric, value)
    console.print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
