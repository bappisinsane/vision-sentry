#!/usr/bin/env python3
"""Phase 5: detection accuracy + latency across hardware profiles (CPU vs CUDA).

Downloads two known person-bearing test images (bus.jpg: 4 persons + 1 bus;
zidane.jpg: 2 persons — standard YOLO ecosystem test images) on first run,
then runs the gatekeeper with each provider and reports:
  * per-image person detections (recall proxy: >= 1 person expected per image)
  * cross-provider agreement: greedy IoU of the highest-confidence person
    boxes — the same weights must agree regardless of execution provider.
  * latency stats per provider.

Usage: .venv/bin/python benchmarks/bench_accuracy.py [--runs 50]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import urllib.request
from pathlib import Path

from _gpu_env import ensure_gpu_env
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "benchmarks" / "assets"
IMAGES = {
    "bus.jpg": "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg",
    "zidane.jpg": "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg",
}
EXPECTED_PERSONS = {"bus.jpg": 4, "zidane.jpg": 2}

console = Console()


def _fetch(name: str, url: str) -> Path:
    dest = ASSETS / name
    if dest.exists():
        return dest
    ASSETS.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    print(f"fetching {name} ...")
    with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as fh:  # noqa: S310 - pinned https URL
        fh.write(resp.read())
    tmp.replace(dest)
    return dest


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _greedy_iou(
    boxes_a: list[tuple[float, float, float, float]],
    boxes_b: list[tuple[float, float, float, float]],
) -> float:
    """Mean best-match IoU pairing greedy by confidence order (best-first)."""
    if not boxes_a or not boxes_b:
        return 0.0
    used: set[int] = set()
    total = 0.0
    for a in boxes_a:
        best, best_i = 0.0, -1
        for i, b in enumerate(boxes_b):
            if i in used:
                continue
            score = _iou(a, b)
            if score > best:
                best, best_i = score, i
        if best_i >= 0:
            used.add(best_i)
            total += best
    return total / len(boxes_a)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--providers", default="cpu,cuda")
    args = ap.parse_args()
    ensure_gpu_env()

    from vision_sentry.detector.onnx_gatekeeper import ONNXGatekeeper

    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    model = ROOT / "models" / "yolov8n.onnx"
    if not model.exists():
        console.print("[red]model missing — run scripts/fetch_model.py first[/red]")
        return 2

    images = {name: _fetch(name, url) for name, url in IMAGES.items()}
    jpegs = {name: path.read_bytes() for name, path in images.items()}

    gk = {p: ONNXGatekeeper(model, provider=p) for p in providers}
    for g in gk.values():  # warmup
        for jpeg in jpegs.values():
            g.infer_jpeg(jpeg)

    table = Table(title="bench: gatekeeper accuracy + latency by provider", title_justify="left")
    table.add_column("image")
    table.add_column("provider")
    table.add_column("persons", justify="right")
    table.add_column("max conf", justify="right")
    table.add_column("recall", justify="right")
    table.add_column("IoU vs " + "".join(p for p in providers if p != "cpu"), justify="right")
    table.add_column("mean ms", justify="right")
    table.add_column("p95 ms", justify="right")

    latencies: dict[str, list[float]] = {p: [] for p in providers}
    per_provider_detections: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {
        p: {} for p in providers
    }
    all_ok = True

    for name, jpeg in jpegs.items():
        expected = EXPECTED_PERSONS[name]
        for p in providers:
            boxes: list[tuple[float, float, float, float]] = []
            confs: list[float] = []
            result = gk[p].infer_jpeg(jpeg)
            for d in result.detections:
                if d.class_id == 0:  # person
                    boxes.append((d.x1, d.y1, d.x2, d.y2))
                    confs.append(d.confidence)
            per_provider_detections[p][name] = boxes
            for _ in range(args.runs):  # latency
                r = gk[p].infer_jpeg(jpeg)
                latencies[p].append(r.latency_ms)
            sort = sorted(latencies[p])
            mean = statistics.fmean(latencies[p])
            p95 = sort[int(len(sort) * 0.95) - 1]
            recall_ok = len(boxes) >= 1
            all_ok = all_ok and recall_ok
            max_conf = max(confs) if confs else 0.0

            other = [q for q in providers if q != p]
            iou_str = "-"
            if other:
                other_boxes = per_provider_detections[other[0]].get(name, [])
                if boxes and other_boxes:
                    iou_str = f"{_greedy_iou(boxes, other_boxes):.2f}"
            table.add_row(
                name,
                p,
                f"{len(boxes)}/{expected}",
                f"{max_conf:.2f}",
                "PASS" if recall_ok else "FAIL",
                iou_str,
                f"{mean:.1f}",
                f"{p95:.1f}",
            )

    console.print(table)
    for p in providers:
        sort = sorted(latencies[p])
        print(
            f"[{p}] latency mean={statistics.fmean(latencies[p]):.1f} ms "
            f"p50={sort[len(sort) // 2]:.1f} ms p95={sort[int(len(sort) * 0.95) - 1]:.1f} ms "
            f"throughput={1000.0 / statistics.fmean(latencies[p]):.1f} fps"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
