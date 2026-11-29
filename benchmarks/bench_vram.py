#!/usr/bin/env python3
"""Phase 5: VRAM stress under continuous Stage-1 inference (RULES.md: <500MB).

Why in-process: on this WSL2/WDDM stack neither nvidia-smi (reports per-process
VRAM as N/A) nor a parent process's cudaMemGetInfo (cannot see child
allocations) can attribute VRAM to the daemon, and absolute readings drift with
Windows-host load because the paravirtualized GPU shares VRAM with the desktop.
This harness therefore measures in-process: it constructs the *real* daemon
gatekeeper (ONNXGatekeeper — same class, same session options, including the
450MB gpu_mem_limit), settles a cudaMemGetInfo baseline, runs continuous JPEG
inference for --duration seconds (the sampler's exact path: decode ->
letterbox -> infer -> postprocess), samples free device memory every 0.25s,
then destroys the session and verifies free memory returns to baseline.
Fails if the peak delta >= 500MB or if memory is not released.

Ingest/ring/VLM/actions use host RAM, not VRAM, so gatekeeper-only is the
complete VRAM footprint of the daemon.

Usage: .venv/bin/python benchmarks/bench_vram.py [--duration 30] [--provider cuda|cpu]
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import glob
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from _gpu_env import ensure_gpu_env
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision_sentry.detector.onnx_gatekeeper import ONNXGatekeeper  # noqa: E402

_VRAM_CAP_MB = 500.0
_MB = 1 << 20
MODEL = ROOT / "models" / "yolov8n.onnx"

console = Console()


def _load_cudart() -> object:
    """ctypes handle for the CUDA runtime (cudaMemGetInfo)."""
    pattern = str(
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
        / "cuda_runtime"
        / "lib"
        / "libcudart.so*"
    )
    candidates = glob.glob(pattern)
    if not candidates:
        # system CUDA (real Linux host)
        candidates = glob.glob("/usr/lib/x86_64-linux-gnu/libcudart.so*")
    if not candidates:
        raise RuntimeError("libcudart not found — CUDA runtime missing")
    lib = ctypes.CDLL(candidates[0])
    lib.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    lib.cudaMemGetInfo.restype = ctypes.c_int
    return lib


def _free_mb(lib: object) -> float:
    free = ctypes.c_size_t()
    total = ctypes.c_size_t()
    rc = lib.cudaMemGetInfo(ctypes.byref(free), ctypes.byref(total))  # type: ignore[attr-defined]
    if rc != 0:
        return 0.0
    return free.value / _MB


def _settle(lib: object, n: int = 4, step: float = 0.25) -> float:
    """Average free device memory over n samples (settles WSL host noise)."""
    vals = [v for _ in range(n) if (v := _free_mb(lib)) > 0]
    if not vals:
        raise RuntimeError("cudaMemGetInfo returned no valid readings — GPU not visible?")
    time.sleep(step * n)
    return sum(vals) / len(vals)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--provider", default="cuda", choices=("cuda", "cpu"))
    args = ap.parse_args()
    ensure_gpu_env()  # WSL: nvidia pip libs on LD_LIBRARY_PATH, re-exec if needed

    if not MODEL.exists():
        console.print(f"[red]model not found: {MODEL} (run scripts/fetch_model.py)[/red]")
        return 2

    cudart = _load_cudart()
    baseline = _settle(cudart)

    console.print(
        f"[cyan]bench: VRAM stress[/cyan] provider={args.provider} "
        f"duration={args.duration:.0f}s model=yolov8n.onnx ({MODEL.stat().st_size / 1e6:.1f} MB)"
    )

    gatekeeper = ONNXGatekeeper(model_path=MODEL, conf_threshold=0.35, provider=args.provider)
    console.print(f"  providers: {', '.join(gatekeeper.providers)}")

    # Synthetic frame matching the daemon ingest path (480x640 @ q85).
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        console.print("[red]imencode failed[/red]")
        return 2
    jpeg = buf.tobytes()

    samples: list[float] = []
    latencies: list[float] = []
    det_count = 0
    start = time.monotonic()
    deadline = start + args.duration
    last_sample = 0.0
    n_infer = 0
    while time.monotonic() < deadline:
        result = gatekeeper.infer_jpeg(jpeg)
        latencies.append(result.latency_ms)
        det_count = len(result.detections)
        n_infer += 1
        now = time.monotonic()
        if now - last_sample >= 0.25:
            if (v := _free_mb(cudart)) > 0:
                samples.append(v)
            last_sample = now

    del gatekeeper
    gc.collect()
    time.sleep(0.5)
    after = _settle(cudart)

    deltas = [baseline - s for s in samples]
    peak = max(deltas) if deltas else 0.0
    mean = sum(deltas) / len(deltas) if deltas else 0.0
    ok = peak < _VRAM_CAP_MB
    released = (baseline - after) < 32.0  # within 32MB of baseline after teardown

    lat = sorted(latencies)
    table = Table(
        title=f"bench: VRAM stress ({args.provider}, {args.duration:.0f}s continuous inference)",
        title_justify="left",
    )
    table.add_column("metric")
    table.add_column("value", justify="right")
    rows = [
        ("baseline free (MB)", f"{baseline:.0f}"),
        ("peak VRAM delta (MB)", f"{peak:.0f}"),
        ("mean delta (MB)", f"{mean:.0f}"),
        ("samples", f"{len(samples)}"),
        (f"cap (RULES.md <{_VRAM_CAP_MB:.0f}MB)", "PASS" if ok else "FAIL"),
        ("VRAM released on teardown", "PASS" if released else "FAIL"),
        (f"gatekeeper ({args.provider}) fps", f"{n_infer / args.duration:.1f}"),
        ("latency p50 (ms)", f"{lat[len(lat) // 2]:.1f}" if lat else "n/a"),
        ("latency p95 (ms)", f"{lat[int(len(lat) * 0.95) - 1]:.1f}" if lat else "n/a"),
        ("detections on last frame", f"{det_count}"),
    ]
    for metric, value in rows:
        table.add_row(metric, value)
    console.print(table)
    return 0 if (ok and released) else 1


if __name__ == "__main__":
    sys.exit(main())
