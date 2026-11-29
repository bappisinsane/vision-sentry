#!/usr/bin/env python3
"""Phase 5: end-to-end cascade through the real daemon CLI.

Builds a short MP4 with a person (extracted from a real photo) moving across
the frame, starts a loopback mock Ollama server, runs the actual
`vision_sentry run` CLI (CUDA provider, VLM + actions enabled), waits for an
encrypted event clip to land in the events dir, then SIGTERMs the daemon and
verifies clean shutdown. Decrypts the clip and checks the MP4 magic bytes.

Usage: .venv/bin/python benchmarks/bench_e2e.py [--provider cuda] [--timeout 90]
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from _gpu_env import ensure_gpu_env
from _mock_ollama import MockOllama
from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "benchmarks" / "assets"
ZIDANE_URL = "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/zidane.jpg"

console = Console()


def _build_person_video(dest: Path, seconds: float = 6.0, fps: float = 30.0) -> Path:
    """Person photo translated across a dark background -> motion video."""
    import cv2
    import numpy as np

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    src = ASSETS / "zidane.jpg"
    if not src.exists():
        ASSETS.mkdir(parents=True, exist_ok=True)
        tmp = src.with_name(src.name + ".tmp")
        with urllib.request.urlopen(ZIDANE_URL, timeout=60) as resp, tmp.open("wb") as fh:  # noqa: S310 - pinned https
            fh.write(resp.read())
        tmp.replace(src)
    person = cv2.imread(str(src))
    if person is None:
        raise RuntimeError(f"cannot read {src}")
    h, w = 720, 1280
    ph = int(h * 0.8)
    pw = int(ph * person.shape[1] / person.shape[0])
    person = cv2.resize(person, (pw, ph))
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {dest}")
    try:
        total = int(seconds * fps)
        for i in range(total):
            frame = np.full((h, w, 3), 24, dtype=np.uint8)
            x = int((i / total) * (w - pw))
            y = h - ph - 40
            frame[y : y + ph, x : x + pw] = person
            writer.write(frame)
    finally:
        writer.release()
    return dest


def _wait_for_clip(events_dir: Path, timeout_s: float) -> Path | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        clips = sorted(events_dir.glob("*.mp4.enc"))
        if clips:
            return clips[0]
        time.sleep(0.5)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--timeout", type=float, default=90.0)
    args = ap.parse_args()
    ensure_gpu_env()

    mock = MockOllama(latency_s=0.05)
    mock.start()
    tmp = Path(tempfile.mkdtemp(prefix="vs-e2e-"))
    events_dir = tmp / "events"
    video = _build_person_video(tmp / "person.mp4")

    cfg = tmp / "e2e.toml"
    cfg.write_text(
        f"""
[ingest]
fps = 30.0

[gatekeeper]
provider = "{args.provider}"
conf_threshold = 0.35
sample_fps = 8.0

[vlm]
enabled = true
host = "{mock.host}"
port = {mock.port}
model = "llama3.2-vision"
cooldown_s = 2.0
min_suspicious_conf = 0.5
keyframe_mode = "crop"

[actions]
enabled = true
lock_session = false
notify = false
events_dir = "{events_dir}"
clip_seconds = 4.0
clip_fps = 10.0
key_file = "{tmp}/encryption.key"
timeout_s = 5.0
""".lstrip(),
        encoding="utf-8",
    )

    cmd = [
        sys.executable,
        "-m",
        "vision_sentry.main",
        "run",
        "--config",
        str(cfg),
        "--source",
        str(video),
        "--verbose",
    ]
    started = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=dict(os.environ),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    clip: Path | None = None
    try:
        clip = _wait_for_clip(events_dir, args.timeout)
    finally:
        wait_elapsed = time.monotonic() - started
        proc.send_signal(signal.SIGTERM)
        try:
            out, _ = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
    shutdown_elapsed = time.monotonic() - started - wait_elapsed

    # pull telemetry from the daemon's summary table (rich box-drawing format)
    def _sum_int(label: str) -> int:
        for line in out.splitlines():
            m = re.search(rf"{re.escape(label)}\s+[│|]?\s*(\d+)\s*[│|]?", line)
            if m:
                return int(m.group(1))
        return 0

    evals = _sum_int("VLM evaluations")
    alerts = _sum_int("confirmed VLM alerts")
    events = _sum_int("encrypted event clips")

    clip_ok = clip is not None and clip.exists() and clip.stat().st_size > 0
    decrypt_ok = False
    mp4_magic = False
    if clip_ok:
        from vision_sentry.actions.encryptor import Encryptor

        enc = Encryptor(key_file=cfg.parent / "encryption.key")
        plain = enc.decrypt(clip.read_bytes())
        decrypt_ok = True
        mp4_magic = plain[:8] == b"\x00\x00\x00\x18ftyp" or b"ftyp" in plain[:64]

    table = Table(title=f"bench: E2E cascade ({args.provider})", title_justify="left")
    table.add_column("check")
    table.add_column("result", justify="right")
    rows = [
        ("daemon exit code (SIGTERM)", f"{proc.returncode}"),
        ("person video frames", f"{int(6.0 * 30.0)}"),
        ("VLM evaluations", f"{evals}"),
        ("confirmed VLM alerts", f"{alerts}"),
        ("encrypted clips on disk", f"{events}"),
        ("clip found", "PASS" if clip_ok else "FAIL"),
        ("AES-256-GCM decrypt", "PASS" if decrypt_ok else "FAIL"),
        ("MP4 magic bytes", "PASS" if mp4_magic else "FAIL"),
        ("mock ollama calls", f"{mock.calls}"),
        ("time to first clip (s)", f"{wait_elapsed:.1f}"),
        ("SIGTERM shutdown (s)", f"{shutdown_elapsed:.1f}"),
    ]
    for name, value in rows:
        table.add_row(name, value)
    console.print(table)

    ok = (
        proc.returncode == 0
        and clip_ok
        and decrypt_ok
        and mp4_magic
        and alerts >= 1
        and events >= 1
        and evals >= 1
    )
    if not ok:
        console.print(out[-3000:])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
