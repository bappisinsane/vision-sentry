"""Live Rich dashboard: pipeline telemetry, stages, VRAM, rolling event log.

Rendered from `StatusBus.snapshot()` on the event loop every second (see
`main._pipeline`). `vram_usage()` probes the local `nvidia-smi` binary with a
short cache — no GPU / no binary degrades to `None` (offline-safe, never
blocks the loop: call it via `asyncio.to_thread`).
"""

from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Sequence
from datetime import datetime

from rich.box import SIMPLE
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .. import __version__
from ..state import LogEntry, Snapshot

_LEVEL_STYLE = {
    "ALERT": "bold red",
    "ERROR": "red",
    "WARN": "yellow",
    "DETECT": "yellow",
    "CLEAN": "green",
    "INFO": "dim",
}
_LOG_ROWS = 12
_VRAM_CACHE_TTL_S = 3.0
_VRAM: tuple[float, tuple[int, int] | None] | None = None


def vram_usage(timeout_s: float = 2.0) -> tuple[int, int] | None:
    """(used_mb, total_mb) from nvidia-smi, cached briefly. None when absent."""
    global _VRAM
    now = time.monotonic()
    if _VRAM is not None and now - _VRAM[0] < _VRAM_CACHE_TTL_S:
        return _VRAM[1]
    usage: tuple[int, int] | None = None
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0:
                first = proc.stdout.strip().splitlines()[0]
                used, total = (int(p.strip()) for p in first.split(",")[:2])
                usage = (used, total)
        except (subprocess.TimeoutExpired, OSError, ValueError, IndexError):
            usage = None
    _VRAM = (now, usage)
    return usage


class Dashboard:
    """Composes the current snapshot + log tail into a Rich Layout."""

    def __init__(self, console: Console | None = None) -> None:
        self._console = console or Console()

    def render(
        self,
        snap: Snapshot,
        logs: Sequence[LogEntry],
        vram: tuple[int, int] | None = None,
    ) -> Layout:
        root = Layout()
        root.split_column(
            Layout(self._header(snap), name="header", size=3),
            Layout(name="body"),
            Layout(self._log_panel(logs), name="log", size=_LOG_ROWS + 2),
        )
        root["body"].split_row(
            Layout(self._stages_panel(snap), name="stages"),
            Layout(self._telemetry_panel(snap, vram), name="telemetry"),
        )
        return root

    def _header(self, snap: Snapshot) -> Panel:
        state = "running" if snap.running else "stopped"
        style = "bold green" if snap.running else "bold red"
        line = Text.assemble(
            ("vision-sentry ", "bold"),
            (f"v{__version__} ", "dim"),
            ("· ", "dim"),
            ("status: ", "dim"),
            (state, style),
        )
        return Panel(line, box=SIMPLE)

    def _stages_panel(self, snap: Snapshot) -> Panel:
        dets = snap.last_detections
        det_line = ", ".join(f"{d.class_name}@{d.confidence:.2f}" for d in dets[:3]) or "none"
        verdict = (
            "suspicious"
            if snap.last_verdict_suspicious is True
            else "clean"
            if snap.last_verdict_suspicious is False
            else "—"
        )
        table = Table(box=SIMPLE, show_header=False, expand=True)
        table.add_column("stage", style="bold", no_wrap=True)
        table.add_column("value", justify="right")
        table.add_row(
            "1 · gatekeeper", f"{snap.gatekeeper_fps:.1f} fps · {snap.gatekeeper_latency_ms:.0f} ms"
        )
        table.add_row("   detections", det_line)
        table.add_row("2 · vlm", f"{snap.reasoner_evals} evals · {snap.reasoner_alerts} alerts")
        table.add_row("   last verdict", f"{verdict} · {snap.reasoner_latency_ms:.0f} ms")
        table.add_row("   reason", snap.last_reason[:80] or "—")
        table.add_row(
            "3 · actions", f"{snap.events_written} clips · {snap.action_failures} failures"
        )
        table.add_row("   last event", snap.last_event_path.rsplit("/", 1)[-1] or "—")
        return Panel(table, title="pipeline stages", border_style="dim")

    def _telemetry_panel(self, snap: Snapshot, vram: tuple[int, int] | None) -> Panel:
        table = Table(box=SIMPLE, show_header=False, expand=True)
        table.add_column("metric", style="bold", no_wrap=True)
        table.add_column("value", justify="right")
        table.add_row(
            "ingest",
            f"{snap.ingest_fps:.1f} fps · q={snap.ingest_queue_depth} · {snap.dropped_frames} dropped",
        )
        table.add_row(
            "ring", f"{snap.ring_frames} frames · {snap.ring_bytes / (1024 * 1024):.0f} MB"
        )
        vram_line = "n/a (no nvidia-smi)" if vram is None else f"{vram[0]} / {vram[1]} MiB"
        table.add_row("vram", vram_line)
        return Panel(table, title="telemetry", border_style="dim")

    def _log_panel(self, logs: Sequence[LogEntry]) -> Panel:
        table = Table(box=SIMPLE, show_header=False, expand=True)
        table.add_column("ts", style="dim", width=10, no_wrap=True)
        table.add_column("level", width=7, no_wrap=True)
        table.add_column("message", overflow="ellipsis")
        for entry in logs[-_LOG_ROWS:]:
            stamp = datetime.fromtimestamp(entry.ts).strftime("%H:%M:%S")
            style = _LEVEL_STYLE.get(entry.level, "white")
            table.add_row(stamp, Text(entry.level, style=style), entry.message)
        return Panel(table, title="event log", border_style="dim")
