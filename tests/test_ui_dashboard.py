"""Phase-4 UI: dashboard rendering smoke + nvidia-smi VRAM probe."""

from __future__ import annotations

import io
import subprocess
import time

import pytest
from rich.console import Console

from vision_sentry.state import Detection, LogEntry, Snapshot
from vision_sentry.ui.dashboard import Dashboard, vram_usage


def _render(snap: Snapshot, logs: list[LogEntry], vram: tuple[int, int] | None = None) -> str:
    out = io.StringIO()
    console = Console(file=out, width=100, height=60, force_terminal=False)
    console.print(Dashboard(console=console).render(snap, logs, vram))
    return out.getvalue()


def _snap(**overrides: object) -> Snapshot:
    base: dict[str, object] = {
        "ingest_fps": 29.8,
        "ingest_queue_depth": 2,
        "gatekeeper_fps": 7.9,
        "gatekeeper_latency_ms": 74.0,
        "ring_frames": 175,
        "ring_bytes": 50_000_000,
        "dropped_frames": 0,
        "running": True,
        "reasoner_evals": 3,
        "reasoner_alerts": 1,
        "reasoner_latency_ms": 1200.0,
        "last_verdict_suspicious": True,
        "last_reason": "person at the door",
        "events_written": 1,
        "action_failures": 0,
        "last_event_path": "/var/lib/vision-sentry/events/20260101T000000Z-ab12cd34.mp4.enc",
        **overrides,
    }
    return Snapshot(**base)  # type: ignore[arg-type]


def test_render_smoke_contains_sections() -> None:
    out = _render(_snap(), [LogEntry(time.monotonic(), "INFO", "pipeline: started")])
    assert "vision-sentry" in out
    assert "gatekeeper" in out
    assert "vlm" in out
    assert "actions" in out
    assert "ring" in out
    assert "event log" in out
    assert "person at the door" in out


def test_render_running_state() -> None:
    assert "running" in _render(_snap(), [])
    assert "stopped" in _render(_snap(running=False), [])


def test_render_detections_line() -> None:
    det = Detection(0, "person", 0.92, 1.0, 2.0, 3.0, 4.0)
    out = _render(_snap(last_detections=(det,)), [])
    assert "person@0.92" in out


def test_render_vram_present_and_absent() -> None:
    assert "1234 / 8192 MiB" in _render(_snap(), [], vram=(1234, 8192))
    assert "no nvidia-smi" in _render(_snap(), [], vram=None)


def test_render_log_rows_colored_levels() -> None:
    logs = [
        LogEntry(time.monotonic(), "ALERT", "vlm: suspicious"),
        LogEntry(time.monotonic(), "CLEAN", "vlm: clean"),
    ]
    out = _render(_snap(), logs)
    assert "vlm: suspicious" in out
    assert "vlm: clean" in out


# ---- vram_usage ----


def _reset_vram_cache() -> None:
    import vision_sentry.ui.dashboard as dash

    dash._VRAM = None  # noqa: SLF001 - test hook for module cache


def test_vram_usage_parses_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_vram_cache()

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], 0, stdout="1234, 8192\n", stderr="")

    monkeypatch.setattr("vision_sentry.ui.dashboard.shutil.which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr("vision_sentry.ui.dashboard.subprocess.run", fake_run)
    assert vram_usage() == (1234, 8192)


def test_vram_usage_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_vram_cache()
    monkeypatch.setattr("vision_sentry.ui.dashboard.shutil.which", lambda _: None)
    assert vram_usage() is None


def test_vram_usage_nonzero_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_vram_cache()

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args[0], 1, stdout="", stderr="no gpu")

    monkeypatch.setattr("vision_sentry.ui.dashboard.shutil.which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr("vision_sentry.ui.dashboard.subprocess.run", fake_run)
    assert vram_usage() is None


def test_vram_usage_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_vram_cache()

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired("nvidia-smi", 2)

    monkeypatch.setattr("vision_sentry.ui.dashboard.shutil.which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr("vision_sentry.ui.dashboard.subprocess.run", fake_run)
    assert vram_usage() is None


def test_vram_usage_cache_short_circuits(monkeypatch: pytest.MonkeyPatch) -> None:
    _reset_vram_cache()
    calls: list[int] = []

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(1)
        return subprocess.CompletedProcess(args[0], 0, stdout="100, 8000\n", stderr="")

    monkeypatch.setattr("vision_sentry.ui.dashboard.shutil.which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr("vision_sentry.ui.dashboard.subprocess.run", fake_run)
    assert vram_usage() == (100, 8000)
    assert vram_usage() == (100, 8000)  # served from cache
    assert len(calls) == 1
