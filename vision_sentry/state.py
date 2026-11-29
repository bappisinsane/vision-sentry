"""Thread-safe telemetry bus shared across pipeline threads (TUI consumer in Phase 4)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

_EMA_ALPHA = 0.2


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class LogEntry:
    ts: float  # monotonic seconds
    level: str
    message: str


@dataclass(frozen=True)
class Snapshot:
    ingest_fps: float = 0.0
    ingest_queue_depth: int = 0
    gatekeeper_fps: float = 0.0
    gatekeeper_latency_ms: float = 0.0
    ring_frames: int = 0
    ring_bytes: int = 0
    dropped_frames: int = 0
    last_detections: tuple[Detection, ...] = ()
    running: bool = False
    reasoner_evals: int = 0
    reasoner_alerts: int = 0
    reasoner_latency_ms: float = 0.0
    last_verdict_suspicious: bool | None = None
    last_reason: str = ""
    events_written: int = 0
    action_failures: int = 0
    last_event_path: str = ""


class StatusBus:
    """Lock-protected telemetry plus rolling event log."""

    def __init__(self, max_log_entries: int = 200) -> None:
        self._lock = threading.Lock()
        self._log: deque[LogEntry] = deque(maxlen=max_log_entries)
        self._ingest_fps = 0.0
        self._ingest_queue_depth = 0
        self._dropped_frames = 0
        self._gatekeeper_fps = 0.0
        self._gatekeeper_latency_ms = 0.0
        self._last_gk_ts = 0.0
        self._ring_frames = 0
        self._ring_bytes = 0
        self._last_detections: tuple[Detection, ...] = ()
        self._running = False
        self._reasoner_evals = 0
        self._reasoner_alerts = 0
        self._reasoner_latency_ms = 0.0
        self._last_verdict_suspicious: bool | None = None
        self._last_reason = ""
        self._events_written = 0
        self._action_failures = 0
        self._last_event_path = ""

    # ---- writers (any thread) ----

    def log(self, level: str, message: str) -> None:
        with self._lock:
            self._log.append(LogEntry(time.monotonic(), level, message))

    def record_ingest(self, fps: float, queue_depth: int, dropped: int) -> None:
        with self._lock:
            self._ingest_fps = fps
            self._ingest_queue_depth = queue_depth
            self._dropped_frames = dropped

    def record_ring(self, frames: int, bytes_: int) -> None:
        with self._lock:
            self._ring_frames = frames
            self._ring_bytes = bytes_

    def record_gatekeeper(self, latency_ms: float, detections: list[Detection]) -> None:
        now = time.monotonic()
        with self._lock:
            if self._last_gk_ts:
                inst_fps = 1.0 / max(now - self._last_gk_ts, 1e-6)
                self._gatekeeper_fps = _ema(self._gatekeeper_fps, inst_fps)
            self._last_gk_ts = now
            self._gatekeeper_latency_ms = _ema(self._gatekeeper_latency_ms, latency_ms)
            self._last_detections = tuple(detections)

    def record_reasoner(
        self, latency_ms: float, suspicious: bool, reason: str, alerted: bool
    ) -> None:
        with self._lock:
            self._reasoner_evals += 1
            if alerted:
                self._reasoner_alerts += 1
            self._reasoner_latency_ms = _ema(self._reasoner_latency_ms, latency_ms)
            self._last_verdict_suspicious = suspicious
            self._last_reason = reason

    def record_alert_event(
        self, path: str, size_bytes: int, action_ok: int, action_failed: int
    ) -> None:
        with self._lock:
            if path:  # dry-run dispatches record nothing on disk
                self._events_written += 1
            self._action_failures += action_failed
            self._last_event_path = path

    def record_running(self, running: bool) -> None:
        with self._lock:
            self._running = running

    # ---- readers ----

    def snapshot(self) -> Snapshot:
        with self._lock:
            return Snapshot(
                ingest_fps=self._ingest_fps,
                ingest_queue_depth=self._ingest_queue_depth,
                gatekeeper_fps=self._gatekeeper_fps,
                gatekeeper_latency_ms=self._gatekeeper_latency_ms,
                ring_frames=self._ring_frames,
                ring_bytes=self._ring_bytes,
                dropped_frames=self._dropped_frames,
                last_detections=self._last_detections,
                running=self._running,
                reasoner_evals=self._reasoner_evals,
                reasoner_alerts=self._reasoner_alerts,
                reasoner_latency_ms=self._reasoner_latency_ms,
                last_verdict_suspicious=self._last_verdict_suspicious,
                last_reason=self._last_reason,
                events_written=self._events_written,
                action_failures=self._action_failures,
                last_event_path=self._last_event_path,
            )

    def logs(self) -> list[LogEntry]:
        with self._lock:
            return list(self._log)


def _ema(prev: float, value: float) -> float:
    if prev == 0.0:
        return value
    return prev * (1.0 - _EMA_ALPHA) + value * _EMA_ALPHA
