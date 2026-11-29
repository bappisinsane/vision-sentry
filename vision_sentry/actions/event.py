"""Stage-3 event dispatcher: ring flush -> MP4 -> AES-256-GCM -> OS actions.

Triggered by the reasoner on a confirmed ALERT (suspicious && confident).
The pre-event window from the in-RAM ring is muxed to a fragmented MP4 in
memory, encrypted with AES-256-GCM, and atomically written to the events dir;
then the OS actions (lock / notify / script) run. Any stage failure is logged
and counted but never propagates — the pipeline keeps running.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

from ..ingest.ring_buffer import Frame, RingBuffer
from ..state import StatusBus
from .actuator import Actuator
from .encryptor import Encryptor
from .muxer import amux_jpegs, select_clip_frames


class EventDispatcher:
    def __init__(
        self,
        ring: RingBuffer,
        encryptor: Encryptor,
        actuator: Actuator,
        *,
        events_dir: Path,
        clip_seconds: float = 12.0,
        clip_fps: float = 10.0,
        bus: StatusBus,
        dry_run: bool = False,
    ) -> None:
        self._ring = ring
        self._encryptor = encryptor
        self._actuator = actuator
        self._events_dir = events_dir
        self._clip_seconds = clip_seconds
        self._clip_fps = clip_fps
        self._bus = bus
        self._dry_run = dry_run
        self._last_path: Path | None = None

    async def dispatch(self, ts: float, reason: str) -> None:
        """Handle one confirmed ALERT. Never raises (worker must survive)."""
        clip_size = 0
        if self._dry_run:
            self._bus.log("INFO", "actions: dry-run, no clip written and no OS action executed")
        else:
            frames = self._ring.snapshot()
            clip = select_clip_frames(frames, self._clip_seconds, self._clip_fps, end_ts=ts)
            if not clip:
                self._bus.log("WARN", "actions: no frames in retention window for event clip")
            else:
                clip_size = await self._write_clip(clip, ts)

        results = await self._actuator.execute(reason=reason)
        failed = sum(1 for r in results if not r.ok)
        for r in results:
            self._bus.log("WARN" if not r.ok else "INFO", f"actions: {r.name}: {r.detail}")
        self._bus.record_alert_event(
            str(self._last_path) if self._last_path is not None else "",
            clip_size,
            len(results) - failed,
            failed,
        )

    async def _write_clip(self, frames: list[Frame], ts: float) -> int:
        """Mux -> encrypt -> atomic write. Returns the encrypted clip size."""
        mp4 = await amux_jpegs(frames, fps=self._clip_fps)
        path = self._clip_path(ts)
        self._encryptor.write_atomic(path, mp4)
        self._last_path = path
        size = path.stat().st_size
        self._bus.log("INFO", f"actions: wrote encrypted clip {path} ({size / 1024:.0f} KiB)")
        return size

    def _clip_path(self, ts: float) -> Path:
        stamp = datetime.fromtimestamp(ts, tz=UTC).strftime("%Y%m%dT%H%M%SZ")
        return self._events_dir / f"{stamp}-{uuid.uuid4().hex[:8]}.mp4.enc"

    @property
    def last_path(self) -> Path | None:
        return self._last_path
