"""Rolling in-memory JPEG ring buffer (RULES.md: RAM only, zero disk wear)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Frame:
    ts: float  # monotonic seconds at capture
    jpeg: bytes


class RingBuffer:
    """Retention = max(seconds) and max_bytes budget; evicts oldest first.

    A single oversized frame is always kept so an event flush always has at
    least one keyframe. No disk I/O ever happens here.
    """

    def __init__(self, seconds: float = 30.0, max_bytes: int = 512 * 1024 * 1024) -> None:
        if seconds <= 0 or max_bytes <= 0:
            raise ValueError("ring buffer requires seconds > 0 and max_bytes > 0")
        self._seconds = seconds
        self._max_bytes = max_bytes
        self._frames: deque[Frame] = deque()
        self._bytes = 0
        self._lock = threading.Lock()

    def push(self, jpeg: bytes, ts: float | None = None) -> None:
        """Append a frame; evict expired (time) then over-budget (bytes) frames."""
        with self._lock:
            now = ts if ts is not None else time.monotonic()
            self._frames.append(Frame(now, jpeg))
            self._bytes += len(jpeg)
            self._evict(now)

    def _evict(self, now: float) -> None:
        cutoff = now - self._seconds
        while self._frames and self._frames[0].ts < cutoff:
            self._bytes -= len(self._frames.popleft().jpeg)
        while self._bytes > self._max_bytes and len(self._frames) > 1:
            self._bytes -= len(self._frames.popleft().jpeg)

    def snapshot(self) -> list[Frame]:
        """Copy of buffered frames, oldest first. For event flush (Phase 3)."""
        with self._lock:
            return list(self._frames)

    def stats(self) -> tuple[int, int]:
        with self._lock:
            return len(self._frames), self._bytes

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._bytes = 0
