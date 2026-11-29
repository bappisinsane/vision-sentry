"""Frame grabber: RTSP URL, video file, or synthetic test source.

Dedicated daemon thread so capture never blocks the asyncio event loop.
Frames are JPEG-encoded in this thread and pushed into a bounded queue;
on overflow the newest frame is dropped so ingestion never stutters
(RULES.md: non-blocking I/O).
"""

from __future__ import annotations

import contextlib
import queue
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from ..state import StatusBus

_RTSP_PROTOCOLS = ("rtsp://", "rtsps://", "rtmp://")


@dataclass(frozen=True)
class FramePacket:
    ts: float  # monotonic seconds at capture
    jpeg: bytes


class StreamGrabber:
    def __init__(
        self,
        source: str,
        width: int,
        height: int,
        fps: float,
        jpeg_quality: int,
        max_queue: int,
        bus: StatusBus,
        loop_file: bool = True,
    ) -> None:
        self._source = source
        self._width = width
        self._height = height
        self._fps = fps
        self._jpeg_quality = jpeg_quality
        self._max_queue = max_queue
        self._bus = bus
        self._loop_file = loop_file
        self._queue: queue.Queue[FramePacket | None] = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._dropped = 0

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def dropped(self) -> int:
        return self._dropped

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="ingest", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop producer, join thread, drain queued frames (deterministic shutdown)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def get(self, timeout: float) -> FramePacket | None:
        """Block up to `timeout`. FramePacket on data; None on timeout or when
        the producer has shut down (distinguish via the `ended` property)."""
        deadline = time.monotonic() + timeout
        while not self._stop.is_set():
            try:
                return self._queue.get(timeout=0.25)
            except queue.Empty:
                if time.monotonic() >= deadline:
                    return None
                continue
        return None

    @property
    def ended(self) -> bool:
        """True once the producer thread has terminated."""
        return self._thread is None or not self._thread.is_alive()

    # ---- producer ----

    def _run(self) -> None:
        try:
            if self._source == "synthetic":
                self._run_synthetic()
            else:
                self._run_capture()
        except Exception as exc:  # pragma: no cover - defensive
            self._bus.log("ERROR", f"ingest: fatal {exc!r}")
        finally:
            with contextlib.suppress(queue.Full):  # consumer exits on stop anyway
                self._queue.put_nowait(None)

    def _run_capture(self) -> None:
        is_rtsp = self._source.lower().startswith(_RTSP_PROTOCOLS)
        cap: cv2.VideoCapture | None = None
        while not self._stop.is_set():
            if cap is None:
                cap = self._open()
                if cap is None:
                    if not is_rtsp:
                        self._bus.log("ERROR", f"ingest: cannot open source {self._source}")
                        return
                    self._bus.log("WARN", "ingest: stream open failed, retrying in 2s")
                    if self._stop.wait(2.0):
                        return
                    continue
            ok, frame = cap.read()
            if not ok:
                cap.release()
                cap = None
                if is_rtsp:
                    self._bus.log("WARN", "ingest: stream lost, reconnecting in 2s")
                    if self._stop.wait(2.0):
                        return
                elif self._loop_file:
                    cap = self._open()
                    if cap is None:
                        return
                else:
                    self._bus.log("INFO", "ingest: end of file")
                    return
            else:
                self._publish(frame)
        if cap is not None:
            cap.release()

    def _open(self) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            cap.release()
            return None
        if self._source.lower().startswith(_RTSP_PROTOCOLS):
            # single-buffer capture: lowest possible latency
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run_synthetic(self) -> None:
        """Camera-less source: noise + moving blob (detection smoke tests)."""
        interval = 1.0 / max(self._fps, 1.0)
        t0 = time.monotonic()
        count = 0
        rng = np.random.default_rng(0)
        max_x = max(self._width - 80, 1)
        max_y = max(self._height - 160, 1)
        while not self._stop.is_set():
            frame = rng.integers(0, 64, (self._height, self._width, 3), dtype=np.uint8)
            x = (count * 3) % max_x
            y = (count * 2) % max_y
            cv2.rectangle(frame, (int(x), int(y)), (int(x) + 80, int(y) + 160), (255, 255, 255), -1)
            self._publish(frame)
            count += 1
            delay = t0 + count * interval - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)

    def _publish(self, frame: np.ndarray) -> None:
        if frame.shape[0] == 0 or frame.shape[1] == 0:
            return
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
        if not ok:
            return
        packet = FramePacket(time.monotonic(), buf.tobytes())
        try:
            self._queue.put_nowait(packet)
        except queue.Full:
            self._dropped += 1
