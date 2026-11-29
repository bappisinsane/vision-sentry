"""StreamGrabber: synthetic source, queue bounds, clean shutdown."""

from __future__ import annotations

import time

from vision_sentry.ingest.stream import StreamGrabber
from vision_sentry.state import StatusBus

FPS = 30.0


def _grabber(max_queue: int = 8) -> StreamGrabber:
    return StreamGrabber(
        source="synthetic",
        width=640,
        height=480,
        fps=FPS,
        jpeg_quality=82,
        max_queue=max_queue,
        bus=StatusBus(),
    )


def test_synthetic_frames_are_jpeg() -> None:
    grabber = _grabber()
    grabber.start()
    try:
        packets = []
        deadline = time.monotonic() + 2.0
        while len(packets) < 5 and time.monotonic() < deadline:
            pkt = grabber.get(0.5)
            if pkt is None:
                continue
            packets.append(pkt)
        assert len(packets) == 5
        for pkt in packets:
            assert pkt.jpeg.startswith(b"\xff\xd8")  # JPEG SOI marker
    finally:
        grabber.stop()


def test_queue_bounded_drops_newest() -> None:
    grabber = _grabber(max_queue=4)
    grabber.start()
    try:
        time.sleep(0.4)  # ~12 frames produced, 4 retained
        assert grabber.queue_depth <= 4
        assert grabber.dropped >= 5
    finally:
        grabber.stop()


def test_fps_within_bounds() -> None:
    grabber = _grabber()
    grabber.start()
    try:
        start = time.monotonic()
        count = 0
        deadline = start + 1.0
        while time.monotonic() < deadline:
            pkt = grabber.get(0.5)
            if pkt is None:
                continue
            count += 1
        elapsed = time.monotonic() - start
        measured = count / elapsed
        assert 15.0 <= measured <= 45.0, f"measured {measured:.1f} fps"
    finally:
        grabber.stop()


def test_stop_returns_none_and_thread_joined() -> None:
    grabber = _grabber()
    grabber.start()
    grabber.stop()
    assert grabber.get(0.1) is None  # producer shut down
    assert grabber.ended
    assert grabber.queue_depth == 0
