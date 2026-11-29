"""RingBuffer: retention, byte budget, snapshot isolation."""

from __future__ import annotations

import pytest

from vision_sentry.ingest.ring_buffer import RingBuffer


def test_time_eviction() -> None:
    ring = RingBuffer(seconds=2.0, max_bytes=10 * 1024 * 1024)
    ring.push(b"a", ts=0.0)
    ring.push(b"b", ts=0.9)
    ring.push(b"c", ts=2.0)
    ring.push(b"d", ts=3.0)
    frames, _ = ring.stats()
    assert frames == 2  # a,b expired at now=3.0 (cutoff 1.0); c,d kept
    assert [f.jpeg for f in ring.snapshot()] == [b"c", b"d"]


def test_byte_budget_eviction() -> None:
    ring = RingBuffer(seconds=60.0, max_bytes=100)
    ring.push(b"x" * 40, ts=1.0)
    ring.push(b"y" * 40, ts=2.0)
    ring.push(b"z" * 40, ts=3.0)
    frames, bytes_ = ring.stats()
    assert frames == 2
    assert bytes_ == 80 <= 100


def test_snapshot_isolation() -> None:
    ring = RingBuffer(seconds=60.0, max_bytes=10 * 1024 * 1024)
    ring.push(b"a", ts=1.0)
    snap = ring.snapshot()
    snap.clear()
    assert ring.stats()[0] == 1


def test_single_oversized_frame_kept() -> None:
    ring = RingBuffer(seconds=60.0, max_bytes=10)
    ring.push(b"x" * 100, ts=1.0)
    frames, _ = ring.stats()
    assert frames == 1  # never empty: event flush always has a keyframe


def test_clear() -> None:
    ring = RingBuffer(seconds=60.0, max_bytes=10 * 1024 * 1024)
    ring.push(b"a", ts=1.0)
    ring.clear()
    assert ring.stats() == (0, 0)


def test_invalid_params() -> None:
    with pytest.raises(ValueError):
        RingBuffer(seconds=0.0)
    with pytest.raises(ValueError):
        RingBuffer(max_bytes=0)
