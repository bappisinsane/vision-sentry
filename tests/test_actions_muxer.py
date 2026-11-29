"""Stage-3 muxer: clip frame selection + in-RAM MP4 muxing over bundled ffmpeg."""

from __future__ import annotations

import asyncio

import cv2
import numpy as np
import pytest

from vision_sentry.actions.muxer import MuxError, amux_jpegs, select_clip_frames
from vision_sentry.ingest.ring_buffer import Frame


def _frames(n: int, fps: float = 30.0, start: float = 1.0) -> list[Frame]:
    return [Frame(start + i / fps, _jpeg()) for i in range(n)]


def _jpeg(width: int = 320, height: int = 240) -> bytes:
    frame = np.full((height, width, 3), 90, dtype=np.uint8)
    cv2.rectangle(frame, (40, 40), (280, 200), (255, 255, 255), -1)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok
    return buf.tobytes()


# ---- select_clip_frames ----


def test_select_window_and_decimation() -> None:
    frames = _frames(900, fps=30.0)  # 30 s @ 30 fps
    selected = select_clip_frames(frames, window_s=12.0, target_fps=10.0)
    assert selected, "window must not be empty"
    newest = frames[-1]
    assert selected[-1] is newest  # flagged keyframe always retained
    assert all(f.ts >= newest.ts - 12.0 for f in selected)
    assert len(selected) == pytest.approx(120, abs=6)


def test_select_target_fps_above_source_keeps_all() -> None:
    frames = _frames(50, fps=10.0)
    selected = select_clip_frames(frames, window_s=30.0, target_fps=20.0)
    assert len(selected) == 50


def test_select_empty() -> None:
    assert select_clip_frames([], window_s=5.0, target_fps=10.0) == []


def test_select_single_frame() -> None:
    one = [Frame(5.0, _jpeg())]
    assert select_clip_frames(one, window_s=5.0, target_fps=10.0) == one


def test_select_respects_end_ts() -> None:
    frames = _frames(10, fps=10.0, start=0.0)  # ts 0.0..0.9
    selected = select_clip_frames(frames, window_s=5.0, target_fps=10.0, end_ts=0.3)
    assert all(f.ts <= 0.3 for f in selected)


def test_select_rejects_bad_args() -> None:
    frames = _frames(5)
    with pytest.raises(ValueError, match="window"):
        select_clip_frames(frames, window_s=0.0, target_fps=10.0)
    with pytest.raises(ValueError, match="target fps"):
        select_clip_frames(frames, window_s=5.0, target_fps=0.0)


# ---- amux_jpegs ----


def test_mux_jpegs_produces_fragmented_mp4() -> None:
    frames = _frames(10, fps=5.0)
    out = asyncio.run(amux_jpegs(frames, fps=5.0))
    assert b"ftyp" in out[:32], "MP4 must start with an ftyp box"
    assert len(out) > 500


def test_mux_empty_raises() -> None:
    with pytest.raises(MuxError, match="empty"):
        asyncio.run(amux_jpegs([], fps=5.0))
