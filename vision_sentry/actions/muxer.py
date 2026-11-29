"""In-RAM MP4 muxing via the bundled imageio-ffmpeg binary (piped subprocess).

Zero-disk-wear (RULES.md): JPEG frames stream to ffmpeg's stdin and the MP4
bytes are captured on stdout entirely in memory. A pipe is not seekable, so
the output uses fragmented MP4 (`frag_keyframe+empty_moov`). No temp files.

The subprocess is driven asynchronously (`asyncio.create_subprocess_exec`),
so muxing never blocks the event loop or the capture path.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import imageio_ffmpeg

from ..ingest.ring_buffer import Frame

_CHUNK = 256 * 1024


class MuxError(RuntimeError):
    """ffmpeg failed, timed out, or produced no output."""


def select_clip_frames(
    frames: Sequence[Frame],
    window_s: float,
    target_fps: float,
    end_ts: float | None = None,
) -> list[Frame]:
    """Frames within [end_ts - window_s, end_ts], decimated to ~target_fps.

    Always includes the newest frame (the flagged keyframe). Source rate is
    estimated from timestamps, so any ingest fps works.
    """
    if window_s <= 0:
        raise ValueError(f"window must be > 0, got {window_s}")
    if target_fps <= 0:
        raise ValueError(f"target fps must be > 0, got {target_fps}")
    if not frames:
        return []
    end = end_ts if end_ts is not None else frames[-1].ts
    start = end - window_s
    window = [f for f in frames if start <= f.ts <= end]
    if len(window) <= 1:
        return window
    span = window[-1].ts - window[0].ts
    src_fps = (len(window) - 1) / max(span, 1e-6)
    stride = max(1, round(src_fps / target_fps))
    # Walk backwards so the newest frame is always retained.
    idxs = list(range(len(window) - 1, -1, -stride))
    idxs.reverse()
    return [window[i] for i in idxs]


def _ffmpeg_cmd(ffmpeg: str, fps: float) -> list[str]:
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-framerate",
        f"{fps:.3f}",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "frag_keyframe+empty_moov+default_base_moof",
        "-f",
        "mp4",
        "pipe:1",
    ]


async def amux_jpegs(frames: Sequence[Frame], fps: float, timeout_s: float = 120.0) -> bytes:
    """Stream JPEG frames to ffmpeg and return the fragmented MP4 bytes."""
    if not frames:
        raise MuxError("cannot mux an empty clip")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = await asyncio.create_subprocess_exec(
        *_ffmpeg_cmd(ffmpeg, fps),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        for frame in frames:
            data = frame.jpeg
            for i in range(0, len(data), _CHUNK):
                proc.stdin.write(data[i : i + _CHUNK])
                await proc.stdin.drain()
        proc.stdin.write_eof()
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise MuxError(f"ffmpeg mux timed out after {timeout_s}s") from None
    if proc.returncode != 0:
        tail = err.decode(errors="replace")[-400:]
        raise MuxError(f"ffmpeg mux failed ({proc.returncode}): {tail}")
    if not out:
        raise MuxError("ffmpeg produced empty output")
    return out
