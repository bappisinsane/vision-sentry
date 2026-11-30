"""Stage-3 event dispatcher: ring flush -> mux -> AES-256-GCM write, plus the
full alert cascade (VLM verdict -> on_alert -> encrypted clip on disk)."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from vision_sentry.actions.actuator import Actuator
from vision_sentry.actions.encryptor import Encryptor
from vision_sentry.actions.event import EventDispatcher
from vision_sentry.config import VlmConfig
from vision_sentry.ingest.ring_buffer import RingBuffer
from vision_sentry.state import Detection, StatusBus
from vision_sentry.vlm.keyframe import KeyframeExtractor
from vision_sentry.vlm.ollama import OllamaClient
from vision_sentry.vlm.reasoner import VisionReasoner

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason=(
        "actuators drive Linux-only tooling (loginctl, notify-send, xdg-open) and /bin/sh "
        "scripts; elsewhere every action degrades to a single no-op result"
    ),
)

_KEY = b"e" * 32


def _jpeg() -> bytes:
    frame = np.full((320, 240, 3), 80, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok
    return buf.tobytes()


def _det() -> Detection:
    return Detection(0, "person", 0.9, 100.0, 100.0, 300.0, 300.0)


def _ring_with_frames(
    seconds: float = 6.0, fps: float = 10.0, now: float | None = None
) -> tuple[RingBuffer, float]:
    ring = RingBuffer(seconds=seconds + 2.0)
    base = now if now is not None else time.monotonic()
    n = int(seconds * fps)
    for i in range(n):
        ring.push(_jpeg(), base + i / fps)
    return ring, base + (n - 1) / fps  # newest ts


async def _wait_for(predicate: object, *, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():  # type: ignore[operator]
        if time.monotonic() >= deadline:
            raise AssertionError("condition not met before timeout")
        await asyncio.sleep(0.01)


def test_dispatch_writes_encrypted_clip_and_runs_actions(tmp_path: Path) -> None:
    async def scenario() -> None:
        ring, newest = _ring_with_frames()
        bus = StatusBus()
        encryptor = Encryptor(key=_KEY)
        actuator = Actuator(dry_run=True)  # no OS side effects in tests
        dispatcher = EventDispatcher(
            ring=ring,
            encryptor=encryptor,
            actuator=actuator,
            events_dir=tmp_path,
            clip_seconds=5.0,
            clip_fps=10.0,
            bus=bus,
        )
        await dispatcher.dispatch(newest, "person at door")

        clips = list(tmp_path.glob("*.mp4.enc"))
        assert len(clips) == 1
        blob = clips[0].read_bytes()
        plain = encryptor.decrypt(blob)
        assert b"ftyp" in plain[:32], "decrypted clip must be a real MP4"
        assert len(plain) > 500

        snap = bus.snapshot()
        assert snap.events_written == 1
        assert snap.action_failures == 0
        assert snap.last_event_path == str(clips[0])
        assert any("wrote encrypted clip" in e.message for e in bus.logs())

    asyncio.run(scenario())


def test_dispatch_dry_run_writes_nothing(tmp_path: Path) -> None:
    async def scenario() -> None:
        ring, newest = _ring_with_frames()
        bus = StatusBus()
        dispatcher = EventDispatcher(
            ring=ring,
            encryptor=Encryptor(key=_KEY),
            actuator=Actuator(dry_run=True),
            events_dir=tmp_path,
            clip_seconds=5.0,
            clip_fps=10.0,
            bus=bus,
            dry_run=True,
        )
        await dispatcher.dispatch(newest, "person at door")
        assert list(tmp_path.glob("*.mp4.enc")) == []
        snap = bus.snapshot()
        assert snap.events_written == 0
        assert snap.action_failures == 0
        assert any("dry-run" in e.message for e in bus.logs())

    asyncio.run(scenario())


def test_dispatch_empty_ring_still_runs_actions(tmp_path: Path) -> None:
    async def scenario() -> None:
        bus = StatusBus()
        dispatcher = EventDispatcher(
            ring=RingBuffer(seconds=10.0),
            encryptor=Encryptor(key=_KEY),
            actuator=Actuator(dry_run=True),
            events_dir=tmp_path,
            clip_seconds=5.0,
            clip_fps=10.0,
            bus=bus,
        )
        await dispatcher.dispatch(time.monotonic(), "x")
        assert list(tmp_path.glob("*.mp4.enc")) == []
        assert any("no frames in retention window" in e.message for e in bus.logs())
        assert bus.snapshot().events_written == 0  # nothing written, nothing counted

    asyncio.run(scenario())


def test_full_cascade_alert_writes_clip(tmp_path: Path) -> None:
    """Stage-2 verdict -> on_alert -> encrypted clip end-to-end over mock Ollama."""

    async def scenario() -> None:
        ring, newest = _ring_with_frames()
        bus = StatusBus()
        encryptor = Encryptor(key=_KEY)
        actuator = Actuator(dry_run=True)
        dispatcher = EventDispatcher(
            ring=ring,
            encryptor=encryptor,
            actuator=actuator,
            events_dir=tmp_path,
            clip_seconds=5.0,
            clip_fps=10.0,
            bus=bus,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "response": '{"suspicious": true, "confidence": 0.9, "reason": "person at door"}'
                },
            )

        client = OllamaClient(model="fake-vlm", transport=httpx.MockTransport(handler))
        cfg = VlmConfig(cooldown_s=0.0, min_suspicious_conf=0.5)
        reasoner = VisionReasoner(
            client=client,
            template="Scene: $objects. Answer JSON only.",
            config=cfg,
            bus=bus,
            extractor=KeyframeExtractor(mode="full"),
            on_alert=dispatcher.dispatch,
        )
        task = asyncio.create_task(reasoner.run())
        try:
            assert reasoner.submit(_jpeg(), newest, [_det()]) is True
            await _wait_for(lambda: bus.snapshot().events_written == 1, timeout=5.0)
            assert bus.snapshot().reasoner_alerts == 1
            clips = list(tmp_path.glob("*.mp4.enc"))
            assert len(clips) == 1
            assert b"ftyp" in encryptor.decrypt(clips[0].read_bytes())[:32]
        finally:
            reasoner.close()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_full_cascade_clean_verdict_writes_nothing(tmp_path: Path) -> None:
    async def scenario() -> None:
        ring, newest = _ring_with_frames()
        bus = StatusBus()
        dispatcher = EventDispatcher(
            ring=ring,
            encryptor=Encryptor(key=_KEY),
            actuator=Actuator(dry_run=True),
            events_dir=tmp_path,
            clip_seconds=5.0,
            clip_fps=10.0,
            bus=bus,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "response": '{"suspicious": false, "confidence": 0.2, "reason": "person walking"}'
                },
            )

        client = OllamaClient(model="fake-vlm", transport=httpx.MockTransport(handler))
        cfg = VlmConfig(cooldown_s=0.0, min_suspicious_conf=0.5)
        reasoner = VisionReasoner(
            client=client,
            template="Scene: $objects. Answer JSON only.",
            config=cfg,
            bus=bus,
            extractor=KeyframeExtractor(mode="full"),
            on_alert=dispatcher.dispatch,
        )
        task = asyncio.create_task(reasoner.run())
        try:
            assert reasoner.submit(_jpeg(), newest, [_det()]) is True
            await _wait_for(lambda: bus.snapshot().reasoner_evals == 1, timeout=5.0)
            assert bus.snapshot().reasoner_alerts == 0
            assert list(tmp_path.glob("*.mp4.enc")) == []
            assert bus.snapshot().events_written == 0
        finally:
            reasoner.close()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())
