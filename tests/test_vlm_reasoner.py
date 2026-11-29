"""Stage-2 reasoner: strict JSON parsing, cooldown gate, scene/prompt rendering,
keyframe crops, and an end-to-end worker run over a mocked Ollama transport."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from vision_sentry.config import VlmConfig
from vision_sentry.state import Detection, StatusBus
from vision_sentry.vlm.keyframe import KeyframeExtractor, union_box
from vision_sentry.vlm.ollama import OllamaClient
from vision_sentry.vlm.prompt import describe_scene, load_prompt_template, render_security_prompt
from vision_sentry.vlm.reasoner import (
    CooldownGate,
    Verdict,
    VerdictError,
    VisionReasoner,
    is_alert,
    parse_verdict,
)

_TEMPLATE = "Scene: $objects. Answer JSON only."


def _det(
    x1: float = 100.0,
    y1: float = 100.0,
    x2: float = 300.0,
    y2: float = 300.0,
    conf: float = 0.9,
    class_name: str = "person",
    class_id: int = 0,
) -> Detection:
    return Detection(class_id, class_name, conf, x1, y1, x2, y2)


def _make_jpeg(width: int = 640, height: int = 480) -> bytes:
    frame = np.full((height, width, 3), 64, dtype=np.uint8)
    cv2.rectangle(frame, (200, 100), (440, 380), (255, 255, 255), -1)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok
    return buf.tobytes()


# ---- parse_verdict ----


def test_parse_verdict_plain_json() -> None:
    suspicious, conf, reason = parse_verdict(
        '{"suspicious": true, "confidence": 0.9, "reason": "door"}'
    )
    assert suspicious is True
    assert conf == 0.9
    assert reason == "door"


def test_parse_verdict_strips_fences_and_prose() -> None:
    text = 'Sure! Here you go:\n```json\n{"suspicious": false, "confidence": 0.2, "reason": "walking"}\n```\n'
    suspicious, conf, reason = parse_verdict(text)
    assert suspicious is False
    assert conf == 0.2
    assert reason == "walking"


def test_parse_verdict_accepts_numeric_string_confidence() -> None:
    suspicious, conf, _ = parse_verdict('{"suspicious": true, "confidence": "0.75", "reason": "x"}')
    assert suspicious is True
    assert conf == pytest.approx(0.75)


def test_parse_verdict_rejects_non_bool_suspicious() -> None:
    with pytest.raises(VerdictError, match="suspicious"):
        parse_verdict('{"suspicious": "yes", "confidence": 0.9, "reason": "x"}')


def test_parse_verdict_rejects_missing_confidence() -> None:
    with pytest.raises(VerdictError, match="confidence"):
        parse_verdict('{"suspicious": true, "reason": "x"}')


def test_parse_verdict_rejects_out_of_range_confidence() -> None:
    with pytest.raises(VerdictError, match="out of range"):
        parse_verdict('{"suspicious": true, "confidence": 1.7, "reason": "x"}')


def test_parse_verdict_rejects_missing_reason() -> None:
    with pytest.raises(VerdictError, match="reason"):
        parse_verdict('{"suspicious": false, "confidence": 0.1}')


def test_parse_verdict_rejects_no_json() -> None:
    with pytest.raises(VerdictError, match="no JSON object"):
        parse_verdict("the scene is calm")


def test_parse_verdict_rejects_invalid_json() -> None:
    with pytest.raises(VerdictError, match="not valid JSON"):
        parse_verdict('{"suspicious": tru}')


# ---- is_alert ----


def test_is_alert_threshold() -> None:
    base = {"model": "m", "latency_ms": 1.0}
    assert is_alert(Verdict(True, 0.5, "r", **base), 0.5) is True  # type: ignore[arg-type]
    assert is_alert(Verdict(True, 0.49, "r", **base), 0.5) is False  # type: ignore[arg-type]
    assert is_alert(Verdict(False, 0.99, "r", **base), 0.5) is False  # type: ignore[arg-type]


# ---- CooldownGate ----


def test_cooldown_gate_sequence() -> None:
    gate = CooldownGate(cooldown_s=10.0)
    assert gate.try_acquire(100.0) is True  # first eval allowed
    assert gate.inflight is True
    assert gate.try_acquire(100.1) is False  # in flight: suppressed
    gate.release(100.5)
    assert gate.inflight is False
    assert gate.try_acquire(105.0) is False  # inside cooldown window
    assert gate.try_acquire(110.5) is True  # cooldown elapsed
    gate.release(110.5)


def test_cooldown_gate_zero_cooldown() -> None:
    gate = CooldownGate(cooldown_s=0.0)
    assert gate.try_acquire(1.0) is True
    gate.release(1.0)
    assert gate.try_acquire(1.0) is True


def test_cooldown_gate_rejects_negative() -> None:
    with pytest.raises(ValueError, match="cooldown"):
        CooldownGate(cooldown_s=-1.0)


# ---- scene + prompt rendering ----


def test_describe_scene_single_class() -> None:
    dets = [_det(conf=0.9), _det(x1=400.0, y1=50.0, x2=500.0, y2=250.0, conf=0.55)]
    text = describe_scene(dets, 640, 480)
    assert "2 person(s)" in text
    assert "conf 0.55-0.90" in text
    assert "% of frame" in text


def test_describe_scene_empty() -> None:
    assert describe_scene([], 640, 480) == "no target objects"


def test_describe_scene_multiple_classes() -> None:
    dets = [
        _det(class_name="person"),
        _det(class_id=2, class_name="car", x1=0.0, y1=0.0, x2=200.0, y2=100.0),
    ]
    text = describe_scene(dets, 640, 480)
    assert "person(s)" in text and "car(s)" in text


def test_render_substitutes_only_placeholder() -> None:
    template = '{"suspicious": true, "note": "$objects"}'
    assert (
        render_security_prompt(template, scene="1 person")
        == '{"suspicious": true, "note": "1 person"}'
    )


def test_render_unknown_placeholder_errors() -> None:
    with pytest.raises(KeyError):
        render_security_prompt("$bogus $objects", scene="x")


# ---- template loading ----


def test_load_prompt_template_repo_or_bundled() -> None:
    text = load_prompt_template()
    assert "$objects" in text
    assert "suspicious" in text
    assert "confidence" in text


def test_load_prompt_template_explicit(tmp_path: Path) -> None:
    custom = tmp_path / "custom.tmpl"
    custom.write_text("custom $objects", encoding="utf-8")
    assert load_prompt_template(custom) == "custom $objects"


def test_load_prompt_template_missing_explicit(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_prompt_template(tmp_path / "nope.tmpl")


# ---- keyframe extractor ----


def test_union_box_margin() -> None:
    box = union_box([_det(x1=100.0, y1=100.0, x2=300.0, y2=300.0)], 640, 480, 0.25)
    assert box == (50, 50, 350, 350)


def test_union_box_min_side_expansion() -> None:
    box = union_box([_det(x1=300.0, y1=200.0, x2=304.0, y2=204.0)], 640, 480, 0.0)
    assert box is not None
    assert box[2] - box[0] == 48
    assert box[3] - box[1] == 48


def test_union_box_clamps_to_frame() -> None:
    box = union_box([_det(x1=0.0, y1=0.0, x2=40.0, y2=40.0)], 320, 240, 0.5)
    assert box == (0, 0, 60, 60)


def test_union_box_empty() -> None:
    assert union_box([], 640, 480, 0.25) is None


def test_keyframe_crop_geometry() -> None:
    jpeg = _make_jpeg()
    dets = [_det()]
    kf = KeyframeExtractor(mode="crop", margin=0.25).extract(jpeg, dets)
    assert kf.box == (50, 50, 350, 350)
    assert kf.width == 300
    assert kf.height == 300
    assert kf.jpeg != jpeg
    decoded = cv2.imdecode(np.frombuffer(kf.jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (300, 300, 3)


def test_keyframe_full_passthrough() -> None:
    jpeg = _make_jpeg()
    kf = KeyframeExtractor(mode="full").extract(jpeg, [_det()])
    assert kf.box is None
    assert kf.width == 640
    assert kf.height == 480
    assert kf.jpeg == jpeg


def test_keyframe_crop_empty_detections_falls_back_to_full() -> None:
    jpeg = _make_jpeg()
    kf = KeyframeExtractor(mode="crop").extract(jpeg, [])
    assert kf.box is None
    assert kf.jpeg == jpeg


def test_keyframe_rejects_bad_mode() -> None:
    with pytest.raises(ValueError, match="mode"):
        KeyframeExtractor(mode="zoom")


def test_keyframe_rejects_bad_margin() -> None:
    with pytest.raises(ValueError, match="margin"):
        KeyframeExtractor(margin=1.5)


# ---- worker end-to-end over mocked transport ----


def test_worker_alert_flow_and_cascade_suppression() -> None:
    async def scenario() -> None:
        bus = StatusBus()
        calls: list[dict[str, object]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            calls.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "response": '{"suspicious": true, "confidence": 0.9, "reason": "person at door"}'
                },
            )

        client = OllamaClient(model="fake-vlm", transport=httpx.MockTransport(handler))
        cfg = VlmConfig(cooldown_s=0.3, min_suspicious_conf=0.5)
        reasoner = VisionReasoner(
            client=client,
            template=_TEMPLATE,
            config=cfg,
            bus=bus,
            extractor=KeyframeExtractor(mode="full"),
        )
        task = asyncio.create_task(reasoner.run())
        jpeg = _make_jpeg()
        try:
            # first detection accepted; a second hit while in flight is suppressed
            assert reasoner.submit(jpeg, time.monotonic(), [_det()]) is True
            assert reasoner.submit(jpeg, time.monotonic(), [_det()]) is False
            await _wait_for(lambda: bus.snapshot().reasoner_evals == 1, timeout=3.0)

            snap = bus.snapshot()
            assert snap.reasoner_evals == 1
            assert snap.reasoner_alerts == 1
            assert snap.last_verdict_suspicious is True
            assert snap.last_reason == "person at door"
            assert any(e.level == "ALERT" for e in bus.logs())
            assert len(calls) == 1
            # crop/full mode sends one image with the keyframe
            assert len(calls[0]["images"]) == 1

            # cooldown still active right after the eval: submission refused
            assert reasoner.submit(jpeg, time.monotonic(), [_det()]) is False
            await asyncio.sleep(0.4)
            assert reasoner.submit(jpeg, time.monotonic(), [_det()]) is True
            await _wait_for(lambda: bus.snapshot().reasoner_evals == 2, timeout=3.0)
            assert bus.snapshot().reasoner_alerts == 2
            assert len(calls) == 2
        finally:
            reasoner.close()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_worker_clean_verdict_no_alert() -> None:
    async def scenario() -> None:
        bus = StatusBus()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "response": '{"suspicious": false, "confidence": 0.9, "reason": "person walking"}'
                },
            )

        client = OllamaClient(model="fake-vlm", transport=httpx.MockTransport(handler))
        cfg = VlmConfig(cooldown_s=0.0, min_suspicious_conf=0.5)
        reasoner = VisionReasoner(client=client, template=_TEMPLATE, config=cfg, bus=bus)
        task = asyncio.create_task(reasoner.run())
        try:
            assert reasoner.submit(_make_jpeg(), time.monotonic(), [_det()]) is True
            await _wait_for(lambda: bus.snapshot().reasoner_evals == 1, timeout=3.0)
            snap = bus.snapshot()
            assert snap.reasoner_alerts == 0
            assert snap.last_verdict_suspicious is False
            assert any(e.level == "CLEAN" for e in bus.logs())
        finally:
            reasoner.close()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


def test_worker_survives_server_error() -> None:
    async def scenario() -> None:
        bus = StatusBus()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="ollama busy")

        client = OllamaClient(model="fake-vlm", transport=httpx.MockTransport(handler))
        cfg = VlmConfig(cooldown_s=0.0)
        reasoner = VisionReasoner(client=client, template=_TEMPLATE, config=cfg, bus=bus)
        task = asyncio.create_task(reasoner.run())
        try:
            assert reasoner.submit(_make_jpeg(), time.monotonic(), [_det()]) is True
            await _wait_for(lambda: any(e.level == "ERROR" for e in bus.logs()), timeout=3.0)
            # worker still alive: a later call is processed, gate released
            assert reasoner.submit(_make_jpeg(), time.monotonic(), [_det()]) is True
            await _wait_for(lambda: len(bus.logs()) >= 2, timeout=3.0)
        finally:
            reasoner.close()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())


async def _wait_for(predicate: object, *, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():  # type: ignore[operator]
        if time.monotonic() >= deadline:
            raise AssertionError("condition not met before timeout")
        await asyncio.sleep(0.01)
