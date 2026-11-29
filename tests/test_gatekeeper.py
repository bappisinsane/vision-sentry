"""ONNXGatekeeper: preprocess/postprocess geometry, filtering, NMS, providers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vision_sentry.detector.onnx_gatekeeper import (
    ONNXGatekeeper,
    postprocess,
    preprocess,
    select_providers,
)

MODEL = Path("models/yolov8n.onnx")


def _yolo_output() -> np.ndarray:
    """Empty YOLOv8 output [1, 84, 8400]."""
    return np.zeros((1, 84, 8400), dtype=np.float32)


def _place_box(
    raw: np.ndarray, idx: int, cx: float, cy: float, w: float, h: float, cls: int, conf: float
) -> None:
    raw[0, 0, idx] = cx
    raw[0, 1, idx] = cy
    raw[0, 2, idx] = w
    raw[0, 3, idx] = h
    raw[0, 4 + cls, idx] = conf


def test_preprocess_letterbox() -> None:
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    blob, scale, pad_x, pad_y = preprocess(img, 640)
    assert blob.shape == (1, 3, 640, 640)
    assert blob.dtype == np.float32
    assert blob.max() <= 1.0
    assert scale == pytest.approx(640 / 1920)
    assert pad_x == 0
    assert pad_y == 140  # (640 - 360) // 2


def test_postprocess_single_detection() -> None:
    raw = _yolo_output()
    _place_box(raw, 0, 320, 320, 100, 200, 0, 0.9)
    dets = postprocess(raw, 0.35, 0.45, {0}, 1.0, 0.0, 0.0, 640, 640)
    assert len(dets) == 1
    d = dets[0]
    assert d.class_id == 0
    assert d.class_name == "person"
    assert d.confidence == pytest.approx(0.9)
    assert (d.x1, d.y1, d.x2, d.y2) == pytest.approx((270.0, 220.0, 370.0, 420.0))


def test_postprocess_conf_filter() -> None:
    raw = _yolo_output()
    _place_box(raw, 0, 320, 320, 100, 200, 0, 0.9)
    _place_box(raw, 1, 100, 100, 50, 80, 0, 0.1)
    dets = postprocess(raw, 0.35, 0.45, {0}, 1.0, 0.0, 0.0, 640, 640)
    assert len(dets) == 1
    assert dets[0].confidence == pytest.approx(0.9)


def test_postprocess_class_filter() -> None:
    raw = _yolo_output()
    _place_box(raw, 0, 320, 320, 100, 200, 0, 0.9)
    _place_box(raw, 1, 100, 100, 50, 80, 1, 0.9)  # bicycle, not targeted
    dets = postprocess(raw, 0.35, 0.45, {0}, 1.0, 0.0, 0.0, 640, 640)
    assert len(dets) == 1
    assert dets[0].class_id == 0


def test_postprocess_nms_dedup() -> None:
    raw = _yolo_output()
    _place_box(raw, 0, 320, 320, 100, 200, 0, 0.9)
    _place_box(raw, 1, 330, 330, 110, 190, 0, 0.85)  # heavy IoU overlap
    _place_box(raw, 2, 80, 80, 60, 60, 0, 0.8)  # far away
    dets = postprocess(raw, 0.35, 0.45, {0}, 1.0, 0.0, 0.0, 640, 640)
    assert len(dets) == 2
    confs = sorted(d.confidence for d in dets)
    assert confs == pytest.approx([0.8, 0.9])


def test_postprocess_clips_to_image() -> None:
    raw = _yolo_output()
    _place_box(raw, 0, 630, 630, 100, 100, 0, 0.9)
    dets = postprocess(raw, 0.35, 0.45, {0}, 1.0, 0.0, 0.0, 640, 640)
    assert len(dets) == 1
    assert dets[0].x2 == 640.0
    assert dets[0].y2 == 640.0


def test_postprocess_empty() -> None:
    raw = _yolo_output()
    dets = postprocess(raw, 0.35, 0.45, {0}, 1.0, 0.0, 0.0, 640, 640)
    assert dets == []


def test_select_providers_cpu() -> None:
    assert select_providers("cpu") == ["CPUExecutionProvider"]


def test_select_providers_invalid() -> None:
    with pytest.raises(ValueError):
        select_providers("tpu")


@pytest.mark.skipif(not MODEL.exists(), reason="models/yolov8n.onnx not fetched")
def test_infer_jpeg_integration() -> None:
    gatekeeper = ONNXGatekeeper(MODEL, provider="cpu")
    assert "CPUExecutionProvider" in gatekeeper.providers

    frame = np.full((480, 640, 3), 12, dtype=np.uint8)
    cv2.rectangle(frame, (200, 100), (440, 380), (255, 255, 255), -1)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok

    result = gatekeeper.infer_jpeg(buf.tobytes())
    assert result.latency_ms >= 0.0
    assert isinstance(result.detections, tuple)
    for d in result.detections:
        assert 0.0 <= d.x1 <= d.x2 <= 640.0
        assert 0.0 <= d.y1 <= d.y2 <= 480.0


def test_gatekeeper_missing_model() -> None:
    with pytest.raises(FileNotFoundError):
        ONNXGatekeeper(Path("models/does-not-exist.onnx"))
