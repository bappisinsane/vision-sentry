"""Keyframe extraction for Stage 2: focus crop or full-res frame for the VLM.

A tight crop around the flagged subjects cuts payload size and inference
context; `mode="full"` passes the original JPEG untouched. Crops are
re-encoded to JPEG in RAM only (zero disk writes).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ..state import Detection

# Crop sides below this many pixels are expanded (VLM tile encoders dislike tiny tiles).
_MIN_CROP_SIDE = 48


@dataclass(frozen=True)
class Keyframe:
    jpeg: bytes
    width: int
    height: int
    box: tuple[int, int, int, int] | None  # crop region in source pixels (x1, y1, x2, y2)


def union_box(
    detections: Sequence[Detection],
    img_w: int,
    img_h: int,
    margin: float,
) -> tuple[int, int, int, int] | None:
    """Bounding box of all target detections, inflated by `margin` per side."""
    if not detections:
        return None
    x1 = min(d.x1 for d in detections)
    y1 = min(d.y1 for d in detections)
    x2 = max(d.x2 for d in detections)
    y2 = max(d.y2 for d in detections)
    w = max(x2 - x1, 1.0)
    h = max(y2 - y1, 1.0)
    pad_x = w * margin
    pad_y = h * margin
    out_x1 = int(max(0.0, x1 - pad_x))
    out_y1 = int(max(0.0, y1 - pad_y))
    out_x2 = int(min(img_w, x2 + pad_x))
    out_y2 = int(min(img_h, y2 + pad_y))
    if out_x2 - out_x1 < _MIN_CROP_SIDE:
        cx = (out_x1 + out_x2) / 2.0
        half = _MIN_CROP_SIDE / 2.0
        out_x1 = int(max(0.0, cx - half))
        out_x2 = int(min(img_w, cx + half))
        if out_x2 - out_x1 < _MIN_CROP_SIDE:  # frame narrower than min side
            out_x1, out_x2 = 0, img_w
    if out_y2 - out_y1 < _MIN_CROP_SIDE:
        cy = (out_y1 + out_y2) / 2.0
        half = _MIN_CROP_SIDE / 2.0
        out_y1 = int(max(0.0, cy - half))
        out_y2 = int(min(img_h, cy + half))
        if out_y2 - out_y1 < _MIN_CROP_SIDE:
            out_y1, out_y2 = 0, img_h
    return out_x1, out_y1, out_x2, out_y2


class KeyframeExtractor:
    def __init__(self, mode: str = "crop", margin: float = 0.25, jpeg_quality: int = 85) -> None:
        if mode not in ("crop", "full"):
            raise ValueError(f"keyframe mode must be 'crop' or 'full', got {mode!r}")
        if not 0.0 <= margin <= 1.0:
            raise ValueError(f"crop margin must be 0..1, got {margin}")
        self._mode = mode
        self._margin = margin
        self._jpeg_quality = jpeg_quality

    def extract(self, jpeg: bytes, detections: Sequence[Detection]) -> Keyframe:
        """Decode once; crop mode encodes the focus region, full mode passes bytes."""
        if self._mode == "full":
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("cannot decode keyframe jpeg")
            h, w = frame.shape[:2]
            return Keyframe(jpeg, w, h, None)
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("cannot decode keyframe jpeg")
        h, w = frame.shape[:2]
        box = union_box(detections, w, h, self._margin)
        if box is None:
            return Keyframe(jpeg, w, h, None)  # no detections: full frame passthrough
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, self._jpeg_quality])
        if not ok:
            raise ValueError("cannot encode keyframe crop")
        return Keyframe(buf.tobytes(), x2 - x1, y2 - y1, box)
