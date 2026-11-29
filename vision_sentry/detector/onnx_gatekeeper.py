"""Stage 1 gatekeeper: ONNX YOLOv8 object detection.

VRAM guardrail (RULES.md: <500MB): CUDA/ROCm execution providers run with a
450MB gpu_mem_limit; CPU provider uses zero VRAM. Inference is a plain sync
call; the pipeline runs it in a ThreadPoolExecutor so the event loop never
blocks (RULES.md: non-blocking I/O).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from ..state import Detection

COCO_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)

_GPU_MEM_LIMIT_BYTES = 450 * 1024 * 1024
_PROVIDER_ORDER: dict[str, tuple[str, ...]] = {
    "auto": ("CUDAExecutionProvider", "ROCmExecutionProvider", "CPUExecutionProvider"),
    "cuda": ("CUDAExecutionProvider", "CPUExecutionProvider"),
    "rocm": ("ROCmExecutionProvider", "CPUExecutionProvider"),
    "cpu": ("CPUExecutionProvider",),
}


@dataclass(frozen=True)
class GatekeeperResult:
    detections: tuple[Detection, ...]
    latency_ms: float


def select_providers(requested: str) -> list[str]:
    """Execution providers actually available for the request, best first."""
    if requested not in _PROVIDER_ORDER:
        raise ValueError(f"unknown provider {requested!r}; use one of {sorted(_PROVIDER_ORDER)}")
    available = set(ort.get_available_providers())
    selected = [p for p in _PROVIDER_ORDER[requested] if p in available]
    if not selected:
        raise RuntimeError(
            f"no execution provider available for {requested!r}: have {sorted(available)}"
        )
    return selected


def preprocess(img: np.ndarray, input_size: int) -> tuple[np.ndarray, float, float, float]:
    """Letterbox to input_size. Returns (NCHW float32 blob, scale, pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale = min(input_size / w, input_size / h)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
    pad_x = (input_size - new_w) // 2
    pad_y = (input_size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return blob[np.newaxis, ...], float(scale), float(pad_x), float(pad_y)


def postprocess(
    raw: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
    target_classes: set[int],
    scale: float,
    pad_x: float,
    pad_y: float,
    img_w: int,
    img_h: int,
) -> list[Detection]:
    """YOLOv8 output [1, 4+nc, N] -> detections in original image space (xyxy)."""
    pred = raw[0].T  # (N, 4+nc): cx, cy, w, h, class scores
    candidates: list[Detection] = []
    for cls in target_classes:
        scores = pred[:, 4 + cls]
        mask = scores >= conf_threshold
        if not bool(mask.any()):
            continue
        rows = pred[mask]
        confs = rows[:, 4 + cls]
        x1 = (rows[:, 0] - rows[:, 2] / 2.0 - pad_x) / scale
        y1 = (rows[:, 1] - rows[:, 3] / 2.0 - pad_y) / scale
        x2 = (rows[:, 0] + rows[:, 2] / 2.0 - pad_x) / scale
        y2 = (rows[:, 1] + rows[:, 3] / 2.0 - pad_y) / scale
        for i in range(len(rows)):
            candidates.append(
                Detection(
                    class_id=cls,
                    class_name=COCO_CLASSES[cls],
                    confidence=float(confs[i]),
                    x1=float(min(max(x1[i], 0.0), img_w)),
                    y1=float(min(max(y1[i], 0.0), img_h)),
                    x2=float(min(max(x2[i], 0.0), img_w)),
                    y2=float(min(max(y2[i], 0.0), img_h)),
                )
            )
    if not candidates:
        return []
    boxes = [[d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1] for d in candidates]
    scores = [d.confidence for d in candidates]
    keep = cv2.dnn.NMSBoxes(boxes, scores, conf_threshold, iou_threshold)
    if keep is None or len(keep) == 0:
        return []
    keep_flat = [int(i) for i in np.asarray(keep).reshape(-1)]
    return [candidates[i] for i in keep_flat]


class ONNXGatekeeper:
    def __init__(
        self,
        model_path: Path,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        provider: str = "auto",
        target_classes: tuple[int, ...] = (0,),
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"onnx model not found: {model_path} (run: python scripts/fetch_model.py)"
            )
        for cls in target_classes:
            if not 0 <= cls < len(COCO_CLASSES):
                raise ValueError(f"target class {cls} out of COCO range 0..{len(COCO_CLASSES) - 1}")
        self._conf_threshold = conf_threshold
        self._iou_threshold = iou_threshold
        self._input_size = input_size
        self._target_classes = set(target_classes)
        self.providers = select_providers(provider)
        options = ort.SessionOptions()
        provider_options: list[dict[str, str]] = []
        for ep in self.providers:
            if ep in ("CUDAExecutionProvider", "ROCmExecutionProvider"):
                provider_options.append({"gpu_mem_limit": str(_GPU_MEM_LIMIT_BYTES)})
            else:
                provider_options.append({})
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=self.providers,
            provider_options=provider_options,
        )
        self._input_name = self._session.get_inputs()[0].name
        self._warmup()

    def _warmup(self) -> None:
        blob = np.zeros((1, 3, self._input_size, self._input_size), dtype=np.float32)
        self._session.run(None, {self._input_name: blob})

    def infer_jpeg(self, jpeg: bytes) -> GatekeeperResult:
        """Decode, preprocess, infer, postprocess. Call from an executor thread."""
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cannot decode jpeg frame")
        h, w = img.shape[:2]
        blob, scale, pad_x, pad_y = preprocess(img, self._input_size)
        t0 = time.perf_counter()
        raw = self._session.run(None, {self._input_name: blob})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        detections = postprocess(
            raw,
            self._conf_threshold,
            self._iou_threshold,
            self._target_classes,
            scale,
            pad_x,
            pad_y,
            w,
            h,
        )
        return GatekeeperResult(tuple(detections), latency_ms)
