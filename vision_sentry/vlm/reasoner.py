"""Stage 2 VLM reasoner: cooldown-gated evaluation worker over local Ollama.

Cascade contract (ARCHITECTURE.md): the Stage-1 gatekeeper fires only when a
target is present; this worker is then invoked at most once every
`cooldown_s` (RULES.md: VLM on demand, ~10-15 s gap under sustained motion).
Evaluation runs on its own asyncio task fed by a queue, so slow VLM inference
never blocks frame sampling or gatekeeper throughput.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from ..config import VlmConfig
from ..state import Detection, StatusBus
from .keyframe import KeyframeExtractor
from .ollama import OllamaClient
from .prompt import describe_scene, render_security_prompt


class VerdictError(ValueError):
    """VLM output did not match the strict JSON schema."""


@dataclass(frozen=True)
class Verdict:
    suspicious: bool
    confidence: float
    reason: str
    model: str
    latency_ms: float


@dataclass(frozen=True)
class EvalRequest:
    ts: float  # monotonic capture ts of the flagged frame
    jpeg: bytes
    detections: tuple[Detection, ...]


class CooldownGate:
    """Suppresses work while an eval is in flight and for cooldown_s after the
    last completion. Event-loop-thread only (no lock needed): submit() runs in
    the pipeline coroutine, release() in the worker coroutine."""

    def __init__(self, cooldown_s: float) -> None:
        if cooldown_s < 0.0:
            raise ValueError(f"cooldown must be >= 0, got {cooldown_s}")
        self._cooldown_s = cooldown_s
        self._inflight = False
        self._last_eval_ts: float | None = None

    def try_acquire(self, now: float) -> bool:
        if self._inflight:
            return False
        if self._last_eval_ts is not None and now - self._last_eval_ts < self._cooldown_s:
            return False
        self._inflight = True
        return True

    def release(self, now: float) -> None:
        self._inflight = False
        self._last_eval_ts = now

    @property
    def inflight(self) -> bool:
        return self._inflight


def parse_verdict(text: str) -> tuple[bool, float, str]:
    """Strict-parse VLM text into (suspicious, confidence, reason).

    Tolerates markdown fences and surrounding prose; the JSON object itself
    must match the schema from prompts/security_eval.tmpl.
    """
    cleaned = text.strip()
    lines = cleaned.splitlines()
    if lines and lines[0].strip().startswith("```"):
        cleaned = "\n".join(lines[1:]).strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[: -len("```")].strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise VerdictError(f"no JSON object in VLM response: {text[:200]!r}")
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise VerdictError(f"VLM response is not valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise VerdictError(f"VLM JSON is not an object: {type(obj).__name__}")

    suspicious = obj.get("suspicious")
    if not isinstance(suspicious, bool):
        raise VerdictError(f"VLM 'suspicious' must be a boolean, got {suspicious!r}")
    confidence = _coerce_confidence(obj.get("confidence"))
    reason = obj.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise VerdictError(f"VLM 'reason' must be a non-empty string, got {reason!r}")
    return suspicious, confidence, reason.strip()


def _coerce_confidence(value: object) -> float:
    if isinstance(value, bool) or value is None:
        raise VerdictError(f"VLM 'confidence' must be a number, got {value!r}")
    if isinstance(value, (int, float)):
        confidence = float(value)
    elif isinstance(value, str):
        try:
            confidence = float(value.strip())
        except ValueError as exc:
            raise VerdictError(f"VLM 'confidence' is not numeric: {value!r}") from exc
    else:
        raise VerdictError(f"VLM 'confidence' must be a number, got {value!r}")
    if not 0.0 <= confidence <= 1.0:
        raise VerdictError(f"VLM 'confidence' out of range 0..1: {confidence}")
    return confidence


def is_alert(verdict: Verdict, min_confidence: float) -> bool:
    """Confirmed suspicious: model says so AND is confident enough."""
    return verdict.suspicious and verdict.confidence >= min_confidence


class VisionReasoner:
    """Owns the cooldown gate, eval queue and worker task. The pipeline calls
    `submit()` (non-blocking) on gatekeeper hits; `run()` consumes requests
    and performs the VLM round-trip without stalling the sampler."""

    def __init__(
        self,
        client: OllamaClient,
        template: str,
        config: VlmConfig,
        bus: StatusBus,
        extractor: KeyframeExtractor | None = None,
        on_alert: Callable[[float, str], Awaitable[None]] | None = None,
    ) -> None:
        self._client = client
        self._template = template
        self._cfg = config
        self._bus = bus
        self._extractor = extractor or KeyframeExtractor(
            mode=config.keyframe_mode, margin=config.crop_margin
        )
        self._gate = CooldownGate(config.cooldown_s)
        self._queue: asyncio.Queue[EvalRequest | None] = asyncio.Queue()
        self._on_alert = on_alert

    # ---- pipeline side ----

    def submit(self, jpeg: bytes, ts: float, detections: Sequence[Detection]) -> bool:
        """Queue one evaluation if cooldown/inflight allows. Never blocks."""
        if not self._gate.try_acquire(ts):
            return False
        self._queue.put_nowait(EvalRequest(ts, jpeg, tuple(detections)))
        return True

    def close(self) -> None:
        """Signal the worker to exit after draining queued work."""
        self._queue.put_nowait(None)

    @property
    def inflight(self) -> bool:
        return self._gate.inflight

    @property
    def model(self) -> str:
        return self._client.model

    # ---- worker side ----

    async def run(self) -> None:
        while True:
            request = await self._queue.get()
            if request is None:
                return
            try:
                await self._evaluate(request)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - worker must survive any failure
                self._bus.log("ERROR", f"vlm: {exc!r}")
            finally:
                self._gate.release(time.monotonic())

    async def _evaluate(self, request: EvalRequest) -> None:
        cfg = self._cfg
        keyframe = self._extractor.extract(request.jpeg, request.detections)
        scene = describe_scene(request.detections, keyframe.width, keyframe.height)
        prompt = render_security_prompt(self._template, scene=scene)
        generation = await self._client.generate(prompt, images=[keyframe.jpeg])
        suspicious, confidence, reason = parse_verdict(generation.text)
        verdict = Verdict(
            suspicious=suspicious,
            confidence=confidence,
            reason=reason,
            model=self._client.model,
            latency_ms=generation.latency_ms,
        )
        alert = is_alert(verdict, cfg.min_suspicious_conf)
        self._bus.record_reasoner(
            latency_ms=generation.latency_ms,
            suspicious=verdict.suspicious,
            reason=verdict.reason,
            alerted=alert,
        )
        level = "ALERT" if alert else "CLEAN"
        verdict_line = "suspicious" if alert else "clean"
        self._bus.log(
            level, f"vlm[{self._client.model}]: {verdict_line} conf={confidence:.2f} - {reason}"
        )
        if alert and self._on_alert is not None:
            try:  # stage-3 cascade: flush + encrypt clip, run OS actions
                await self._on_alert(request.ts, verdict.reason)
            except Exception as exc:  # noqa: BLE001 - actions must never kill the worker
                self._bus.log("ERROR", f"actions: {exc!r}")
