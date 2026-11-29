"""Loopback-only async client for the local Ollama HTTP API.

Privacy rule (RULES.md): the client refuses any non-loopback host at
construction time (assert_loopback), so the daemon can never egress to a
remote LLM endpoint. The URL scheme is always http (Ollama is a local server).
"""

from __future__ import annotations

import base64
import time
from collections.abc import Sequence
from dataclasses import dataclass

import httpx

from ..config import assert_loopback

_VISION_KEYWORDS = ("vision", "llava", "qwen2.5-vl", "minicpm", "moondream")


class OllamaError(RuntimeError):
    """Server refused or was unreachable; message is user-actionable."""


@dataclass(frozen=True)
class GenerationResult:
    text: str
    latency_ms: float


class OllamaClient:
    """Thin wrapper over POST /api/generate (non-streaming). Thread-free: one
    AsyncClient, call from the asyncio event loop only."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 11434,
        model: str = "llama3.2-vision",
        num_ctx: int = 2048,
        temperature: float = 0.0,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        assert_loopback(host, "ollama")
        if not 1 <= port <= 65535:
            raise ValueError(f"ollama port must be 1..65535, got {port}")
        if not model.strip():
            raise ValueError("ollama model tag must not be empty")
        self._model = model
        self._num_ctx = num_ctx
        self._temperature = temperature
        self._http = httpx.AsyncClient(
            base_url=f"http://{host}:{port}",
            timeout=timeout_s,
            transport=transport,
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return str(self._http.base_url)

    async def generate(self, prompt: str, images: Sequence[bytes] = ()) -> GenerationResult:
        """POST /api/generate with base64-encoded keyframes, stream off.

        `num_ctx` caps the context window (RULES.md: 2048, avoid GPU OOM) and
        `temperature` is pinned low for deterministic JSON output.
        """
        payload: dict[str, object] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": self._num_ctx, "temperature": self._temperature},
        }
        if images:
            payload["images"] = [base64.b64encode(img).decode("ascii") for img in images]

        t0 = time.perf_counter()
        try:
            resp = await self._http.post("/api/generate", json=payload)
        except httpx.RequestError as exc:
            raise OllamaError(f"ollama unreachable at {self.base_url}: {exc}") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code >= 400:
            detail = _error_detail(resp)
            raise OllamaError(f"ollama HTTP {resp.status_code}: {detail or 'request refused'}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise OllamaError("ollama returned a non-JSON response") from exc
        text = data.get("response", "") if isinstance(data, dict) else ""
        return GenerationResult(text=text or "", latency_ms=latency_ms)

    async def aclose(self) -> None:
        await self._http.aclose()


def _error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
    except ValueError:
        return resp.text.strip()[:200]
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, str):
            return error
    return ""


def check_ollama(
    host: str = "127.0.0.1",
    port: int = 11434,
    timeout_s: float = 2.0,
    transport: httpx.BaseTransport | None = None,
) -> tuple[bool, str]:
    """Sync reachability probe (doctor). Returns (reachable, human detail)."""
    assert_loopback(host, "ollama")
    try:
        with httpx.Client(
            base_url=f"http://{host}:{port}", timeout=timeout_s, transport=transport
        ) as client:
            resp = client.get("/api/tags")
            if resp.status_code != 200:
                return False, f"HTTP {resp.status_code}"
            data = resp.json()
            names = [str(m.get("name", "")) for m in data.get("models", []) if isinstance(m, dict)]
            vision = sorted({n for n in names if any(k in n.lower() for k in _VISION_KEYWORDS)})
            detail = f"{len(names)} models pulled"
            if vision:
                detail += f", vision: {', '.join(vision[:4])}"
            elif names:
                detail += ", no vision model pulled"
            return True, detail
    except httpx.RequestError as exc:
        return False, f"{type(exc).__name__}: {exc}"
