"""OllamaClient: request payload, response parsing, error mapping, loopback guard.

Uses httpx.MockTransport — no real server or network needed.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
import pytest

from vision_sentry.vlm.ollama import OllamaClient, OllamaError, check_ollama

Handler = Callable[[httpx.Request], httpx.Response]
T = TypeVar("T")


def _run(coro: Awaitable[T]) -> T:
    return asyncio.run(coro)


def _client(handler: Handler, *, model: str = "llama3.2-vision") -> OllamaClient:
    return OllamaClient(model=model, transport=httpx.MockTransport(handler))


def test_generate_payload_and_parse() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert str(request.url.path) == "/api/generate"
        return httpx.Response(200, json={"model": "llama3.2-vision", "response": '{"ok": 1}'})

    client = _client(handler)
    result = _run(client.generate("look at this", images=[b"\x00\x01frame"]))
    assert result.text == '{"ok": 1}'
    assert result.latency_ms >= 0.0

    payload = seen[0]
    assert payload["model"] == "llama3.2-vision"
    assert payload["prompt"] == "look at this"
    assert payload["stream"] is False
    options = payload["options"]
    assert options == {"num_ctx": 2048, "temperature": 0.0}
    images = payload["images"]
    assert isinstance(images, list)
    assert base64.b64decode(images[0]) == b"\x00\x01frame"


def test_generate_without_images() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert "images" not in payload
        return httpx.Response(200, json={"response": "ok"})

    client = _client(handler)
    assert _run(client.generate("plain prompt")).text == "ok"


def test_generate_http_error_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'nope' not found, try pulling it first"})

    client = _client(handler, model="nope")
    with pytest.raises(OllamaError, match="model 'nope' not found"):
        _run(client.generate("hi"))


def test_generate_http_error_with_non_json_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server blew up")

    client = _client(handler)
    with pytest.raises(OllamaError, match="server blew up"):
        _run(client.generate("hi"))


def test_generate_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = _client(handler)
    with pytest.raises(OllamaError, match="unreachable"):
        _run(client.generate("hi"))


def test_generate_non_json_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>oops</html>")

    client = _client(handler)
    with pytest.raises(OllamaError, match="non-JSON"):
        _run(client.generate("hi"))


def test_rejects_non_loopback_host() -> None:
    with pytest.raises(ValueError, match="offline guard"):
        OllamaClient(host="192.168.1.10")


def test_rejects_url_as_host() -> None:
    with pytest.raises(ValueError, match="offline guard"):
        OllamaClient(host="http://127.0.0.1")


def test_rejects_bad_port() -> None:
    with pytest.raises(ValueError, match="port"):
        OllamaClient(port=0)
    with pytest.raises(ValueError, match="port"):
        OllamaClient(port=70000)


def test_rejects_empty_model() -> None:
    with pytest.raises(ValueError, match="model"):
        OllamaClient(model="   ")


def test_check_ollama_reachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url.path) == "/api/tags"
        return httpx.Response(
            200, json={"models": [{"name": "llama3.2-vision"}, {"name": "llama3.1"}]}
        )

    reachable, detail = check_ollama(timeout_s=1.0, transport=httpx.MockTransport(handler))
    assert reachable is True
    assert "2 models" in detail
    assert "llama3.2-vision" in detail


def test_check_ollama_down() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    reachable, detail = check_ollama(timeout_s=1.0, transport=httpx.MockTransport(handler))
    assert reachable is False
    assert "ConnectError" in detail


def test_check_ollama_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="")

    reachable, detail = check_ollama(timeout_s=1.0, transport=httpx.MockTransport(handler))
    assert reachable is False
    assert detail == "HTTP 503"
