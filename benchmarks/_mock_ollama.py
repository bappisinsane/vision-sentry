"""Loopback mock of the Ollama HTTP API for E2E benchmarks.

Serves 127.0.0.1 only (RULES.md: inference sockets stay on loopback) and
speaks the two endpoints the daemon uses: GET /api/tags (doctor probe) and
POST /api/generate (reasoner). The verdict text is the strict JSON schema
from prompts/security_eval.tmpl, configurable per run.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


class MockOllama:
    def __init__(
        self,
        verdict: dict[str, Any] | None = None,
        latency_s: float = 0.05,
        model: str = "llama3.2-vision",
    ) -> None:
        self.verdict = verdict or {
            "suspicious": True,
            "confidence": 0.92,
            "reason": "mock: person loitering near restricted entry",
        }
        self._latency_s = latency_s
        self._model = model
        self._calls = 0
        self._last_prompt = ""
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def host(self) -> str:
        return "127.0.0.1"

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def last_prompt(self) -> str:
        return self._last_prompt

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _make_handler(mock: MockOllama) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:  # quiet
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path == "/api/tags":
                self._send(200, {"models": [{"name": mock._model}]})
            else:
                self._send(404, {"error": f"no route {self.path}"})

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path != "/api/generate":
                self._send(404, {"error": f"no route {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                req = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                req = {}
            mock._calls += 1
            mock._last_prompt = str(req.get("prompt", ""))
            if mock._latency_s > 0:  # emulate VLM inference wall time
                time.sleep(mock._latency_s)
            self._send(200, {"response": json.dumps(mock.verdict)})

    return Handler
