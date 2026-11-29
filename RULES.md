# Agent Execution Rules & Performance Constraints

## 1. Edge Compute & Resource Management
* **VRAM Guardrails:** Stage 1 (ONNX) must consume < 500MB VRAM. Stage 2 (VLM) must be invoked on demand and configured with appropriate context window limits (`num_ctx: 2048`) to avoid GPU Out-Of-Memory (OOM) crashes.
* **Non-Blocking I/O:** Frame grabbing, ONNX inference, and VLM API calls MUST run on separate asynchronous threads/queues (`asyncio` + `ThreadPoolExecutor`) so frame ingestion never stutters.
* **Zero Disk Wear:** Continuous video streams must NEVER write raw unflagged frames to solid-state storage. All buffering must occur in memory until an event is validated.

## 2. Privacy & Security Rules
* **Offline Enforcement:** Network sockets must ONLY connect to local loopback addresses (`127.0.0.1` / `localhost`) for Ollama/llama.cpp inference. External cloud APIs are strictly forbidden.
* **Log Encryption:** All event clips dumped to storage MUST be encrypted using AES-256 / Fernet with a user-configured encryption key.

## 3. Code Standards
* Modern Python 3.11+ using explicit typing (`mypy` strict compliance).
* Graceful termination handling (`SIGINT`, `SIGTERM`) ensuring video capture devices and threads close cleanly.