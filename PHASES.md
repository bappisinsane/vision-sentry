# Implementation Phases

## Phase 1: Frame Ingest & ONNX Gatekeeper
- [x] Implement `StreamGrabber` using OpenCV/PyAV supporting RTSP URLs and local video files.
- [x] Implement `RingBuffer` memory queue for rolling frame retention.
- [x] Implement `ONNXGatekeeper` loading `yolov8n.onnx` and extracting bounding box detections.

## Phase 2: Local VLM Reasoner Integration
- [x] Build async HTTP client for local Ollama API in `vision_sentry/vlm/reasoner.py`.
- [x] Create structured JSON prompt template in `prompts/security_eval.tmpl`.
- [x] Implement keyframe extractor passing cropped or full-res frames to `qwen2.5-vl` / `llama3.2-vision`.

## Phase 3: Action Engine & Local System Hooks
- [x] Implement `Actuator` module handling OS-level execution (`loginctl`, `notify-send`).
- [x] Implement `Encryptor` module using Python `cryptography` library for AES-256 MP4 clip encryption.
- [x] Connect Stage 2 VLM trigger outputs directly to Actuator execution pipeline.

## Phase 4: Rich TUI & Service Manager
- [x] Build interactive Rich/Textual terminal interface displaying live FPS, VRAM status, detection log, and action triggers.
- [x] Create systemd service unit file generator for running daemon headlessly on Linux boot.

## Phase 5: End-to-End Testing & Benchmarking
- [x] Perform VRAM stress tests under continuous ingestion.
- [x] Validate detection accuracy and latency across different local hardware profiles.