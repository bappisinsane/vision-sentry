# Product Requirements Document (PRD)

## Project Name
Headless Local Multimodal Vision Sentry (`vision-sentry`)

## Objective
Build a headless, offline-first background daemon that continuously ingests RTSP camera streams or desktop screen frame buffers, uses a two-stage cascaded ML detection pipeline to minimize VRAM usage, and executes immediate local security actions when suspicious activity is validated by a local Vision Language Model (VLM).

## Target User / Persona
Privacy-focused developers, security researchers, and system administrators needing intelligent local computer vision security without relying on cloud services or third-party APIs.

## Key Features
1. **Zero-Cloud Local Privacy:** 100% on-device processing. No external frame uploads or telemetry.
2. **Cascaded AI Pipeline:**
   - **Stage 1 (Gatekeeper):** Low-overhead object detection (YOLOv8 / Florence-2 via ONNX Runtime) running at high frame rates.
   - **Stage 2 (Reasoner):** High-level contextual analysis using a local VLM (`qwen2.5-vl:7b` or `llama3.2-vision`) triggered only when Stage 1 detects targeted entities.
3. **Rolling Encrypted Ring-Buffer:** Maintains a memory-backed video buffer (e.g., last 30 seconds) and automatically flushes encrypted AES-256 MP4 video clips to disk when a security breach is confirmed.
4. **Local OS Actuator Hooks:** Executes immediate system-level responses (e.g., `loginctl lock-session`, encrypted Telegram alerts via local proxy, desktop notification overlays).
5. **Real-time TUI Status Monitor:** Terminal dashboard providing live FPS metrics, GPU/VRAM utilization, current detection states, and recent event logs.