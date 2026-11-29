# System Architecture Specification

## Processing Pipeline & Data Flow

[RTSP Camera / Desktop Frame Buffer]
                 |
                 v (Raw Frame Stream ~30 FPS)
+--------------------------------------------------+
| Ingest Engine & Rolling Ring-Buffer              |
| - Keeps last 30s of frames in RAM                |
+--------------------------------------------------+
                 |
                 v (Sampled Frame 5-15 FPS)
+--------------------------------------------------+
| Stage 1: ONNX Gatekeeper (YOLOv8 / Florence-2)   |
| - Low VRAM, CPU/GPU accelerated                  |
| - Filter: Check for Person / Movement / Target   |
+--------------------------------------------------+
                 |
        Target Detected?
       /                \
    No /                  \ Yes (Extract High-Res Keyframe)
      v                    v
  [Drop Frame]   +------------------------------------+
                 | Stage 2: Ollama VLM Reasoner       |
                 | Model: qwen2.5-vl:7b / llama3.2-v  |
                 | Prompt: JSON-formatted security evaluation |
                 +------------------------------------+
                                   |
                          Suspicious Intent?
                         /                  \
                      No /                    \ Yes
                        v                      v
                  [Log Clean State]   +---------------------------------------+
                                      | Stage 3: Local Action Actuator        |
                                      | - Flush & Encrypt Ring-Buffer to Disk |
                                      | - Trigger Lock Screen (`loginctl`)    |
                                      | - Fire System Alert Notification      |
                                      +---------------------------------------+

## Module Architecture

### 1. Ingest & Ring Buffer (`vision_sentry/ingest/`)
* `stream.py`: Uses OpenCV / PyAV with dedicated async thread to capture frames without blocking the main event loop.
* `ring_buffer.py`: Standard `collections.deque` with max capacity holding encoded JPEG frames in RAM for zero-disk-wear buffering.

### 2. ONNX Gatekeeper (`vision_sentry/detector/onnx_gatekeeper.py`)
* Wraps `onnxruntime.InferenceSession` configured with optimal Execution Providers (`CUDAExecutionProvider`, `ROCmExecutionProvider`, or `CPUExecutionProvider`).
* Pre-processes images (resizing, normalization) and outputs bounding boxes + confidence scores.

### 3. VLM Reasoner (`vision_sentry/vlm/reasoner.py`)
* Interacts with local Ollama HTTP endpoint (`http://localhost:11434/api/generate` or `/api/chat`).
* Encodes keyframe to Base64 and constructs a strict JSON-schema prompt enforcing output format: `{"suspicious": bool, "confidence": float, "reason": "str"}`.

### 4. Actuator & Encryptor (`vision_sentry/actions/`)
* `actuator.py`: Dispatches system subprocesses (`loginctl lock-session`, `notify-send`, custom user scripts).
* `encryptor.py`: Uses `cryptography.fernet` to encrypt the dumped MP4 clip before writing to the log directory.