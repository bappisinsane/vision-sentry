# Project Memory & State Tracker

## Current Project Status
* **Active Phase:** all implementation phases complete — Phase 5 (E2E/VRAM/accuracy benchmarks) gated and recorded.
* **Status:** Phases 1-5 implemented and gated (141/141 tests, mypy strict clean, ruff clean). Code uncommitted (no repo commit requested). GPU benchmarks ran on the real GTX 1660 Ti via WSL2 CUDA passthrough.
* **Validation gap:** real-Ollama E2E still not run — Ollama is NOT installed in the WSL dev VM. Full cascade verified against a loopback mock Ollama (real daemon CLI + real ffmpeg + real encryption on disk); real-model latency/accuracy remains the one open item (needs model pull approval, several GB).
* **Phase 3 gap:** OS actions exercised via dry-run + mocked subprocess in WSL; real `loginctl` lock verified only as binary-availability (systemd session env differs in WSL).
* **Phase 4 gap:** dashboard verified in non-terminal (piped) mode in tests + smoke; interactive terminal UX (screen-mode Live) not exercised in WSL (no tty in this environment).

## Phase 1 Deliverables
* `StreamGrabber` — RTSP / video file / synthetic sources; dedicated daemon thread; JPEG encode; bounded queue (drop-newest on overflow); RTSP reconnect w/ 2s backoff; `loop_file` for video files.
* `RingBuffer` — in-RAM deque of (ts, jpeg); retention = max(seconds, max_bytes); single oversized frame always kept; zero disk I/O.
* `ONNXGatekeeper` — YOLOv8 ONNX; provider auto-select CUDA→ROCm→CPU; letterbox preprocess; NMS postprocess; COCO class filter; `gpu_mem_limit=450MB` on GPU EPs.
* `main.py` — asyncio orchestration; grabber thread → bridge thread → asyncio.Queue → sampler → gatekeeper (executor); SIGINT/SIGTERM via `loop.add_signal_handler`; `run` + `doctor` commands; `--dry-run` summary table.
* `scripts/fetch_model.py` — yolov8n.onnx from ultralytics assets **v8.4.0**; TOFU sha256 sidecar.

## Phase 2 Deliverables
* `vision_sentry/vlm/ollama.py` — `OllamaClient` (async, POST `/api/generate`, base64 keyframes, `num_ctx`/`temperature` options, stream off); **loopback enforced at construction** (`assert_loopback`); `check_ollama()` sync probe for doctor.
* `vision_sentry/vlm/prompt.py` — template loader (explicit path > cwd `prompts/security_eval.tmpl` > bundled package resource) + `string.Template` renderer (`$objects`) + `describe_scene()` (per-class counts, conf range, frame coverage).
* `prompts/security_eval.tmpl` (spec path) + bundled copy in `vision_sentry/vlm/prompts/` (wheel-safe; package-data configured).
* `vision_sentry/vlm/keyframe.py` — `KeyframeExtractor`: `crop` mode (union bbox of detections + margin, min 48px side, clamped, JPEG re-encode in RAM) or `full` passthrough.
* `vision_sentry/vlm/reasoner.py` — strict JSON verdict parse (`{"suspicious": bool, "confidence": 0..1, "reason": str}`, fences/prose tolerated); `CooldownGate`; `VisionReasoner` async worker fed by queue; alert rule `suspicious && confidence >= min_suspicious_conf`.
* `main.py` — stage-1 cascade: gk hit → `reasoner.submit()` (non-blocking); worker task independent of sampler; summary rows `VLM evaluations` / `confirmed VLM alerts`; `--no-vlm`, `--vlm-model` CLI; doctor row `ollama api (vlm)` (n/a is non-fatal).
* `state.py` — reasoner telemetry on `StatusBus`: evals/alerts counters, latency EMA, last verdict + reason.
* Tests: 51 new (81 total) — client payload/parse/errors, loopback rejections, verdict strictness, cooldown sequence, crop geometry, template loading, worker E2E incl. cascade suppression + cooldown re-trigger + server-error survival.

## Phase 3 Deliverables
* `vision_sentry/actions/muxer.py` — in-RAM MP4 muxer: `select_clip_frames()` (pre-event window, backward stride decimation so the flagged keyframe is always retained) + `amux_jpegs()` (async piped ffmpeg via imageio-ffmpeg bundled binary; fragmented MP4 `frag_keyframe+empty_moov` for non-seekable pipe; zero temp files).
* `vision_sentry/actions/encryptor.py` — AES-256-GCM (`cryptography.hazmat` AESGCM; Fernet is AES-128, RULES.md demands AES-256). Key priority: explicit key > `VISION_SENTRY_KEY` env (base64) > key file (auto-generated, base64, chmod 0600 via tmp+rename). `write_atomic()` = encrypt → tmp + fsync + `os.replace` (crash-safe).
* `vision_sentry/actions/actuator.py` — `Actuator`: `loginctl lock-session`, `notify-send -u critical`, user script (reason passed as $1); per-OS/binary degrade (non-Linux or missing binary → logged no-op, never fails pipeline); per-action subprocess timeout; `dry_run` logs intent only.
* `vision_sentry/actions/event.py` — `EventDispatcher` (Stage-3 cascade): ring snapshot → clip window → mux → encrypt → atomic `.mp4.enc` write → actuator execute → telemetry. Never raises (worker must survive).
* `main.py` — `[actions]` wiring: `--no-actions`, `--events-dir`, `--actions-script`; `on_alert=dispatcher.dispatch` passed to the reasoner (alert → dispatch inline in worker, gate already suppresses concurrent evals); summary rows `encrypted event clips` / `failed OS actions`; doctor rows: ffmpeg (clip muxer), loginctl, notify-send, encryption key (non-fatal).
* `state.py` — `record_alert_event(path, size, ok, failed)`; Snapshot gains `events_written` (only when a clip actually lands on disk), `action_failures`, `last_event_path`.
* Tests: 39 new (120 total) — frame-window/decimation math, real-ffmpeg MP4 smoke (ftyp box), GCM roundtrip/nonce-randomness/wrong-key, key-file 0600 + env + atomic-write, actuator dry-run/script/missing-binary/non-Linux degrade, dispatcher E2E, full cascade (VLM alert → encrypted clip on disk via MockTransport; clean verdict writes nothing).

## Phase 4 Deliverables
* `vision_sentry/ui/dashboard.py` — `Dashboard`: Rich `Layout` (header + stages panel + telemetry panel + rolling color-coded event log) rendered from `StatusBus.snapshot()`; `vram_usage()` probes `nvidia-smi` (csv query) with a 3 s module cache, degrades to `None` when absent/failing.
* `vision_sentry/ui/service.py` — `render_unit(ServiceSpec)` systemd generator: hardened defaults (`Restart=on-failure`, `RestartSec=5`, `NoNewPrivileges`, `PrivateTmp`, `ProtectSystem=full`, `ReadWritePaths=<events_dir>`, network-online ordering, optional `EnvironmentFile` with `-` prefix when absent); `--config`/`--events-dir` embedded in `ExecStart`; `parse_extra_args` (shlex).
* `main.py` — `run --dashboard` renders the Live TUI on the event loop (1 Hz tick, VRAM probed via `asyncio.to_thread` every 2 s); `service generate` (stdout or `--output`) + `service install` (root-checked, prints manual systemctl steps otherwise); CLI exit codes now propagate via `raise typer.Exit(1)`.
* Tests: 21 new (141 total) — dashboard render smoke (sections/detections/vram/log levels), vram probe parse/missing/nonzero/timeout/cache, unit render defaults/custom/env-prefix/file write/extra-args, CLI exit-code regression via `typer.testing.CliRunner`.

## Phase 5 Deliverables (Benchmarks & E2E)
* `benchmarks/_gpu_env.py` — shared WSL CUDA env helper: re-execs with the venv's nvidia pip lib dirs prepended to `LD_LIBRARY_PATH` (ORT CUDA EPs dlopen cublas/cudnn at session create; loader path fixed at process start). No-op when system CUDA is already visible.
* `benchmarks/_mock_ollama.py` — loopback-only mock Ollama (`GET /api/tags`, `POST /api/generate`); returns the strict JSON verdict schema; per-call latency knob; call/prompt counters.
* `benchmarks/bench_accuracy.py` — detection accuracy + latency across providers on real photos (bus.jpg, zidane.jpg): per-class recall vs ground truth, cross-provider bounding-box IoU, ms/frame.
* `benchmarks/bench_vram.py` — in-process VRAM stress: builds the REAL `ONNXGatekeeper` (same 450MB `gpu_mem_limit` session options), settles a `cudaMemGetInfo` baseline, runs continuous JPEG inference `--duration` s (sampler's exact decode→letterbox→infer→postprocess path), samples free device memory every 0.25 s, destroys the session and asserts VRAM returns to baseline. Fails if peak delta ≥ 500 MB (RULES.md) or memory is not released.
* `benchmarks/bench_e2e.py` — full cascade through the real daemon CLI: builds a person-bearing MP4 (zidane.jpg translated across a dark frame), starts the loopback mock Ollama, runs `vision_sentry run` (CUDA, VLM + actions on), waits for a `.mp4.enc` in the events dir, SIGTERMs, decrypts the clip and verifies MP4 magic bytes. Asserts evals/alerts/clips ≥ 1 and exit 0.
* **Env upgrade:** `.venv` swapped `onnxruntime` (CPU) → `onnxruntime-gpu==1.26.0` (CPU wheel is cp314 too; 1.26 is the first cp314 GPU wheel and links CUDA 12, which ships proper pip wheels — 1.29's GPU wheel wants CUDA 13 whose `cublas` has no prebuilt cp314 wheel). Added nvidia `cuda-runtime`/`cublas`/`cudnn` cu12 pip packages; the test gate still passes with the GPU wheel installed (providers requested explicitly per test).
* **Fixes surfaced by the E2E bench:** (1) bridge thread dropped frames with `suppress(QueueFull)` around `call_soon_threadsafe` — the raise happens *inside the loop callback*, so every drop logged "Exception in callback"; suppress moved into a `_put` wrapper. (2) SIGTERM during model load (sync CUDA init, pre-loop) hit the default disposition (exit 143): `run()` now installs early `signal.signal` handlers that set a flag checked before the pipeline starts — SIGTERM during load exits 0 ("shutdown requested during startup"). (3) `_mock_ollama` handler referenced `self._latency_s` instead of `mock._latency_s`, crashing every generate call.

## Technical Decisions (updated)
* **Dev env:** WSL2 Ubuntu 26.04, Python 3.14.4, venv at project root. Host Windows; WSL root-user distro (apt direct, no sudo).
* **Cascade semantics:** gk hit at sample rate does NOT imply VLM call. Submit suppressed while an eval is in flight AND for `cooldown_s` (default 12.0) after each completion → VLM at most ~1/12 s under sustained motion (RULES.md 10-15 s band). Gate state lives on the event loop (submit from pipeline coroutine, release from worker coroutine) → lock-free.
* **Worker isolation:** reasoner runs as its own asyncio task consuming a queue — slow VLM HTTP round-trips never stall the sampler/gatekeeper (same lesson as Phase 1 bridge thread; do NOT `await` VLM inline in the frame loop).
* **Model default:** `llama3.2-vision` (Ollama tag; qwen2.5-vl / llava configurable). `num_ctx=2048` per RULES.md, `temperature=0` for deterministic JSON. Strict parse rejects schema drift; failures log ERROR and never crash the worker.
* **Keyframe default `crop`:** focus box around flagged subjects (margin 0.25) shrinks VLM payload/context; `full` mode available for context-heavy scenes. Detection coords live in the sampled frame's space, so crop is applied to the exact gk frame (no ring lookup race).
* **VLM config in `[vlm]`:** enabled/host/port/model/num_ctx/temperature/timeout_s/cooldown_s/min_suspicious_conf/keyframe_mode/crop_margin/prompt_file. Offline guard runs at **config parse** (non-loopback host → hard ValueError) and again in the client constructor.
* **typer 0.27.2 quirk:** single-command apps flattened (fixed Phase 1 by adding `doctor`). Optional-bool dual flags avoided — `--no-vlm` maps to `CliOverrides.vlm_enabled=False` only when passed.
* **Rich markup bug (fixed):** verbose status line used `[ingest ...]`-style literals which Rich parsed as markup and swallowed; wrapped in `rich.text.Text` (brackets literal).
* **AES-256-GCM (Phase 3):** Fernet is AES-128; RULES.md demands AES-256 → `cryptography.hazmat` AESGCM.
* **MP4 muxer (Phase 3):** imageio-ffmpeg piped subprocess (stdin JPEGs → stdout MP4 in RAM). PyAV optional.
* **AES-256-GCM layout:** 96-bit random nonce prepended to ciphertext; key file stores base64 of the 32-byte key (0600). Wrong key / corruption → `CryptoError` with clean message.
* **Event clip sizing:** clip window defaults 12 s @ 10 fps (decimated from 30 fps ingest) → ~120 frames, mux ≈ seconds with libx264 veryfast; keeps mux time bounded while retaining the flagged keyframe.
* **Actuator degrade policy:** actions are best-effort — a failed lock/notify logs WARN and counts in `action_failures` but never aborts the pipeline or the clip write.
* **DrvFs caveat (WSL dev):** Windows-mounted dirs ignore POSIX chmod → key file shows 0777 on `/mnt/c`; verified 0600 on native ext4 (/tmp). Deployment target is native Linux; code is correct.
* **Dry-run semantics:** daemon `--dry-run` forces both `EventDispatcher.dry_run` and `Actuator.dry_run` — no clips written, no OS actions executed; summary still renders action rows (0/0).
* **typer 0.27.2 exit-code bug (fixed Phase 4):** typer's `_main` calls `ctx.exit()` unconditionally — an `int` return value is NEVER mapped to the process exit code (verified: `return 7` → exit 0). All error paths now `raise typer.Exit(1)`; regression-pinned in `test_main_cli.py`. Latent since Phase 1: doctor/run failure paths silently exited 0 (would break systemd `Restart=on-failure`).
* **Dashboard architecture:** TUI renders in the event loop from the thread-safe `StatusBus` snapshot (same 1 s tick as `--verbose`); no new threads, no IPC, no pipeline coupling. VRAM probe runs via `asyncio.to_thread` with a 3 s cache so `nvidia-smi` (2 s timeout) never blocks the loop. `screen=console.is_terminal` — piped runs degrade to printed frames.
* **systemd unit defaults:** appliance layout — config `/etc/vision-sentry/vision_sentry.toml`, events `/var/lib/vision-sentry/events`; `ProtectSystem=full` + `ReadWritePaths` keeps the daemon read-only except its clip dir. `EnvironmentFile` gets `-` prefix when the file is absent (boot-safe).
* **VRAM measurement on WSL2 is in-process only:** nvidia-smi (WDDM driver) reports per-process VRAM as `N/A` from both the Windows host and the guest; a parent process's `cudaMemGetInfo` cannot see child allocations; absolute readings drift with Windows-host GPU load (the paravirtualized GPU shares VRAM with the desktop). The only trustworthy number is the delta a single process measures around its own session — hence `bench_vram` constructs the real gatekeeper in-process. An early "3.8 GB" scare was WSL host noise: a fresh session's true footprint is ~84 MB.
* **Early-signal handlers (Phase 5):** `run()` registers `signal.signal` handlers before the synchronous gatekeeper load so SIGTERM during multi-second CUDA init is deferred and checked (exit 0) instead of killing with 143. Irreducible exposure: the ~3 s import phase (DrvFs) before registration — acceptable; systemd only signals after successful start.
* **GPU wheel version pin:** `onnxruntime-gpu==1.26.0` (CUDA 12). 1.29's GPU wheel requires system CUDA 13 and NVIDIA ships no prebuilt cu13 `cublas` cp314 wheel. ORT wheels never bundle the CUDA runtime; the nvidia pip cu12 packages provide it.
* **Benchmark GPU warmup:** first CUDA session creation in a fresh daemon process takes ~8 s on the 1660 Ti (cuDNN/cuBLAS init) — `bench_e2e`'s "9 s to first clip" is dominated by that warmup; the cascade itself fires ~1 s after the pipeline starts (verified via a CPU-fallback run: clip at 3.5 s incl. 2.5 s CUDA-lib load failure).
* **CPU fallback works without GPU libs:** `provider="cuda"` with unloadable CUDA libs logs ORT errors and silently falls back to CPU (exit 0) — by design; the ORT error spew is cosmetic.

## Benchmarks
* **Phase 1 (WSL2 VM, CPU, 4 cores):** ingest 30.0 fps target, 0 drops, ring 81.9 MB@30s; gatekeeper mean 50.3 ms isolated / ~79 ms under full ingest; dry-run 29.8 fps, 0 drops, 78.9 ms avg gk latency; SIGTERM exit 0.
* **Phase 2 dry-run (6 s):** 29.2 fps, 0 drops, 43 gk runs @7.9 fps, 72.6 ms gk latency, 0 detections → 0 VLM evals (cascade correctly dormant on synthetic noise; synthetic source yields no person detections at conf 0.35).
* **Phase 3 dry-run (6 s):** 29.0 fps, 0 drops, 43 gk runs @8.0 fps, 74.2 ms gk latency; 0 alerts → 0 clips (expected; Stage-3 dormant without Stage-2 hit). SIGTERM with full Stage-3 stack: exit 0, summary rendered.
* **Phase 3 mux micro-bench (test env):** 10×320x240 JPEGs @ 5 fps muxed to fragmented MP4 in <1 s in-memory; clip path (12 s@10 fps ≈ 120 frames) est. single-digit seconds.
* **Phase 4 dry-run (6 s, piped dashboard):** 28.9 fps, 0 drops, gk 7.5 fps @ 91 ms; dashboard rendered (stages + telemetry panels), summary intact; SIGTERM with dashboard live: exit 0.
* **Phase 5 accuracy (GTX 1660 Ti WSL2 vs CPU, yolov8n, real photos):** person recall 4/4 + 2/2 on both providers, cross-provider box IoU = 1.00; CUDA 20.1 ms vs CPU 112.1 ms per frame → **5.6× GPU speedup**.
* **Phase 5 VRAM stress (20 s continuous inference, yolov8n CUDA):** peak delta **84 MB** (mean 84, flat — no growth/leak), well under the RULES.md 500 MB cap; VRAM fully released on teardown; gatekeeper 62.9-64.2 fps, latency p50 8.4-8.6 ms / p95 ~20 ms. CPU provider: **0 MB delta** (sanity: harness measures only real VRAM), 16.5 fps, p50 49.5 ms.
* **Phase 5 E2E cascade (real daemon CLI + loopback mock Ollama + CUDA):** person video → 1 VLM eval → 1 confirmed alert → 1 encrypted clip on disk; AES-256-GCM decrypt PASS, MP4 magic bytes PASS, SIGTERM exit 0, shutdown 1.1 s. ~9 s to first clip = CUDA session warmup (once per process), not pipeline latency.
* **VLM latency/accuracy (real model):** NOT benchmarked — needs real Ollama + vision model (only remaining Phase 5 item).

## Risks & Mitigation Strategies
* **VLM latency:** 1-3 s per eval possible. *Mitigation:* cooldown gate + worker isolation (above); ring/keyframe path keeps sampler untouched.
* **Strict JSON compliance:** local 7-11B vision models drift from schema. *Mitigation:* fence/prose-tolerant parser, `temperature=0`, min-confidence gate, errors logged not fatal; prompt tuned in Phase 5 against the actual model.
* **Crop loses context** (e.g., "reaching into car" needs surroundings). *Mitigation:* margin 0.25 default + `keyframe_mode="full"` escape hatch; prompt explicitly bans speculation.
* **Real-world accuracy:** synthetic noise yields zero detections — Stage-1 accuracy + VLM verdict quality need real footage (Phase 5).
* **Mux cost on low-end edge:** libx264 veryfast still burns CPU-seconds per event on weak SBCs; clip window/fps configurable down if needed. *Mitigation:* defaults 12 s@10 fps; `clip_seconds`/`clip_fps` tunable; no re-encode of input (frames already JPEG).
* **loginctl on Wayland/WSL:** session-lock command varies by environment; failure is WARN-only, never fatal. *Mitigation:* per-OS degrade + doctor availability row.
* **Interactive TUI unverified in WSL:** no tty in the dev VM; screen-mode Live rendering is untested live. *Mitigation:* piped-mode frames verified; terminal UX to be eyeballed on a real box in Phase 5.
* **systemd unit paths:** `sys.prefix/bin/vision-sentry` default assumes a venv install; arbitrary paths override via `--executable`.
* **Model integrity:** yolov8n.onnx has no published sha256 — TOFU sidecar; `--expected` pins a hash.
* **CPU contention (WSL VM):** gk latency inflates under full ingest; real hardware expected better. GPU EP honors 450MB VRAM cap (measured 84 MB for yolov8n CUDA).
* **Real-Ollama gap (open):** the full chain is E2E-verified against a loopback mock (same HTTP contract); verdict quality + real VLM latency on `llama3.2-vision` still need a model pull (~4 GB) on a box with Ollama.
* **Import-phase SIGTERM window:** ~3 s (DrvFs) before the early handler registers; a TERM inside it still exits 143. Acceptable (systemd signals post-start); fix would require a subprocess supervisor.
* **WSL per-process VRAM attribution impossible:** both nvidia-smi tools show `N/A`; monitor real boxes with the in-process harness or NVML.
