# vision-sentry

Headless, offline-first multimodal security daemon. RTSP/desktop ingest -> cascaded
ONNX gatekeeper -> local VLM reasoner -> encrypted event clips + local actuators.
100% on-device: no cloud, no telemetry, loopback-only inference.

## Status

- Phase 1 (ingest + ring buffer + ONNX gatekeeper): implemented
- Phase 2 (VLM reasoner over local Ollama): implemented
- Phase 3 (action engine: encrypted event clips + OS actuators): implemented
- Phase 4 (Rich live dashboard + systemd service generator): implemented
- Phase 5 (E2E / VRAM benchmarks): implemented — results in `benchmarks/` + MEMORY.md

## Install (Linux/WSL2, Python 3.11+)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python scripts/fetch_model.py   # yolov8n.onnx -> models/
```

## Run

```bash
.venv/bin/vision-sentry doctor                      # environment check
.venv/bin/vision-sentry run --source synthetic --dry-run --duration 10
.venv/bin/vision-sentry run --source rtsp://192.168.1.50:554/stream1
.venv/bin/vision-sentry run --config vision_sentry.toml
.venv/bin/vision-sentry run --no-vlm ...           # disable Stage-2 reasoner
.venv/bin/vision-sentry run --vlm-model llava ...  # pick a different vision model
.venv/bin/vision-sentry run --no-actions ...       # disable Stage-3 action engine
.venv/bin/vision-sentry run --events-dir /path ... # encrypted clip output dir
.venv/bin/vision-sentry run --dashboard ...        # live Rich telemetry TUI
.venv/bin/vision-sentry events list [--events-dir events]  # clips, sizes, hashes
```

The dashboard (`--dashboard`) renders a live full-screen view: pipeline stages
(gatekeeper/VLM/actions), ingest + ring telemetry, VRAM from `nvidia-smi`
(when present), and a rolling color-coded event log. It renders on the event
loop (1 Hz) and reads only the thread-safe `StatusBus` snapshot, so it adds no
pipeline latency.

### systemd service

```bash
.venv/bin/vision-sentry service generate --output vision-sentry.service
.venv/bin/vision-sentry service generate --user vision-sentry --extra-args "--no-vlm"
sudo .venv/bin/vision-sentry service install
```

`service generate` renders a hardened unit: `Restart=on-failure`, `NoNewPrivileges`,
`PrivateTmp`, `ProtectSystem=full` with `ReadWritePaths` on the events dir,
`network-online` ordering, and `--config` / `--events-dir` already embedded in
`ExecStart`. Defaults target an appliance layout (`/etc/vision-sentry` config,
`/var/lib/vision-sentry/events`); `service install` requires root.


A confirmed VLM alert (suspicious + confident) triggers Stage 3: the pre-event
window from the in-RAM ring is muxed to MP4 in memory (bundled ffmpeg), sealed
with AES-256-GCM, atomically written to the events dir, then the OS actions
run. `loginctl`/`notify-send` are optional — absent binaries degrade to a
logged no-op. `--dry-run` never writes clips or executes OS actions.

`[actions]` config (TOML) with defaults:

```toml
[actions]
enabled = true
lock_session = true          # loginctl lock-session on confirmed ALERT
notify = true                # notify-send critical alert
script = ""                 # optional user script; receives the reason as $1
# script = "/opt/vision-sentry/alert.sh"
events_dir = "events"       # encrypted clips land here (*.mp4.enc)
clip_seconds = 12.0          # pre-event window flushed per event
clip_fps = 10.0              # clip downsampled rate (<= ingest fps)
key_file = "events/encryption.key"  # AES-256-GCM key (chmod 0600)
timeout_s = 10.0             # per-action subprocess timeout
dry_run = false              # log intent, execute nothing
```

Key sources, in priority order: explicit key > `VISION_SENTRY_KEY` env var
(base64 of 32 bytes) > `key_file` (auto-generated with 0600 perms on first
run). Encrypted clips are nonces+ciphetext; decrypt with the same key.


SIGINT/SIGTERM stop the pipeline cleanly (capture released, threads joined,
worker cancelled, dashboard stopped, summary printed). Exit codes are
propagated (`typer.Exit`): non-zero on config/model/encryption failures, so
`Restart=on-failure` reacts to real errors.

Config precedence: defaults < TOML < CLI flags. See `vision_sentry/config.py`
for the schema. `--source synthetic` needs no camera; `--dry-run` exits with a
summary table after `--duration` seconds.

### Stage 2 (VLM reasoner)

The default pipeline is a cascade: Stage 1 (ONNX) gates sampling, and only
when a target is detected does a cooldown-gated worker invoke a local Ollama
vision model over loopback. Requires an Ollama server with a vision model:

```bash
ollama pull llama3.2-vision   # or qwen2.5-vl / llava
```

`[vlm]` config (TOML) with defaults:

```toml
[vlm]
enabled = true
host = "127.0.0.1"        # must be loopback (offline guard, enforced)
port = 11434
model = "llama3.2-vision"
num_ctx = 2048            # context cap (RULES.md)
temperature = 0.0
cooldown_s = 12.0         # min seconds between VLM evals
min_suspicious_conf = 0.5 # alert only if verdict.confidence >= this
keyframe_mode = "crop"    # crop | full
crop_margin = 0.25
prompt_file = "prompts/security_eval.tmpl"  # optional override
```

No Ollama reachable? `doctor` reports the API row as `n/a` and the pipeline
runs normally with the reasoner dormant.

### Event clip management

Encrypted clips are opaque blobs; the CLI can list them, check them, and
decrypt them for review without touching the events dir:

```bash
.venv/bin/vision-sentry events list --events-dir events
.venv/bin/vision-sentry events verify events/*.mp4.enc --key-file events/encryption.key
.venv/bin/vision-sentry events decrypt events/*.mp4.enc --output-dir review --force
```

`list` prints each clip's UTC stamp (from the filename), size and a truncated
SHA-256 of the encrypted blob, plus a total. `verify` decrypts in memory and
confirms the payload is an MP4 (`ftyp` brand); it exits 1 on any failure, which
makes it usable as a watchdog check. `decrypt` writes `<stamp>-<id>.mp4` and
refuses to overwrite an existing file unless `--force`.

All three use the same key chain as the daemon (`key_file`, then
`VISION_SENTRY_KEY`), and none of them generates a key: if the key is missing
the command exits 1 rather than creating a replacement, because a new key would
make every existing clip unrecoverable.

## Validate

```bash
.venv/bin/pytest
.venv/bin/mypy vision_sentry
.venv/bin/ruff check .
.venv/bin/python benchmarks/bench_ingest.py
.venv/bin/python benchmarks/bench_gatekeeper.py
.venv/bin/python benchmarks/bench_accuracy.py --provider cuda   # cpu|cuda accuracy + latency
.venv/bin/python benchmarks/bench_vram.py --duration 20         # VRAM cap + release check
.venv/bin/python benchmarks/bench_e2e.py --provider cuda        # full cascade -> encrypted clip
```

The suite also runs on Windows (`.venv/Scripts/pytest`): Linux-only tests — the OS
actuators, `systemd` install path and POSIX `0600` key mode — skip themselves with a
reason instead of failing, so a cross-platform checkout stays green.

The Phase-5 benches exercise the real GPU path (`onnxruntime-gpu` + nvidia cu12
runtime packages; set `LD_LIBRARY_PATH` via `benchmarks/_gpu_env.py`, which
re-execs automatically). Measured on a GTX 1660 Ti (WSL2 CUDA passthrough):
yolov8n CUDA **20 ms/frame (5.6× vs CPU)**, continuous-inference VRAM delta
**84 MB flat** (cap 500 MB, fully released on teardown), and a full
person→VLM→alert→encrypted-clip cascade through the real CLI with clean
SIGTERM shutdown.

## Privacy contract

- Inference endpoints: loopback (`127.0.0.1`/`localhost`) only, enforced centrally
  in `vision_sentry/config.py::assert_loopback`.
- Continuous frames never touch disk: in-RAM JPEG ring buffer (zero disk wear).
- Event clips are encrypted (AES-256-GCM) before any disk write; keys are
  32-byte, generated locally, stored 0600.
- WSL/Windows-drive caveat: DrvFs ignores POSIX chmod, so keys on `/mnt/c`
  report 0777 — on native Linux (ext4) the 0600 permission applies as coded.
## Changelog

### 0.2.0

- Added the `events` command group (`list`, `verify`, `decrypt`) for encrypted
  Stage-3 clips.
- Management commands use a strict key mode: a missing key file is an error
  instead of a silently generated replacement key.
