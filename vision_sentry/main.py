"""vision-sentry entrypoint: asyncio pipeline orchestration + graceful shutdown.

Pipeline: grabber thread -> ring buffer -> sampler -> gatekeeper (executor).
SIGINT/SIGTERM stop the loop; teardown releases capture and joins threads.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import signal
import threading
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.text import Text

from . import __version__
from .actions.actuator import Actuator
from .actions.clips import CLIP_SUFFIX, decrypt_clip, describe_clip, iter_clips, verify_clip
from .actions.encryptor import CryptoError, Encryptor
from .actions.event import EventDispatcher
from .config import AppConfig, CliOverrides, load_config
from .detector.onnx_gatekeeper import ONNXGatekeeper
from .ingest.ring_buffer import RingBuffer
from .ingest.stream import FramePacket, StreamGrabber
from .state import StatusBus
from .ui.dashboard import Dashboard, vram_usage
from .ui.service import (
    DEFAULT_CONFIG,
    DEFAULT_EVENTS_DIR,
    DEFAULT_UNIT,
    ServiceSpec,
    generate_unit_file,
    parse_extra_args,
    render_unit,
)
from .vlm.keyframe import KeyframeExtractor
from .vlm.ollama import OllamaClient
from .vlm.prompt import load_prompt_template
from .vlm.reasoner import VisionReasoner

app = typer.Typer(help="Headless local multimodal security daemon.", no_args_is_help=True)
service_app = typer.Typer(help="systemd unit file management", no_args_is_help=True)
events_app = typer.Typer(
    help="Encrypted event clip management: list, verify, decrypt.",
    no_args_is_help=True,
)
app.add_typer(service_app, name="service")
app.add_typer(events_app, name="events")
console = Console()

_SUMMARY_FIELDS = (
    ("source", "ingest source"),
    ("duration_s", "wall duration (s)"),
    ("frames", "frames ingested"),
    ("ingest_fps", "ingest fps"),
    ("dropped", "frames dropped (queue full)"),
    ("gk_runs", "gatekeeper inferences"),
    ("gk_latency_ms", "gatekeeper avg latency (ms)"),
    ("gk_fps", "gatekeeper throughput (fps)"),
    ("detections", "target detections"),
    ("ring_frames", "ring frames retained"),
    ("ring_mb", "ring RAM (MB)"),
    ("reasoner_evals", "VLM evaluations"),
    ("reasoner_alerts", "confirmed VLM alerts"),
    ("events_written", "encrypted event clips"),
    ("action_failures", "failed OS actions"),
)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"vision-sentry {__version__}")
        raise typer.Exit()


def _parse_classes(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return tuple(int(p) for p in parts)


@app.command()
def doctor(
    model: Annotated[
        Path | None, typer.Option("--model", "-m", help="ONNX model path to check")
    ] = None,
) -> int:
    """Environment check: model, execution providers, offline guard."""
    import hashlib
    import sys as _sys

    import cv2
    import onnxruntime as ort

    from .config import assert_loopback
    from .detector.onnx_gatekeeper import select_providers

    model_path = model or Path("models/yolov8n.onnx")
    table = Table(title="vision-sentry doctor", title_justify="left")
    table.add_column("check")
    table.add_column("status", justify="right")

    def row(name: str, ok: bool, detail: str = "") -> None:
        table.add_row(name, "[green]ok[/green]" if ok else "[red]FAIL[/red]", detail)

    python_ok = _sys.version_info >= (3, 11)
    row("python >= 3.11", python_ok, _sys.version.split()[0])

    platform_ok = _sys.platform.startswith("linux")
    row("linux platform", platform_ok, _sys.platform)

    model_ok = model_path.exists()
    detail = ""
    if model_ok:
        detail = f"{model_path.stat().st_size / 1e6:.1f} MB"
        sidecar = model_path.with_name(model_path.name + ".sha256")
        if sidecar.exists():
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            expected = sidecar.read_text(encoding="utf-8").strip()
            model_ok = digest == expected
            detail += " sha256 " + ("match" if model_ok else "MISMATCH")
    row("onnx model", model_ok, detail if detail else str(model_path))

    available = ",".join(ort.get_available_providers())
    row("onnx providers", bool(available), available)
    try:
        selected = ",".join(select_providers("auto"))
        row("auto provider select", True, selected)
    except RuntimeError as exc:
        row("auto provider select", False, str(exc))

    try:
        assert_loopback("127.0.0.1", "self-test")
        row("offline loopback guard", True, "127.0.0.1 accepted")
    except ValueError as exc:
        row("offline loopback guard", False, str(exc))

    row("opencv", True, cv2.__version__)

    try:  # clip muxer is required for encrypted event clips
        from imageio_ffmpeg import get_ffmpeg_exe

        exe = get_ffmpeg_exe()
        row("ffmpeg (clip muxer)", True, exe)
    except Exception as exc:  # noqa: BLE001 - diagnostic row only
        row("ffmpeg (clip muxer)", False, str(exc))

    try:  # OS actions degrade gracefully; report availability, do not fail gate
        import stat

        from .actions.actuator import Actuator

        act = Actuator()
        avail = act.available()
        row("loginctl (lock)", avail["loginctl"], "headless degrade if absent")
        row("notify-send", avail["notify-send"], "headless degrade if absent")
        key_file = Path("events/encryption.key")
        if not key_file.exists():
            row("encryption key", True, f"absent; generated on first run ({key_file})")
        else:
            mode = stat.S_IMODE(key_file.stat().st_mode)
            row(
                "encryption key",
                bool(mode & 0o600),
                f"{key_file} mode {mode:04o}",
            )
    except Exception as exc:  # noqa: BLE001 - diagnostic row only
        row("encryption key", False, str(exc))

    try:  # vlm is optional at runtime: report reachability, do not fail the gate
        from .vlm.ollama import check_ollama

        reachable, detail = check_ollama(timeout_s=2.0)
        table.add_row(
            "ollama api (vlm)",
            "[green]ok[/green]" if reachable else "[yellow]n/a[/yellow]",
            detail,
        )
    except Exception as exc:  # noqa: BLE001 - doctor must always render
        table.add_row("ollama api (vlm)", "[yellow]n/a[/yellow]", str(exc))

    console.print(table)
    ok = python_ok and platform_ok and model_ok and bool(available)
    if not ok:  # typer 0.27 never maps int returns to exit codes; use typer.Exit
        raise typer.Exit(1)
    return 0


def _cli_encryptor(key_file: Path) -> Encryptor:
    """Build an encryptor for management commands, never generating a key."""
    try:
        return Encryptor(key_file=key_file, create_key=False)
    except CryptoError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(1) from exc


def _human_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


@events_app.command("list")
def events_list(
    events_dir: Annotated[
        Path, typer.Option("--events-dir", help="directory holding .mp4.enc clips")
    ] = Path("events"),
) -> int:
    """List encrypted clips with UTC stamp, size and content hash."""
    try:
        clips = iter_clips(events_dir)
    except NotADirectoryError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(1) from exc
    if not clips:
        console.print(f"[yellow]no clips[/yellow] in {events_dir}")
        return 0

    table = Table(title=f"event clips: {events_dir}", title_justify="left")
    table.add_column("recorded (UTC)")
    table.add_column("size", justify="right")
    table.add_column("sha256")
    total = 0
    for clip in clips:
        info = describe_clip(clip)
        total += info.size_bytes
        table.add_row(info.stamp, _human_size(info.size_bytes), f"{info.sha256[:16]}...")
    console.print(table)
    console.print(f"{len(clips)} clip(s), {_human_size(total)} total")
    return 0


@events_app.command("verify")
def events_verify(
    clips: Annotated[list[Path], typer.Argument(help="clip file(s) to verify")],
    key_file: Annotated[
        Path, typer.Option("--key-file", help="encryption key (default: events/encryption.key)")
    ] = Path("events/encryption.key"),
) -> int:
    """Decrypt each clip and confirm the payload is a valid MP4."""
    encryptor = _cli_encryptor(key_file)
    failures = 0
    for clip in clips:
        try:
            plain = verify_clip(encryptor, clip)
        except (OSError, CryptoError) as exc:
            failures += 1
            console.print(f"[red]FAIL[/red] {clip}: {exc}")
            continue
        console.print(f"[green]ok[/green] {clip}: {_human_size(len(plain))} valid MP4")
    if failures:
        raise typer.Exit(1)
    return 0


@events_app.command("decrypt")
def events_decrypt(
    clips: Annotated[list[Path], typer.Argument(help="clip file(s) to decrypt")],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="directory for the decrypted .mp4 files")
    ] = Path("."),
    key_file: Annotated[
        Path, typer.Option("--key-file", help="encryption key (default: events/encryption.key)")
    ] = Path("events/encryption.key"),
    force: Annotated[bool, typer.Option("--force", help="overwrite existing output files")] = False,
) -> int:
    """Decrypt clips to MP4 for review; writes nothing else."""
    encryptor = _cli_encryptor(key_file)
    failures = 0
    for clip in clips:
        out_path = output_dir / (clip.name[: -len(CLIP_SUFFIX)] + ".mp4")
        try:
            written = decrypt_clip(encryptor, clip, out_path, force=force)
        except (OSError, CryptoError) as exc:
            failures += 1
            console.print(f"[red]FAIL[/red] {clip}: {exc}")
            continue
        console.print(f"[green]wrote[/green] {written} ({_human_size(written.stat().st_size)})")
    if failures:
        raise typer.Exit(1)
    return 0


@service_app.command("generate")
def service_generate(
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="write unit to this file (default: stdout)"),
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="daemon config path embedded in ExecStart")
    ] = None,
    events_dir: Annotated[
        Path | None,
        typer.Option("--events-dir", help="events dir (ReadWritePaths + --events-dir arg)"),
    ] = None,
    executable: Annotated[
        Path | None, typer.Option("--executable", help="vision-sentry binary path")
    ] = None,
    user: Annotated[str, typer.Option("--user", help="systemd User=")] = "root",
    extra_args: Annotated[
        str | None, typer.Option("--extra-args", help="extra CLI args for ExecStart (shell-quoted)")
    ] = None,
) -> int:
    """Render a hardened systemd unit file."""
    spec = ServiceSpec(
        executable=executable,
        config=config or DEFAULT_CONFIG,  # CLI omission keeps the appliance default
        events_dir=events_dir or DEFAULT_EVENTS_DIR,
        user=user,
        extra_args=parse_extra_args(extra_args),
    )
    if output is None:
        console.print(render_unit(spec), soft_wrap=True)
        return 0
    try:
        generate_unit_file(spec, output)
    except OSError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(1) from exc
    console.print(f"[green]wrote[/green] {output}")
    return 0


@service_app.command("install")
def service_install(
    output: Annotated[Path, typer.Option("--output", "-o", help="unit destination")] = DEFAULT_UNIT,
    enable: Annotated[
        bool, typer.Option("--enable", help="systemctl enable --now after install")
    ] = True,
) -> int:
    """Install the unit to systemd. Requires root; prints the manual steps otherwise."""
    import os
    import subprocess

    geteuid = getattr(os, "geteuid", None)  # absent on Windows
    if geteuid is None or geteuid() != 0:
        console.print("[yellow]root required[/yellow] — install the unit manually:")
        console.print(f"  sudo cp {DEFAULT_UNIT.name} {output}")
        console.print("  sudo systemctl daemon-reload")
        if enable:
            console.print("  sudo systemctl enable --now vision-sentry")
        raise typer.Exit(1)
    try:
        subprocess.run(["systemctl", "daemon-reload"], check=True, capture_output=True)
        if enable:
            subprocess.run(
                ["systemctl", "enable", "--now", "vision-sentry"], check=True, capture_output=True
            )
    except (OSError, subprocess.CalledProcessError) as exc:
        console.print(f"[red]error:[/red] systemctl: {exc}")
        raise typer.Exit(1) from exc
    console.print(f"[green]installed[/green] {output}")
    return 0


@app.command()
def run(
    config: Annotated[Path | None, typer.Option("--config", "-c", help="TOML config file")] = None,
    source: Annotated[
        str | None, typer.Option("--source", "-s", help="rtsp://, video file, or 'synthetic'")
    ] = None,
    model: Annotated[Path | None, typer.Option("--model", "-m", help="ONNX model path")] = None,
    provider: Annotated[
        str | None, typer.Option("--provider", help="auto | cuda | rocm | cpu")
    ] = None,
    sample_fps: Annotated[
        float | None, typer.Option("--sample-fps", help="gatekeeper sampling rate")
    ] = None,
    conf: Annotated[
        float | None, typer.Option("--conf", help="detection confidence threshold")
    ] = None,
    ring_seconds: Annotated[
        float | None, typer.Option("--ring-seconds", help="ring retention (s)")
    ] = None,
    target_classes: Annotated[
        str | None, typer.Option("--target-classes", help="comma-separated COCO ids")
    ] = None,
    no_vlm: Annotated[
        bool, typer.Option("--no-vlm", help="disable the Stage-2 VLM reasoner")
    ] = False,
    vlm_model: Annotated[
        str | None, typer.Option("--vlm-model", help="ollama vision model tag")
    ] = None,
    no_actions: Annotated[
        bool, typer.Option("--no-actions", help="disable the Stage-3 action engine")
    ] = False,
    events_dir: Annotated[
        Path | None, typer.Option("--events-dir", help="encrypted event clip output dir")
    ] = None,
    actions_script: Annotated[
        Path | None, typer.Option("--actions-script", help="user script run on confirmed ALERT")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="run N seconds, print summary, exit")
    ] = False,
    duration: Annotated[float, typer.Option("--duration", help="dry-run duration (s)")] = 10.0,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="periodic status lines")] = False,
    dashboard: Annotated[
        bool, typer.Option("--dashboard", help="live Rich telemetry dashboard")
    ] = False,
    version: Annotated[
        bool, typer.Option("--version", callback=_version_callback, is_eager=True)
    ] = False,
) -> int:
    cli = CliOverrides(
        source=source,
        model_path=model,
        provider=provider,
        sample_fps=sample_fps,
        conf_threshold=conf,
        ring_seconds=ring_seconds,
        target_classes=_parse_classes(target_classes),
        vlm_enabled=False if no_vlm else None,
        vlm_model=vlm_model,
        actions_enabled=False if no_actions else None,
        events_dir=events_dir,
        actions_script=actions_script,
    )
    cfg = load_config(config, cli)

    # Install signal handlers *before* the synchronous init phase: model load
    # (CUDA session + warmup) can take seconds and runs before the asyncio loop
    # exists, so a SIGTERM during startup would otherwise hit the default
    # disposition (exit 143) instead of a clean shutdown. The flag is checked
    # right before the pipeline starts; asyncio's own handlers take over inside
    # _pipeline.
    stop_requested = threading.Event()

    def _early_stop(signum: int, frame: object) -> None:
        stop_requested.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError, NotImplementedError):  # non-main-thread / non-POSIX
            signal.signal(sig, _early_stop)

    bus = StatusBus()
    try:
        gatekeeper = ONNXGatekeeper(
            model_path=cfg.gatekeeper.model_path,
            conf_threshold=cfg.gatekeeper.conf_threshold,
            iou_threshold=cfg.gatekeeper.iou_threshold,
            input_size=cfg.gatekeeper.input_size,
            provider=cfg.gatekeeper.provider,
            target_classes=cfg.gatekeeper.target_classes,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(1) from exc

    ring = RingBuffer(seconds=cfg.ring.seconds, max_bytes=cfg.ring.max_bytes)

    dispatcher: EventDispatcher | None = None
    if cfg.actions.enabled:
        try:
            encryptor = Encryptor(key_file=cfg.actions.key_file)
        except CryptoError as exc:
            console.print(f"[red]error:[/red] encryption: {exc}")
            raise typer.Exit(1) from exc
        actuator = Actuator(
            lock_session=cfg.actions.lock_session,
            notify=cfg.actions.notify,
            script=cfg.actions.script,
            timeout_s=cfg.actions.timeout_s,
            dry_run=cfg.actions.dry_run or dry_run,
        )
        dispatcher = EventDispatcher(
            ring=ring,
            encryptor=encryptor,
            actuator=actuator,
            events_dir=cfg.actions.events_dir,
            clip_seconds=cfg.actions.clip_seconds,
            clip_fps=cfg.actions.clip_fps,
            bus=bus,
            dry_run=cfg.actions.dry_run or dry_run,
        )
        bus.log(
            "INFO",
            f"actions: enabled events_dir={cfg.actions.events_dir} "
            f"clip={cfg.actions.clip_seconds}s@{cfg.actions.clip_fps}fps "
            + ("dry-run" if dry_run else "live"),
        )

    reasoner: VisionReasoner | None = None
    if cfg.vlm.enabled:
        v = cfg.vlm
        try:
            client = OllamaClient(
                host=v.host,
                port=v.port,
                model=v.model,
                num_ctx=v.num_ctx,
                temperature=v.temperature,
                timeout_s=v.timeout_s,
            )
            template = load_prompt_template(v.prompt_file)
            reasoner = VisionReasoner(
                client=client,
                template=template,
                config=v,
                bus=bus,
                extractor=KeyframeExtractor(mode=v.keyframe_mode, margin=v.crop_margin),
                on_alert=dispatcher.dispatch if dispatcher is not None else None,
            )
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            console.print(f"[red]error:[/red] vlm: {exc}")
            raise typer.Exit(1) from exc

    grabber = StreamGrabber(
        source=cfg.ingest.source,
        width=cfg.ingest.width,
        height=cfg.ingest.height,
        fps=cfg.ingest.fps,
        jpeg_quality=cfg.ingest.jpeg_quality,
        max_queue=8,
        bus=bus,
    )
    if stop_requested.is_set():
        console.print("shutdown requested during startup; exiting cleanly")
        return 0

    return asyncio.run(
        _pipeline(
            cfg,
            bus,
            grabber,
            gatekeeper,
            ring,
            reasoner=reasoner,
            dry_run=dry_run,
            duration=duration,
            verbose=verbose,
            dashboard=dashboard,
        )
    )


async def _pipeline(
    cfg: AppConfig,
    bus: StatusBus,
    grabber: StreamGrabber,
    gatekeeper: ONNXGatekeeper,
    ring: RingBuffer,
    *,
    reasoner: VisionReasoner | None,
    dry_run: bool,
    duration: float,
    verbose: bool,
    dashboard: bool,
) -> int:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):  # non-POSIX host
            loop.add_signal_handler(sig, stop.set)

    bus.record_running(True)
    grabber.start()
    bus.log(
        "INFO", f"pipeline: source={cfg.ingest.source} providers={','.join(gatekeeper.providers)}"
    )

    # Bridge thread: grabber queue -> asyncio.Queue. Keeps the executor free for
    # gatekeeper inference (ARCHITECTURE.md: dedicated capture thread, non-blocking).
    frame_queue: asyncio.Queue[FramePacket | None] = asyncio.Queue(maxsize=64)

    def _bridge(loop: asyncio.AbstractEventLoop) -> None:
        def _put(packet: FramePacket | None) -> None:
            # Runs on the event loop: put_nowait can raise QueueFull *there*,
            # not here — suppress inside the callback or asyncio logs
            # "Exception in callback" for every dropped frame under overload.
            with contextlib.suppress(asyncio.QueueFull):
                frame_queue.put_nowait(packet)

        while True:
            packet = grabber.get(0.5)
            if packet is None:
                if grabber.ended:
                    loop.call_soon_threadsafe(_put, None)
                    return
                continue
            loop.call_soon_threadsafe(_put, packet)

    bridge_thread = threading.Thread(target=_bridge, args=(loop,), name="frame-bridge", daemon=True)
    bridge_thread.start()

    worker_task: asyncio.Task[None] | None = None
    if reasoner is not None:
        bus.log("INFO", f"vlm: enabled model={reasoner.model} host={cfg.vlm.host}:{cfg.vlm.port}")
        worker_task = asyncio.create_task(reasoner.run(), name="vlm-worker")

    started = time.monotonic()
    deadline = started + max(duration, 0.0) if dry_run else math.inf
    frames = 0
    gk_runs = 0
    total_detections = 0
    last_sample = 0.0
    last_telemetry = 0.0
    last_vram = 0.0
    vram: tuple[int, int] | None = None
    sample_interval = 1.0 / max(cfg.gatekeeper.sample_fps, 1.0)

    live: Live | None = None
    if dashboard:
        dash = Dashboard()
        live = Live(
            dash.render(bus.snapshot(), []),
            console=console,
            refresh_per_second=2,
            screen=console.is_terminal,
        )
        live.start()

    try:
        while not stop.is_set():
            now = time.monotonic()
            if now >= deadline:
                break
            try:
                packet = await asyncio.wait_for(frame_queue.get(), timeout=1.0)
            except TimeoutError:
                continue
            if packet is None:
                bus.log("INFO", "pipeline: ingest ended")
                break
            ring.push(packet.jpeg, packet.ts)
            frames += 1

            if now - last_sample >= sample_interval:
                last_sample = now
                try:
                    result = await asyncio.to_thread(gatekeeper.infer_jpeg, packet.jpeg)
                except Exception as exc:  # noqa: BLE001 - pipeline must survive
                    bus.log("ERROR", f"gatekeeper: {exc!r}")
                    continue
                gk_runs += 1
                total_detections += len(result.detections)
                bus.record_gatekeeper(result.latency_ms, list(result.detections))
                if result.detections:
                    names = ", ".join(
                        f"{d.class_name}@{d.confidence:.2f}" for d in result.detections[:3]
                    )
                    bus.log("DETECT", f"gatekeeper: {names}")
                    if reasoner is not None:  # stage-1 cascade -> stage 2 (cooldown-gated)
                        reasoner.submit(packet.jpeg, packet.ts, result.detections)

            bus.record_ingest(
                frames / max(now - started, 1e-6), grabber.queue_depth, grabber.dropped
            )
            bus.record_ring(*ring.stats())

            if (verbose or dashboard) and now - last_telemetry >= 1.0:
                last_telemetry = now
                snap = bus.snapshot()
                if dashboard and live is not None:
                    if now - last_vram >= 2.0:
                        last_vram = now
                        vram = await asyncio.to_thread(vram_usage)
                    live.update(dash.render(snap, bus.logs(), vram))
                elif verbose:
                    # Text(): status brackets are literal, not rich markup
                    console.print(
                        Text(
                            f"[ingest {snap.ingest_fps:5.1f} fps q={snap.ingest_queue_depth}] "
                            f"[gk {snap.gatekeeper_latency_ms:6.1f} ms {snap.gatekeeper_fps:4.1f} fps] "
                            f"[ring {snap.ring_frames} fr {snap.ring_bytes // (1024 * 1024)} MB] "
                            f"det={len(snap.last_detections)} "
                            f"[vlm evals={snap.reasoner_evals} alerts={snap.reasoner_alerts}]"
                        )
                    )
    finally:
        if reasoner is not None:
            reasoner.close()  # drain sentinel
            if worker_task is not None:
                worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker_task
        grabber.stop()  # joins producer; bridge then sees `ended` and exits
        bridge_thread.join(timeout=5.0)
        if live is not None:
            live.stop()
        bus.record_running(False)
        bus.log("INFO", "pipeline: stopped")

    _print_summary(
        bus=bus,
        source=cfg.ingest.source,
        duration_s=time.monotonic() - started,
        frames=frames,
        gk_runs=gk_runs,
        detections=total_detections,
    )
    return 0


def _print_summary(
    bus: StatusBus,
    source: str,
    duration_s: float,
    frames: int,
    gk_runs: int,
    detections: int,
) -> None:
    snap = bus.snapshot()
    values = {
        "source": source,
        "duration_s": round(duration_s, 1),
        "frames": frames,
        "ingest_fps": round(frames / max(duration_s, 1e-6), 1),
        "dropped": snap.dropped_frames,
        "gk_runs": gk_runs,
        "gk_latency_ms": round(snap.gatekeeper_latency_ms, 1),
        "gk_fps": round(snap.gatekeeper_fps, 1),
        "detections": detections,
        "ring_frames": snap.ring_frames,
        "ring_mb": round(snap.ring_bytes / (1024 * 1024), 1),
        "reasoner_evals": snap.reasoner_evals,
        "reasoner_alerts": snap.reasoner_alerts,
        "events_written": snap.events_written,
        "action_failures": snap.action_failures,
    }
    table = Table(title="vision-sentry summary", title_justify="left")
    table.add_column("metric")
    table.add_column("value", justify="right")
    for key, label in _SUMMARY_FIELDS:
        table.add_row(label, str(values[key]))
    console.print(table)


if __name__ == "__main__":  # pragma: no cover
    app()
