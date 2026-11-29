"""Typed configuration: TOML file + CLI overrides, loopback-only offline guard.

Privacy rule (RULES.md): the daemon may only open network sockets to loopback
addresses for inference (Ollama). Camera RTSP sources are LAN feeds by design
and are not restricted here; outbound HTTP of any kind is forbidden.
"""

from __future__ import annotations

import ipaddress
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IngestConfig:
    source: str = "synthetic"  # rtsp://, rtsps://, video file path, or "synthetic"
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    jpeg_quality: int = 82


@dataclass(frozen=True)
class RingConfig:
    seconds: float = 30.0
    max_bytes: int = 512 * 1024 * 1024  # RAM budget guard, bytes


@dataclass(frozen=True)
class VlmConfig:
    enabled: bool = True
    host: str = "127.0.0.1"  # Ollama endpoint; must be loopback (RULES.md offline guard)
    port: int = 11434
    model: str = "llama3.2-vision"  # ollama tag: qwen2.5-vl / llama3.2-vision / llava
    num_ctx: int = 2048  # RULES.md: context window cap to avoid GPU OOM
    temperature: float = 0.0  # deterministic JSON output
    timeout_s: float = 30.0
    cooldown_s: float = 12.0  # min gap between VLM evals (10-15 s band, RULES.md)
    min_suspicious_conf: float = 0.5  # gate on verdict.confidence for an alert
    keyframe_mode: str = "crop"  # crop | full
    crop_margin: float = 0.25  # fraction of box size to pad around detections
    prompt_file: Path | None = None  # override prompts/security_eval.tmpl


@dataclass(frozen=True)
class ActionsConfig:
    enabled: bool = True  # master switch for the Stage-3 action engine
    lock_session: bool = True  # loginctl lock-session on confirmed ALERT
    notify: bool = True  # notify-send critical alert
    script: Path | None = None  # custom user script run on ALERT
    events_dir: Path = Path("events")  # encrypted event clip output dir
    clip_seconds: float = 12.0  # pre-event window flushed per event (s)
    clip_fps: float = 10.0  # clip downsampled rate (<= ingest fps)
    key_file: Path = Path("events/encryption.key")  # AES-256-GCM key (0600)
    timeout_s: float = 10.0  # per-action subprocess timeout
    dry_run: bool = False  # log actions, execute nothing


@dataclass(frozen=True)
class GatekeeperConfig:
    model_path: Path = Path("models/yolov8n.onnx")
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    input_size: int = 640
    provider: str = "auto"  # auto | cuda | rocm | cpu
    sample_fps: float = 8.0  # gatekeeper sampling rate (5-15 per spec)
    target_classes: tuple[int, ...] = (0,)  # COCO ids; 0 = person


@dataclass(frozen=True)
class CliOverrides:
    source: str | None = None
    model_path: Path | None = None
    provider: str | None = None
    sample_fps: float | None = None
    conf_threshold: float | None = None
    ring_seconds: float | None = None
    target_classes: tuple[int, ...] | None = None
    vlm_enabled: bool | None = None
    vlm_model: str | None = None
    actions_enabled: bool | None = None
    events_dir: Path | None = None
    actions_script: Path | None = None


@dataclass(frozen=True)
class AppConfig:
    ingest: IngestConfig
    ring: RingConfig
    gatekeeper: GatekeeperConfig
    vlm: VlmConfig
    actions: ActionsConfig


def assert_loopback(host: str, what: str) -> None:
    """Central offline enforcement. Raise unless host resolves to loopback."""
    host = host.strip("[]")
    if host == "localhost":
        return
    try:
        addr = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            f"offline guard: {what} host {host!r} is not a literal IP; "
            "only 127.0.0.1 / ::1 / localhost allowed"
        ) from exc
    if not addr.is_loopback:
        raise ValueError(
            f"offline guard: {what} host {host!r} is not loopback "
            "(RULES.md: inference sockets must stay on 127.0.0.1/localhost)"
        )


def load_config(path: Path | None, cli: CliOverrides | None = None) -> AppConfig:
    """Load config: defaults < TOML file < CLI overrides."""
    cli = cli or CliOverrides()
    raw: dict[str, object] = {}
    if path is not None:
        if not path.exists():
            raise FileNotFoundError(f"config file not found: {path}")
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    ingest_raw = _section(raw, "ingest")
    ring_raw = _section(raw, "ring")
    gk_raw = _section(raw, "gatekeeper")
    vlm_raw = _section(raw, "vlm")
    actions_raw = _section(raw, "actions")

    provider = cli.provider or _str(gk_raw, "provider", "auto")
    if provider not in ("auto", "cuda", "rocm", "cpu"):
        raise ValueError(f"invalid provider {provider!r}; use auto|cuda|rocm|cpu")

    target_classes = cli.target_classes
    if target_classes is None and "target_classes" in gk_raw:
        target_classes = _parse_classes(gk_raw["target_classes"])

    model_path = cli.model_path or Path(_str(gk_raw, "model_path", "models/yolov8n.onnx"))

    vlm_host = _str(vlm_raw, "host", "127.0.0.1")
    assert_loopback(vlm_host, "ollama")  # offline guard: enforced at config parse
    vlm_port = _int(vlm_raw, "port", 11434)
    if not 1 <= vlm_port <= 65535:
        raise ValueError(f"config [port] must be 1..65535, got {vlm_port}")
    cooldown = _float(vlm_raw, "cooldown_s", 12.0)
    if cooldown < 0.0:
        raise ValueError(f"config [cooldown_s] must be >= 0, got {cooldown}")
    min_conf = _float(vlm_raw, "min_suspicious_conf", 0.5)
    if not 0.0 <= min_conf <= 1.0:
        raise ValueError(f"config [min_suspicious_conf] must be 0..1, got {min_conf}")
    keyframe_mode = _str(vlm_raw, "keyframe_mode", "crop")
    if keyframe_mode not in ("crop", "full"):
        raise ValueError(f"config [keyframe_mode] must be 'crop' or 'full', got {keyframe_mode!r}")
    crop_margin = _float(vlm_raw, "crop_margin", 0.25)
    if not 0.0 <= crop_margin <= 1.0:
        raise ValueError(f"config [crop_margin] must be 0..1, got {crop_margin}")

    clip_seconds = _float(actions_raw, "clip_seconds", 12.0)
    if clip_seconds <= 0:
        raise ValueError(f"config [clip_seconds] must be > 0, got {clip_seconds}")
    clip_fps = _float(actions_raw, "clip_fps", 10.0)
    if clip_fps <= 0:
        raise ValueError(f"config [clip_fps] must be > 0, got {clip_fps}")
    action_timeout = _float(actions_raw, "timeout_s", 10.0)
    if action_timeout <= 0:
        raise ValueError(f"config [actions timeout_s] must be > 0, got {action_timeout}")

    return AppConfig(
        ingest=IngestConfig(
            source=cli.source or _str(ingest_raw, "source", "synthetic"),
            width=_int(ingest_raw, "width", 1280),
            height=_int(ingest_raw, "height", 720),
            fps=_float(ingest_raw, "fps", 30.0),
            jpeg_quality=_int(ingest_raw, "jpeg_quality", 82),
        ),
        ring=RingConfig(
            seconds=cli.ring_seconds or _float(ring_raw, "seconds", 30.0),
            max_bytes=_int(ring_raw, "max_bytes", 512 * 1024 * 1024),
        ),
        gatekeeper=GatekeeperConfig(
            model_path=model_path,
            conf_threshold=cli.conf_threshold or _float(gk_raw, "conf_threshold", 0.35),
            iou_threshold=_float(gk_raw, "iou_threshold", 0.45),
            input_size=_int(gk_raw, "input_size", 640),
            provider=provider,
            sample_fps=cli.sample_fps or _float(gk_raw, "sample_fps", 8.0),
            target_classes=target_classes or (0,),
        ),
        vlm=VlmConfig(
            enabled=(
                cli.vlm_enabled if cli.vlm_enabled is not None else _bool(vlm_raw, "enabled", True)
            ),
            host=vlm_host,
            port=vlm_port,
            model=cli.vlm_model or _str(vlm_raw, "model", "llama3.2-vision"),
            num_ctx=_int(vlm_raw, "num_ctx", 2048),
            temperature=_float(vlm_raw, "temperature", 0.0),
            timeout_s=_float(vlm_raw, "timeout_s", 30.0),
            cooldown_s=cooldown,
            min_suspicious_conf=min_conf,
            keyframe_mode=keyframe_mode,
            crop_margin=crop_margin,
            prompt_file=Path(_str(vlm_raw, "prompt_file", ""))
            if "prompt_file" in vlm_raw
            else None,
        ),
        actions=ActionsConfig(
            enabled=(
                cli.actions_enabled
                if cli.actions_enabled is not None
                else _bool(actions_raw, "enabled", True)
            ),
            lock_session=_bool(actions_raw, "lock_session", True),
            notify=_bool(actions_raw, "notify", True),
            script=cli.actions_script
            or (Path(_str(actions_raw, "script", "")) if "script" in actions_raw else None),
            events_dir=cli.events_dir or Path(_str(actions_raw, "events_dir", "events")),
            clip_seconds=clip_seconds,
            clip_fps=clip_fps,
            key_file=Path(_str(actions_raw, "key_file", "events/encryption.key")),
            timeout_s=action_timeout,
            dry_run=_bool(actions_raw, "dry_run", False),
        ),
    )


def _section(raw: dict[str, object], name: str) -> dict[str, object]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"config section [{name}] must be a table, got {type(value).__name__}")
    return value


def _str(section: dict[str, object], key: str, default: str) -> str:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, str):
        raise ValueError(f"config [{key}] must be a string, got {value!r}")
    return value


def _int(section: dict[str, object], key: str, default: int) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"config [{key}] must be an integer, got {value!r}")
    return value


def _float(section: dict[str, object], key: str, default: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"config [{key}] must be a number, got {value!r}")
    return float(value)


def _bool(section: dict[str, object], key: str, default: bool) -> bool:
    value = section.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"config [{key}] must be a boolean, got {value!r}")
    return value


def _parse_classes(value: object) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,)
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        return tuple(int(p) for p in parts)
    if isinstance(value, (list, tuple)) and all(isinstance(p, int) for p in value):
        return tuple(value)
    raise ValueError(f"target_classes must be a list of COCO class ids, got {value!r}")
