"""Config: defaults, TOML, CLI precedence, offline guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from vision_sentry.config import CliOverrides, assert_loopback, load_config


def test_defaults() -> None:
    cfg = load_config(None)
    assert cfg.ingest.source == "synthetic"
    assert cfg.ingest.fps == 30.0
    assert cfg.ring.seconds == 30.0
    assert cfg.gatekeeper.provider == "auto"
    assert cfg.gatekeeper.target_classes == (0,)
    assert cfg.gatekeeper.model_path == Path("models/yolov8n.onnx")
    assert cfg.vlm.enabled is True
    assert cfg.vlm.host == "127.0.0.1"
    assert cfg.vlm.port == 11434
    assert cfg.vlm.model == "llama3.2-vision"
    assert cfg.vlm.num_ctx == 2048
    assert cfg.vlm.cooldown_s == 12.0
    assert cfg.vlm.min_suspicious_conf == 0.5
    assert cfg.vlm.keyframe_mode == "crop"
    assert cfg.vlm.prompt_file is None
    assert cfg.actions.enabled is True
    assert cfg.actions.lock_session is True
    assert cfg.actions.notify is True
    assert cfg.actions.script is None
    assert cfg.actions.events_dir == Path("events")
    assert cfg.actions.clip_seconds == 12.0
    assert cfg.actions.clip_fps == 10.0
    assert cfg.actions.key_file == Path("events/encryption.key")
    assert cfg.actions.dry_run is False


def test_toml_override(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text(
        """
[ingest]
source = "rtsp://192.168.1.50:554/stream1"
fps = 15

[ring]
seconds = 45.0

[gatekeeper]
provider = "cpu"
target_classes = [0, 1]
""",
        encoding="utf-8",
    )
    cfg = load_config(conf)
    assert cfg.ingest.source == "rtsp://192.168.1.50:554/stream1"
    assert cfg.ingest.fps == 15.0  # TOML int coerced to float
    assert cfg.ring.seconds == 45.0
    assert cfg.gatekeeper.provider == "cpu"
    assert cfg.gatekeeper.target_classes == (0, 1)


def test_cli_overrides_toml(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text('[ingest]\nsource = "rtsp://cam"\n', encoding="utf-8")
    cli = CliOverrides(source="synthetic", provider="cpu", ring_seconds=60.0)
    cfg = load_config(conf, cli)
    assert cfg.ingest.source == "synthetic"
    assert cfg.gatekeeper.provider == "cpu"
    assert cfg.ring.seconds == 60.0


def test_cli_target_classes_string() -> None:
    cli = CliOverrides(target_classes=(2, 7))
    cfg = load_config(None, cli)
    assert cfg.gatekeeper.target_classes == (2, 7)


def test_invalid_section_type(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text('ingest = "not-a-table"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must be a table"):
        load_config(conf)


def test_invalid_provider(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text('[gatekeeper]\nprovider = "tpu"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="provider"):
        load_config(conf)


def test_vlm_toml_override(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text(
        """
[vlm]
enabled = false
model = "qwen2.5-vl:7b"
num_ctx = 4096
cooldown_s = 20.0
keyframe_mode = "full"
min_suspicious_conf = 0.7
""",
        encoding="utf-8",
    )
    cfg = load_config(conf)
    assert cfg.vlm.enabled is False
    assert cfg.vlm.model == "qwen2.5-vl:7b"
    assert cfg.vlm.num_ctx == 4096
    assert cfg.vlm.cooldown_s == 20.0
    assert cfg.vlm.keyframe_mode == "full"
    assert cfg.vlm.min_suspicious_conf == 0.7


def test_vlm_cli_overrides(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text('[vlm]\nmodel = "llava"\n', encoding="utf-8")
    cli = CliOverrides(vlm_enabled=False, vlm_model="llama3.2-vision:11b")
    cfg = load_config(conf, cli)
    assert cfg.vlm.enabled is False
    assert cfg.vlm.model == "llama3.2-vision:11b"


def test_vlm_host_must_be_loopback(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text('[vlm]\nhost = "8.8.8.8"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="offline guard"):
        load_config(conf)


def test_vlm_invalid_keyframe_mode(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text('[vlm]\nkeyframe_mode = "zoom"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="keyframe_mode"):
        load_config(conf)


def test_vlm_invalid_port(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text("[vlm]\nport = 99999\n", encoding="utf-8")
    with pytest.raises(ValueError, match="port"):
        load_config(conf)


def test_actions_toml_override(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text(
        """
[actions]
enabled = true
lock_session = false
notify = true
script = "/opt/vision-sentry/alert.sh"
events_dir = "/var/lib/vision-sentry/events"
clip_seconds = 8.0
clip_fps = 5.0
dry_run = true
""",
        encoding="utf-8",
    )
    cfg = load_config(conf)
    assert cfg.actions.lock_session is False
    assert cfg.actions.script == Path("/opt/vision-sentry/alert.sh")
    assert cfg.actions.events_dir == Path("/var/lib/vision-sentry/events")
    assert cfg.actions.clip_seconds == 8.0
    assert cfg.actions.clip_fps == 5.0
    assert cfg.actions.dry_run is True


def test_actions_cli_overrides(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text('[actions]\nscript = "/etc/script.sh"\n', encoding="utf-8")
    cli = CliOverrides(
        actions_enabled=False,
        events_dir=Path("/tmp/events"),
        actions_script=Path("/home/me/alert.sh"),
    )
    cfg = load_config(conf, cli)
    assert cfg.actions.enabled is False
    assert cfg.actions.events_dir == Path("/tmp/events")
    assert cfg.actions.script == Path("/home/me/alert.sh")


def test_actions_invalid_clip_seconds(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text("[actions]\nclip_seconds = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="clip_seconds"):
        load_config(conf)


def test_actions_invalid_clip_fps(tmp_path: Path) -> None:
    conf = tmp_path / "vision_sentry.toml"
    conf.write_text("[actions]\nclip_fps = -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="clip_fps"):
        load_config(conf)


def test_missing_config_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("nope.toml"))


def test_loopback_accepts() -> None:
    for host in ("127.0.0.1", "localhost", "::1"):
        assert_loopback(host, "ollama")


def test_loopback_rejects() -> None:
    for host in ("8.8.8.8", "192.168.1.5", "example.com", "10.0.0.1"):
        with pytest.raises(ValueError, match="offline guard"):
            assert_loopback(host, "ollama")
