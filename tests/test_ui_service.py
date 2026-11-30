"""Phase-4 systemd unit generator: rendering, embedding, file output."""

from __future__ import annotations

from pathlib import Path

from vision_sentry.ui.service import (
    DEFAULT_CONFIG,
    DEFAULT_EVENTS_DIR,
    ServiceSpec,
    generate_unit_file,
    parse_extra_args,
    render_unit,
)

_EXE = Path("/opt/vision-sentry/.venv/bin/vision-sentry")


def test_render_defaults() -> None:
    unit = render_unit(ServiceSpec(executable=_EXE))
    assert "[Unit]" in unit and "[Service]" in unit and "[Install]" in unit
    assert "Description=vision-sentry" in unit
    assert "After=network-online.target" in unit
    assert "Wants=network-online.target" in unit
    assert (
        f"ExecStart={_EXE.as_posix()} run --config {DEFAULT_CONFIG.as_posix()}"
        f" --events-dir {DEFAULT_EVENTS_DIR.as_posix()}" in unit
    )
    assert "User=root" in unit
    assert "Restart=on-failure" in unit
    assert "RestartSec=5" in unit
    assert "NoNewPrivileges=true" in unit
    assert "PrivateTmp=true" in unit
    assert "ProtectSystem=full" in unit
    assert f"ReadWritePaths={DEFAULT_EVENTS_DIR.as_posix()}" in unit
    assert "WantedBy=multi-user.target" in unit


def test_render_custom_spec() -> None:
    spec = ServiceSpec(
        executable=_EXE,
        config=Path("/etc/custom.toml"),
        events_dir=Path("/srv/events"),
        user="vision-sentry",
        restart_sec=10,
        extra_args=("--no-vlm", "--provider", "cpu"),
        env_file=Path("/etc/vision-sentry/env"),
    )
    unit = render_unit(spec)
    assert (
        "ExecStart=/opt/vision-sentry/.venv/bin/vision-sentry run --config /etc/custom.toml --events-dir /srv/events --no-vlm --provider cpu"
        in unit
    )
    assert "User=vision-sentry" in unit
    assert "RestartSec=10" in unit
    assert "EnvironmentFile=-/etc/vision-sentry/env" in unit  # absent file -> tolerated


def test_render_env_file_prefix_when_absent(tmp_path: Path) -> None:
    missing = tmp_path / "nope.env"
    unit = render_unit(ServiceSpec(executable=_EXE, env_file=missing))
    assert f"EnvironmentFile=-{missing.as_posix()}" in unit  # "-" tolerates absence


def test_generate_writes_file(tmp_path: Path) -> None:
    output = tmp_path / "units" / "vision-sentry.service"
    unit = generate_unit_file(ServiceSpec(executable=_EXE), output)
    assert output.read_text(encoding="utf-8") == unit
    assert output.parent.is_dir()


def test_parse_extra_args() -> None:
    assert parse_extra_args("--no-vlm --no-actions") == ("--no-vlm", "--no-actions")
    assert parse_extra_args("--vlm-model 'qwen2.5-vl:7b'") == ("--vlm-model", "qwen2.5-vl:7b")
    assert parse_extra_args(None) == ()
    assert parse_extra_args("") == ()
