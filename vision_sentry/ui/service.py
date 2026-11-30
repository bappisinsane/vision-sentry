"""systemd service unit generator for headless daemon-on-boot deployment.

Produces a hardened unit: dedicated events dir, read-only system paths, no new
privileges, restart-on-failure. Defaults target an appliance layout
(/etc/vision-sentry config, /var/lib/vision-sentry/events) so the generated
unit is self-consistent with the `run --config ... --events-dir ...` args it
embeds.
"""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = Path("/etc/vision-sentry/vision_sentry.toml")
DEFAULT_EVENTS_DIR = Path("/var/lib/vision-sentry/events")
DEFAULT_UNIT = Path("/etc/systemd/system/vision-sentry.service")


@dataclass(frozen=True)
class ServiceSpec:
    description: str = "vision-sentry local multimodal security daemon"
    executable: Path | None = None  # default: <sys.prefix>/bin/vision-sentry
    config: Path | None = DEFAULT_CONFIG
    events_dir: Path = DEFAULT_EVENTS_DIR
    user: str = "root"
    restart: str = "on-failure"
    restart_sec: int = 5
    extra_args: tuple[str, ...] = ()
    env_file: Path | None = None  # EnvironmentFile (optional, "-" prefix when absent)
    working_dir: Path | None = None  # default: <executable parent>/..


def default_executable() -> Path:
    return Path(sys.prefix) / "bin" / "vision-sentry"


def render_unit(spec: ServiceSpec) -> str:
    """Render a systemd unit file. No shell quoting needed: args are embedded
    verbatim (systemd splits ExecStart on whitespace, like a shell). Paths are
    rendered POSIX-style: the unit is consumed by systemd even when it is
    generated from another platform (e.g. a cross-deploy from Windows)."""
    exe = spec.executable or default_executable()
    args = ["run"]
    if spec.config is not None:
        args += ["--config", spec.config.as_posix()]
    args += ["--events-dir", spec.events_dir.as_posix()]
    args += list(spec.extra_args)

    unit: list[str] = []
    unit.append("[Unit]")
    unit.append(f"Description={spec.description}")
    unit.append("After=network-online.target")
    unit.append("Wants=network-online.target")
    unit.append("")
    unit.append("[Service]")
    unit.append("Type=simple")
    unit.append(f"User={spec.user}")
    unit.append(f"ExecStart={exe.as_posix()} {' '.join(args)}")
    if spec.env_file is not None:
        prefix = "-" if not spec.env_file.exists() else ""
        unit.append(f"EnvironmentFile={prefix}{spec.env_file.as_posix()}")
    unit.append(f"Restart={spec.restart}")
    unit.append(f"RestartSec={spec.restart_sec}")
    unit.append("NoNewPrivileges=true")
    unit.append("PrivateTmp=true")
    unit.append("ProtectSystem=full")
    unit.append(f"ReadWritePaths={spec.events_dir.as_posix()}")
    if spec.working_dir is not None:
        unit.append(f"WorkingDirectory={spec.working_dir.as_posix()}")
    unit.append("")
    unit.append("[Install]")
    unit.append("WantedBy=multi-user.target")
    return "\n".join(unit) + "\n"


def generate_unit_file(spec: ServiceSpec, output: Path | None = None) -> str:
    """Render and (optionally) write the unit; returns the unit text."""
    unit = render_unit(spec)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(unit, encoding="utf-8")
    return unit


def parse_extra_args(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    try:
        return tuple(shlex.split(raw))
    except ValueError:
        return ()
