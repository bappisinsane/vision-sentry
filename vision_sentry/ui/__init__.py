"""Phase 4: Rich live dashboard + systemd service unit generator."""

from .dashboard import Dashboard, vram_usage
from .service import (
    DEFAULT_CONFIG,
    DEFAULT_EVENTS_DIR,
    DEFAULT_UNIT,
    ServiceSpec,
    generate_unit_file,
    parse_extra_args,
    render_unit,
)

__all__ = [
    "DEFAULT_CONFIG",
    "DEFAULT_EVENTS_DIR",
    "DEFAULT_UNIT",
    "Dashboard",
    "ServiceSpec",
    "generate_unit_file",
    "parse_extra_args",
    "render_unit",
    "vram_usage",
]
