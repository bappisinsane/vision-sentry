"""Prompt template loading + structured scene rendering for the VLM reasoner.

Template resolution order:
  1. explicit path from config (vlm.prompt_file)
  2. `prompts/security_eval.tmpl` relative to cwd  (PHASES.md spec path; dev runs)
  3. bundled package resource (installed wheels)

Placeholders use string.Template `$name` syntax so JSON braces in the
template body need no escaping.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from string import Template

from ..state import Detection

_REPO_TEMPLATE = Path("prompts/security_eval.tmpl")
_BUNDLED_PACKAGE = "vision_sentry.vlm.prompts"
_BUNDLED_FILE = "security_eval.tmpl"


def load_prompt_template(explicit: Path | None = None) -> str:
    """Return the security-evaluation template text (see module docstring)."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"prompt template not found: {explicit}")
        return explicit.read_text(encoding="utf-8")
    if _REPO_TEMPLATE.exists():
        return _REPO_TEMPLATE.read_text(encoding="utf-8")
    try:
        bundled = resources.files(_BUNDLED_PACKAGE).joinpath(_BUNDLED_FILE)
    except (ModuleNotFoundError, FileNotFoundError) as exc:
        raise FileNotFoundError(
            "security_eval.tmpl not found: check prompts/ or the installed package data"
        ) from exc
    return bundled.read_text(encoding="utf-8")


def render_security_prompt(template: str, *, scene: str) -> str:
    """Fill the $objects placeholder. Unknown placeholders are an error."""
    return Template(template).substitute(objects=scene)


def describe_scene(detections: Sequence[Detection], width: int, height: int) -> str:
    """Human-readable summary of what Stage 1 flagged, for the prompt.

    Example: "2 person(s), conf 0.91-0.55, covering ~34% of frame" plus
    per-class tallies when several classes are present.
    """
    if not detections:
        return "no target objects"
    frame_area = max(width * height, 1)
    by_class: dict[int, list[Detection]] = {}
    for det in detections:
        by_class.setdefault(det.class_id, []).append(det)
    parts: list[str] = []
    for class_id, group in sorted(by_class.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        name = group[0].class_name or f"class {class_id}"
        confs = sorted(d.confidence for d in group)
        area = sum(max(d.x2 - d.x1, 0.0) * max(d.y2 - d.y1, 0.0) for d in group)
        conf_range = f"{confs[0]:.2f}" if len(confs) == 1 else f"{confs[0]:.2f}-{confs[-1]:.2f}"
        parts.append(
            f"{len(group)} {name}(s), conf {conf_range}, covering ~{area / frame_area * 100:.0f}% of frame"
        )
    return "; ".join(parts)
