"""CLI exit codes. Regression: typer 0.27.2 never maps an int return value to
the process exit code (its `_main` calls `ctx.exit()` unconditionally), so all
error paths must raise `typer.Exit(1)`. These tests pin that contract."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vision_sentry.main import app

runner = CliRunner()


def test_run_missing_model_exits_1() -> None:
    result = runner.invoke(app, ["run", "--model", "/nonexistent/model.onnx"])
    assert result.exit_code == 1
    assert "error:" in result.output


def test_doctor_missing_model_exits_1() -> None:
    result = runner.invoke(app, ["doctor", "--model", "/nonexistent/model.onnx"])
    assert result.exit_code == 1


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="doctor reports the linux-platform check as a hard FAIL elsewhere, so it exits 1 by design",
)
def test_doctor_ok_exits_0() -> None:
    model = Path("models/yolov8n.onnx")
    if not model.exists():
        import pytest

        pytest.skip("model not fetched")
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0


def test_service_generate_stdout_exits_0() -> None:
    result = runner.invoke(app, ["service", "generate"])
    assert result.exit_code == 0
    assert "[Unit]" in result.output
    assert "ExecStart=" in result.output


def test_service_generate_unwritable_exits_1(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    result = runner.invoke(app, ["service", "generate", "--output", str(blocker / "x.service")])
    assert result.exit_code == 1
    assert "error:" in result.output


def test_service_generate_embeds_default_config() -> None:
    result = runner.invoke(app, ["service", "generate"])
    assert "--config /etc/vision-sentry/vision_sentry.toml" in result.output
