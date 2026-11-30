"""Stage-3 actuator: dry-run, user script execution, per-OS/binary degrade."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from vision_sentry.actions.actuator import ActionResult, Actuator

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason=(
        "actuators drive Linux-only tooling (loginctl, notify-send, xdg-open) and /bin/sh "
        "scripts; elsewhere every action degrades to a single no-op result"
    ),
)


def _result(results: list[ActionResult], name: str) -> ActionResult:
    for r in results:
        if r.name == name:
            return r
    raise AssertionError(f"no result named {name!r}: {results}")


def test_dry_run_logs_intent() -> None:
    act = Actuator(lock_session=True, notify=True, dry_run=True)
    results = asyncio.run(act.execute(reason="person at door"))
    assert len(results) == 2
    for r in results:
        assert r.ok
        assert "dry-run" in r.detail


def test_script_receives_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / "alert.sh"
    out_file = tmp_path / "out.txt"
    script.write_text('#!/bin/sh\nprintf \'%s\' "$1" > "$OUT"\n', encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setenv("OUT", str(out_file))
    act = Actuator(lock_session=False, notify=False, script=script)
    results = asyncio.run(act.execute(reason="someone at the door"))
    r = _result(results, "script")
    assert r.ok
    assert out_file.read_text(encoding="utf-8") == "someone at the door"


def test_script_nonzero_exit_reported(tmp_path: Path) -> None:
    script = tmp_path / "fail.sh"
    script.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    script.chmod(0o755)
    act = Actuator(lock_session=False, notify=False, script=script)
    results = asyncio.run(act.execute(reason="x"))
    r = _result(results, "script")
    assert not r.ok
    assert "exit 3" in r.detail


def test_script_missing_reported() -> None:
    act = Actuator(lock_session=False, notify=False, script=Path("/nonexistent/script.sh"))
    results = asyncio.run(act.execute(reason="x"))
    r = _result(results, "script")
    assert not r.ok
    assert "not found" in r.detail


def test_no_actions_configured() -> None:
    act = Actuator(lock_session=False, notify=False, script=None)
    results = asyncio.run(act.execute(reason="x"))
    assert len(results) == 1
    assert results[0].name == "none"
    assert results[0].ok


def test_missing_binary_degrades_to_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _raise(*args: object, **kwargs: object) -> object:
        raise FileNotFoundError

    monkeypatch.setattr("vision_sentry.actions.actuator.asyncio.create_subprocess_exec", _raise)
    act = Actuator(lock_session=True, notify=False, script=None)
    results = asyncio.run(act.execute(reason="x"))
    r = _result(results, "lock-session")
    assert not r.ok
    assert "binary not found" in r.detail


def test_non_linux_degrade(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    act = Actuator(lock_session=True, notify=True)
    results = asyncio.run(act.execute(reason="x"))
    assert len(results) == 1
    assert results[0].name == "platform"
    assert not results[0].ok
    assert "no-op" in results[0].detail


def test_available_probes() -> None:
    act = Actuator()
    probes = act.available()
    assert set(probes) == {"loginctl", "notify-send", "script"}


def test_rejects_bad_timeout() -> None:
    with pytest.raises(ValueError, match="timeout"):
        Actuator(timeout_s=0.0)
