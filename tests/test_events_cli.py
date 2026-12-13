"""CLI tests for the `events` group: list, verify, decrypt.

Regression guard: management commands must never generate a key. If the key is
missing they fail loudly, because a freshly generated key would orphan every
existing clip.
"""

from __future__ import annotations

import base64
import uuid
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vision_sentry.actions.clips import CLIP_SUFFIX
from vision_sentry.actions.encryptor import Encryptor
from vision_sentry.main import app

runner = CliRunner()
_KEY = b"k" * 32
_MP4 = b"0000ftypisom" + b"\x00" * 16


def _write_key(path: Path, key: bytes = _KEY) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(base64.b64encode(key).decode("ascii") + "\n", encoding="utf-8")
    return path


def _make_clip(events_dir: Path, stamp: str, payload: bytes = _MP4) -> Path:
    events_dir.mkdir(parents=True, exist_ok=True)
    path = events_dir / f"{stamp}-{uuid.uuid4().hex[:8]}{CLIP_SUFFIX}"
    Encryptor(key=_KEY).write_atomic(path, payload)
    return path


def _output_name(clip: Path) -> str:
    return clip.name[: -len(CLIP_SUFFIX)] + ".mp4"


def test_events_group_help_lists_subcommands() -> None:
    result = runner.invoke(app, ["events", "--help"])
    assert result.exit_code == 0
    assert "list" in result.output
    assert "verify" in result.output
    assert "decrypt" in result.output


def test_events_list_sorted_and_hashed(tmp_path: Path) -> None:
    events = tmp_path / "events"
    _make_clip(events, "20261213T101500Z")
    _make_clip(events, "20261213T090000Z")
    result = runner.invoke(app, ["events", "list", "--events-dir", str(events)])
    assert result.exit_code == 0
    assert "2026-12-13 09:00:00 UTC" in result.output
    assert "2026-12-13 10:15:00 UTC" in result.output
    assert result.output.index("09:00:00") < result.output.index("10:15:00")
    assert "2 clip(s)" in result.output


def test_events_list_empty_dir(tmp_path: Path) -> None:
    events = tmp_path / "events"
    events.mkdir()
    result = runner.invoke(app, ["events", "list", "--events-dir", str(events)])
    assert result.exit_code == 0
    assert "no clips" in result.output


def test_events_list_missing_dir_exits_1(tmp_path: Path) -> None:
    result = runner.invoke(app, ["events", "list", "--events-dir", str(tmp_path / "nope")])
    assert result.exit_code == 1
    assert "error:" in result.output
    assert "not found" in result.output


def test_events_list_does_not_need_a_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VISION_SENTRY_KEY", raising=False)
    events = tmp_path / "events"
    _make_clip(events, "20261213T101500Z")
    result = runner.invoke(app, ["events", "list", "--events-dir", str(events)])
    assert result.exit_code == 0


def test_events_verify_ok(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "events", "20261213T101500Z")
    key = _write_key(tmp_path / "events" / "encryption.key")
    result = runner.invoke(
        app, ["events", "verify", str(clip), "--key-file", str(key)]
    )
    assert result.exit_code == 0
    assert "ok" in result.output
    assert "valid MP4" in result.output


def test_events_verify_wrong_key_exits_1(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "events", "20261213T101500Z")
    key = _write_key(tmp_path / "wrong.key", b"j" * 32)
    result = runner.invoke(app, ["events", "verify", str(clip), "--key-file", str(key)])
    assert result.exit_code == 1
    assert "FAIL" in result.output
    assert "decryption failed" in result.output


def test_events_verify_rejects_non_mp4(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "events", "20261213T101500Z", b"not an mp4")
    key = _write_key(tmp_path / "events" / "encryption.key")
    result = runner.invoke(app, ["events", "verify", str(clip), "--key-file", str(key)])
    assert result.exit_code == 1
    assert "not an MP4" in result.output


def test_events_decrypt_writes_mp4(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "events", "20261213T101500Z")
    key = _write_key(tmp_path / "events" / "encryption.key")
    out = tmp_path / "review"
    result = runner.invoke(
        app,
        ["events", "decrypt", str(clip), "--output-dir", str(out), "--key-file", str(key)],
    )
    assert result.exit_code == 0
    written = out / _output_name(clip)
    assert written.suffix == ".mp4"
    assert written.read_bytes() == _MP4


def test_events_decrypt_refuses_overwrite(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "events", "20261213T101500Z")
    key = _write_key(tmp_path / "events" / "encryption.key")
    out = tmp_path / "review"
    base = ["events", "decrypt", str(clip), "--output-dir", str(out), "--key-file", str(key)]
    assert runner.invoke(app, base).exit_code == 0
    second = runner.invoke(app, base)
    assert second.exit_code == 1
    assert "refusing to overwrite" in second.output
    assert (out / _output_name(clip)).read_bytes() == _MP4


def test_events_decrypt_force_overwrites(tmp_path: Path) -> None:
    clip = _make_clip(tmp_path / "events", "20261213T101500Z")
    key = _write_key(tmp_path / "events" / "encryption.key")
    out = tmp_path / "review"
    base = ["events", "decrypt", str(clip), "--output-dir", str(out), "--key-file", str(key)]
    assert runner.invoke(app, base).exit_code == 0
    assert runner.invoke(app, [*base, "--force"]).exit_code == 0
    assert (out / _output_name(clip)).read_bytes() == _MP4


def test_events_decrypt_missing_key_does_not_create_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VISION_SENTRY_KEY", raising=False)
    clip = _make_clip(tmp_path / "events", "20261213T101500Z")
    missing = tmp_path / "no" / "encryption.key"
    out = tmp_path / "review"
    result = runner.invoke(
        app,
        ["events", "decrypt", str(clip), "--output-dir", str(out), "--key-file", str(missing)],
    )
    assert result.exit_code == 1
    assert "key file not found" in result.output
    assert not missing.exists()
    assert not (out / _output_name(clip)).exists()
