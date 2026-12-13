"""Clip inspection helpers: listing, hashes, container check, atomic decrypt."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pytest

from vision_sentry.actions.clips import (
    CLIP_SUFFIX,
    decrypt_clip,
    describe_clip,
    iter_clips,
    looks_like_mp4,
    verify_clip,
)
from vision_sentry.actions.encryptor import CryptoError, Encryptor

_KEY = b"k" * 32
_MP4 = b"0000ftypisom" + b"\x00" * 16


def _clip(events_dir: Path, stamp: str, payload: bytes = _MP4) -> Path:
    events_dir.mkdir(parents=True, exist_ok=True)
    path = events_dir / f"{stamp}-{uuid.uuid4().hex[:8]}{CLIP_SUFFIX}"
    Encryptor(key=_KEY).write_atomic(path, payload)
    return path


def test_iter_clips_sorted_by_stamp(tmp_path: Path) -> None:
    events = tmp_path / "events"
    _clip(events, "20261213T101500Z")
    _clip(events, "20261213T090000Z")
    names = [path.name for path in iter_clips(events)]
    assert names[0] < names[1]
    assert all(name.endswith(CLIP_SUFFIX) for name in names)


def test_iter_clips_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError, match="not found"):
        iter_clips(tmp_path / "nope")


def test_describe_clip_hash_and_size(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "events", "20261213T101500Z")
    info = describe_clip(clip)
    assert info.size_bytes == clip.stat().st_size
    assert info.sha256 == hashlib.sha256(clip.read_bytes()).hexdigest()
    assert info.modified_utc.tzinfo is not None


def test_looks_like_mp4() -> None:
    assert looks_like_mp4(_MP4)
    assert not looks_like_mp4(b"")
    assert not looks_like_mp4(b"0000junk" + b"\x00" * 16)
    assert not looks_like_mp4(b"0000ftyp")  # too short to hold the brand


def test_verify_clip_ok_and_rejects_non_mp4(tmp_path: Path) -> None:
    encryptor = Encryptor(key=_KEY)
    good = _clip(tmp_path / "events", "20261213T101500Z")
    assert verify_clip(encryptor, good) == _MP4
    bad = _clip(tmp_path / "events", "20261213T102000Z", b"not an mp4")
    with pytest.raises(CryptoError, match="not an MP4"):
        verify_clip(encryptor, bad)


def test_decrypt_clip_writes_and_refuses_overwrite(tmp_path: Path) -> None:
    encryptor = Encryptor(key=_KEY)
    clip = _clip(tmp_path / "events", "20261213T101500Z")
    out = tmp_path / "review" / "clip.mp4"
    assert decrypt_clip(encryptor, clip, out) == out
    assert out.read_bytes() == _MP4
    with pytest.raises(CryptoError, match="refusing to overwrite"):
        decrypt_clip(encryptor, clip, out)
    assert decrypt_clip(encryptor, clip, out, force=True) == out
    assert out.read_bytes() == _MP4


def test_decrypt_clip_cleans_tmp_when_replace_fails(tmp_path: Path) -> None:
    encryptor = Encryptor(key=_KEY)
    clip = _clip(tmp_path / "events", "20261213T101500Z")
    blocked = tmp_path / "clip.mp4"
    blocked.mkdir()  # replace onto a directory must fail, and leave no tmp behind
    with pytest.raises(OSError):
        decrypt_clip(encryptor, clip, blocked, force=True)
    assert not list(tmp_path.glob("*.tmp"))
