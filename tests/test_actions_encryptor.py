"""AES-256-GCM encryptor: roundtrip, key resolution chain, atomic writes."""

from __future__ import annotations

import stat
import sys
from pathlib import Path

import pytest

from vision_sentry.actions.encryptor import CryptoError, Encryptor, generate_key

_KEY = b"k" * 32


def test_roundtrip() -> None:
    enc = Encryptor(key=_KEY)
    blob = enc.encrypt(b"mp4-bytes")
    assert blob != b"mp4-bytes"
    assert enc.decrypt(blob) == b"mp4-bytes"


def test_nonce_is_random_per_encrypt() -> None:
    enc = Encryptor(key=_KEY)
    assert enc.encrypt(b"same") != enc.encrypt(b"same")


def test_wrong_key_fails() -> None:
    blob = Encryptor(key=_KEY).encrypt(b"secret")
    with pytest.raises(CryptoError, match="decryption failed"):
        Encryptor(key=b"j" * 32).decrypt(blob)


def test_short_payload_rejected() -> None:
    with pytest.raises(CryptoError, match="too short"):
        Encryptor(key=_KEY).decrypt(b"tiny")


def test_short_key_rejected() -> None:
    with pytest.raises(CryptoError, match="32-byte"):
        Encryptor(key=b"short")


def test_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import base64

    monkeypatch.setenv("VISION_SENTRY_KEY", base64.b64encode(_KEY).decode("ascii"))
    enc = Encryptor()
    assert enc.decrypt(enc.encrypt(b"x")) == b"x"


def test_key_from_env_invalid_base64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISION_SENTRY_KEY", "not-base64!!")
    with pytest.raises(CryptoError, match="base64"):
        Encryptor()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="POSIX file modes (0600) are not enforced outside Linux",
)
def test_key_file_generated_with_0600(tmp_path: Path) -> None:
    key_file = tmp_path / "events" / "encryption.key"
    enc = Encryptor(key_file=key_file)
    assert key_file.exists()
    mode = stat.S_IMODE(key_file.stat().st_mode)
    assert mode == 0o600
    # a second Encryptor reuses the persisted key and can decrypt
    enc2 = Encryptor(key_file=key_file)
    assert enc2.decrypt(enc.encrypt(b"clip")) == b"clip"


def test_key_file_no_dot_tmp_leftover(tmp_path: Path) -> None:
    key_file = tmp_path / "key.bin"
    Encryptor(key_file=key_file)
    assert not list(tmp_path.glob("*.tmp"))


def test_key_file_invalid_content(tmp_path: Path) -> None:
    key_file = tmp_path / "key.bin"
    key_file.write_text("garbage", encoding="utf-8")
    with pytest.raises(CryptoError, match="base64"):
        Encryptor(key_file=key_file)


def test_no_key_anywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VISION_SENTRY_KEY", raising=False)
    with pytest.raises(CryptoError, match="no encryption key"):
        Encryptor()


def test_write_atomic_roundtrip(tmp_path: Path) -> None:
    enc = Encryptor(key=_KEY)
    path = tmp_path / "events" / "clip.mp4.enc"
    enc.write_atomic(path, b"mp4-bytes")
    assert path.read_bytes() != b"mp4-bytes"
    assert enc.decrypt(path.read_bytes()) == b"mp4-bytes"
    assert not list(tmp_path.glob("*.tmp"))


def test_generate_key_length() -> None:
    assert len(generate_key()) == 32
