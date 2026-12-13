"""AES-256-GCM event clip encryption (RULES.md: AES-256, not Fernet's AES-128).

Key sources, in priority order:
  1. explicit `key` bytes (tests, embedded config)
  2. `VISION_SENTRY_KEY` env var holding base64 of the 32-byte key
  3. key file (auto-generated with 0600 perms if missing)

Encryption happens fully in RAM; the only disk I/O is the final atomic write
of the `.enc` clip (tmp file + fsync + rename, so a crash never leaves a
half-written clip). Nonce (96-bit) is prepended to the ciphertext.
"""

from __future__ import annotations

import base64
import binascii
import os
import secrets
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

KEY_ENV_VAR = "VISION_SENTRY_KEY"
_KEY_LEN = 32  # AES-256
_NONCE_LEN = 12  # GCM standard nonce
_TAG_LEN = 16


class CryptoError(RuntimeError):
    """Key material or payload problem; message is user-actionable."""


def _validate(key: bytes) -> None:
    if len(key) != _KEY_LEN:
        raise CryptoError(f"AES-256 requires a 32-byte key, got {len(key)} bytes")


def generate_key() -> bytes:
    return secrets.token_bytes(_KEY_LEN)


def _decode_base64(raw: str, what: str) -> bytes:
    try:
        return base64.b64decode(raw.strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise CryptoError(f"{what} is not valid base64") from exc


def load_key(
    *,
    key: bytes | None = None,
    env_var: str = KEY_ENV_VAR,
    key_file: Path | None = None,
    create_if_missing: bool = True,
) -> bytes:
    """Resolve the AES-256 key per the priority chain above.

    With create_if_missing=False a missing key file is an error instead of an
    implicit new key, so read-only operations (verify/decrypt) cannot orphan
    existing clips by generating a replacement.
    """
    if key is not None:
        _validate(key)
        return key
    raw = os.environ.get(env_var)
    if raw:
        resolved = _decode_base64(raw, f"env {env_var}")
        _validate(resolved)
        return resolved
    if key_file is not None:
        if key_file.exists():
            resolved = _decode_base64(key_file.read_text(encoding="utf-8"), f"key file {key_file}")
            _validate(resolved)
            return resolved
        if not create_if_missing:
            raise CryptoError(
                f"key file not found: {key_file} (refusing to generate one for this operation)"
            )
        resolved = generate_key()
        _persist_key_file(key_file, resolved)
        return resolved
    raise CryptoError(
        f"no encryption key: pass key=, set env {env_var}, or configure [actions] key_file"
    )


def _persist_key_file(path: Path, key: bytes) -> None:
    """Write base64 key via tmp + chmod 0600 + rename (never a partial file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(base64.b64encode(key) + b"\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


class Encryptor:
    """AES-256-GCM seal/unseal plus atomic encrypted file writes."""

    def __init__(
        self,
        *,
        key: bytes | None = None,
        env_var: str = KEY_ENV_VAR,
        key_file: Path | None = None,
        create_key: bool = True,
    ) -> None:
        self._aead = AESGCM(
            load_key(
                key=key,
                env_var=env_var,
                key_file=key_file,
                create_if_missing=create_key,
            )
        )
        self._key_file = key_file

    @property
    def key_file(self) -> Path | None:
        return self._key_file

    def encrypt(self, data: bytes) -> bytes:
        nonce = secrets.token_bytes(_NONCE_LEN)
        return nonce + self._aead.encrypt(nonce, data, None)

    def decrypt(self, blob: bytes) -> bytes:
        if len(blob) < _NONCE_LEN + _TAG_LEN:
            raise CryptoError("payload too short to be a valid AES-GCM clip")
        nonce, ciphertext = blob[:_NONCE_LEN], blob[_NONCE_LEN:]
        try:
            return self._aead.decrypt(nonce, ciphertext, None)
        except CryptoError:
            raise
        except Exception as exc:  # cryptography.exceptions.InvalidTag
            raise CryptoError("decryption failed: wrong key or corrupted clip") from exc

    def write_atomic(self, path: Path, data: bytes) -> None:
        """Encrypt `data` and atomically write the `.enc` clip to `path`."""
        blob = self.encrypt(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
