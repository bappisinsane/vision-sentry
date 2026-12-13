"""Encrypted event clip management: listing, integrity check, decryption.

EventDispatcher writes `<UTC stamp>-<8 hex>.mp4.enc` blobs; each is AES-256-GCM
over an MP4 with a 96-bit nonce prefix (see actions/encryptor.py). This module
is the inspection counterpart to the write path: it never modifies the events
dir and, unlike the daemon, never generates a key. A management command that
silently created a new key would orphan every existing clip, so missing key
material is a hard error.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .encryptor import CryptoError, Encryptor

CLIP_SUFFIX = ".mp4.enc"
_STAMP_RE = re.compile(r"^(\d{8}T\d{6})Z-[0-9a-f]{8}\.mp4\.enc$")
_MP4_BRAND_OFFSET = 4
_MP4_BRAND = b"ftyp"  # ISO-BMFF brand, present in every MP4 at offset 4
_HASH_CHUNK = 1 << 20


@dataclass(frozen=True)
class ClipInfo:
    """Summary of one clip: safe to print, cheap to hold in memory."""

    path: Path
    size_bytes: int
    modified_utc: datetime
    sha256: str

    @property
    def stamp(self) -> str:
        """UTC recording time from the filename, or the raw stem if unparseable."""
        match = _STAMP_RE.match(self.path.name)
        if match is None:
            return self.path.name[: -len(CLIP_SUFFIX)]
        return datetime.strptime(match.group(1), "%Y%m%dT%H%M%S").strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )


def iter_clips(events_dir: Path) -> list[Path]:
    """Return clip paths in chronological order (filename stamps are UTC)."""
    if not events_dir.is_dir():
        raise NotADirectoryError(f"events directory not found: {events_dir}")
    return sorted(p for p in events_dir.glob(f"*{CLIP_SUFFIX}") if p.is_file())


def describe_clip(path: Path) -> ClipInfo:
    """Hash one clip (streamed, so large clips stay cheap)."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    stat = path.stat()
    return ClipInfo(
        path=path,
        size_bytes=size,
        modified_utc=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
        sha256=digest.hexdigest(),
    )


def looks_like_mp4(data: bytes) -> bool:
    """ISO-BMFF check: the ftyp brand sits at offset 4 in every MP4."""
    return len(data) >= 12 and data[_MP4_BRAND_OFFSET : _MP4_BRAND_OFFSET + 4] == _MP4_BRAND


def verify_clip(encryptor: Encryptor, path: Path) -> bytes:
    """Decrypt a clip and validate its container; raises CryptoError on failure."""
    plain = encryptor.decrypt(path.read_bytes())
    if not looks_like_mp4(plain):
        raise CryptoError(f"{path.name}: decrypted payload is not an MP4 (missing ftyp brand)")
    return plain


def decrypt_clip(
    encryptor: Encryptor,
    clip: Path,
    out_path: Path,
    *,
    force: bool = False,
) -> Path:
    """Decrypt `clip` to `out_path` atomically; refuses to overwrite unless force."""
    if out_path.exists() and not force:
        raise CryptoError(f"refusing to overwrite {out_path} (pass --force to replace it)")
    plain = verify_clip(encryptor, clip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        tmp.write_bytes(plain)
        tmp.replace(out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out_path
