#!/usr/bin/env python3
"""Fetch yolov8n.onnx from the ultralytics assets release into models/.

Setup-time network only: the daemon itself never egresses (RULES.md).
No public checksum is published for this artifact, so the downloaded hash is
verified locally and written to a sidecar; pass --expected to pin a hash and
fail on mismatch (TOFU hardening).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.onnx"
_CHUNK = 1 << 20


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("models/yolov8n.onnx"))
    ap.add_argument("--expected", default="", help="pin expected sha256; mismatch fails")
    args = ap.parse_args()

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")

    print(f"downloading {URL}")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(URL, timeout=120) as resp, tmp.open("wb") as fh:
            while chunk := resp.read(_CHUNK):
                digest.update(chunk)
                fh.write(chunk)
    except Exception as exc:  # noqa: BLE001 - report any network failure tersely
        tmp.unlink(missing_ok=True)
        print(f"download failed: {exc!r}", file=sys.stderr)
        return 1

    got = digest.hexdigest()
    if args.expected and got != args.expected.lower():
        tmp.unlink(missing_ok=True)
        print(f"sha256 mismatch: got {got}, expected {args.expected}", file=sys.stderr)
        return 1

    tmp.replace(output)
    sidecar = output.with_name(output.name + ".sha256")
    sidecar.write_text(got + "\n")
    print(f"ok: {output} ({output.stat().st_size / 1e6:.1f} MB) sha256={got}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
