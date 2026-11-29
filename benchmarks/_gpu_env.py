"""Shared GPU env helper for benchmarks (WSL CUDA passthrough).

onnxruntime CUDA providers dlopen cublas/cudnn at session creation, and the
dynamic linker only reads LD_LIBRARY_PATH at process start. The nvidia pip
packages install the CUDA 12 runtime into the venv; this helper re-executes
the current process with those lib dirs prepended so `python benchmarks/*.py`
works from a plain shell. No-op on hosts with system CUDA on the loader path.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def ensure_gpu_env() -> None:
    if os.environ.get("_VS_GPU_ENV_SET"):
        return
    site = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
    )
    if not site.is_dir():
        return
    dirs = sorted(str(p) for p in site.glob("*/lib") if p.is_dir())
    if not dirs:
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    merged = ":".join(dirs + ([current] if current else []))
    os.execve(
        sys.executable,
        [sys.executable, *sys.argv],
        dict(os.environ, LD_LIBRARY_PATH=merged, _VS_GPU_ENV_SET="1"),
    )
