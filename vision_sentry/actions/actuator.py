"""Stage 3 OS-level actions: session lock, desktop alert, user script.

Per-OS degrade: on non-Linux, or when a required binary is missing, the action
no-ops with a logged reason instead of failing the pipeline (headless servers
may lack loginctl / notify-send entirely). `dry_run` logs intent and executes
nothing — used by daemon `--dry-run` and tests. All execution is async
subprocess with a per-action timeout, so no action can stall the event loop.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

_LOCK_BIN = "loginctl"
_NOTIFY_BIN = "notify-send"


@dataclass(frozen=True)
class ActionResult:
    name: str
    ok: bool
    detail: str = ""


class Actuator:
    def __init__(
        self,
        *,
        lock_session: bool = True,
        notify: bool = True,
        script: Path | None = None,
        timeout_s: float = 10.0,
        dry_run: bool = False,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError(f"timeout must be > 0, got {timeout_s}")
        self._lock_session = lock_session
        self._notify = notify
        self._script = script
        self._timeout_s = timeout_s
        self._dry_run = dry_run
        self._linux = sys.platform.startswith("linux")

    def available(self) -> dict[str, bool]:
        """Binary availability probe for `doctor`."""
        return {
            "loginctl": shutil.which(_LOCK_BIN) is not None,
            "notify-send": shutil.which(_NOTIFY_BIN) is not None,
            "script": self._script is not None and self._script.exists(),
        }

    async def execute(self, *, reason: str) -> list[ActionResult]:
        """Run configured actions for a confirmed ALERT. Never raises."""
        if not self._linux:
            return [
                ActionResult(
                    "platform",
                    False,
                    f"non-linux ({sys.platform}): actions degraded to no-op",
                )
            ]
        results: list[ActionResult] = []
        if self._lock_session:
            results.append(
                await self._run(
                    "lock-session", [_LOCK_BIN, "lock-session"], "loginctl lock-session"
                )
            )
        if self._notify:
            results.append(
                await self._run(
                    "notify",
                    [
                        _NOTIFY_BIN,
                        "-u",
                        "critical",
                        "vision-sentry",
                        f"Suspicious activity: {reason[:120]}",
                    ],
                    "notify-send critical alert",
                )
            )
        if self._script is not None:
            if not self._script.exists():
                results.append(ActionResult("script", False, f"script not found: {self._script}"))
            else:
                results.append(
                    await self._run("script", [str(self._script), reason], "user script")
                )
        return results or [ActionResult("none", True, "no actions configured")]

    async def _run(self, name: str, cmd: list[str], label: str) -> ActionResult:
        if self._dry_run:
            return ActionResult(name, True, f"dry-run: would run `{' '.join(cmd)}`")
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(proc.communicate(), timeout=self._timeout_s)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return ActionResult(name, False, f"timed out after {self._timeout_s}s")
        except FileNotFoundError:
            return ActionResult(name, False, f"binary not found: {cmd[0]} (degraded to no-op)")
        if proc.returncode != 0:
            return ActionResult(
                name,
                False,
                f"exit {proc.returncode}: {err.decode(errors='replace')[-160:]}",
            )
        return ActionResult(name, True, out.decode(errors="replace").strip()[:160])
