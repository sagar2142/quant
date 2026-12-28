"""Asking the machine about itself — MASTER_PLAN §M10.

One helper, shared by the CPU/memory probe and the GPU probe. It lives apart
from both so that neither has to import the other: they ask different
questions of the same operating system, and a cycle between them would exist
only because they happen to shell out the same way.
"""

from __future__ import annotations

import shutil
import subprocess

__all__ = ["run_probe"]


def run_probe(command: list[str], timeout: int = 15) -> str:
    """Run a probe and return its output, or an empty string.

    The executable is resolved to a full path first. A bare name is looked up
    in `PATH` at exec time, which on a shared machine is a path an attacker can
    prepend to — and this module runs on an operator's workstation, so the
    lookup happens here where it can be seen.
    """
    resolved = shutil.which(command[0])
    if resolved is None:
        return ""
    try:
        completed = subprocess.run(  # noqa: S603 - resolved path, fixed arguments
            [resolved, *command[1:]],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip()
