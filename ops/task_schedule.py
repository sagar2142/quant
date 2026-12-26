"""When Windows will next start the evening run -- MASTER_PLAN §13.4.

Asked of Task Scheduler rather than worked out from the time it was installed
with. A task that was never registered, or was removed, has no next run, and a
screen that computed one would promise an evening nobody is going to have.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from ops.probe import run_probe

__all__ = ["DAILY_TASK", "TaskState", "task_state"]

DAILY_TASK = "neutron-daily"

#: Prints the task's next start in UTC, or "none" when it is not registered. A
#: machine that cannot be asked prints nothing at all, which is the third answer.
_QUERY = (
    "$t = Get-ScheduledTask -TaskName '{name}' -ErrorAction SilentlyContinue; "
    "if (-not $t) {{ 'none' }} else {{ "
    "$n = ($t | Get-ScheduledTaskInfo).NextRunTime; "
    "if ($n) {{ $n.ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss+00:00') }} else {{ 'idle' }} }}"
)


@dataclass(frozen=True)
class TaskState:
    #: None when this machine has no Task Scheduler to ask, or did not answer.
    installed: bool | None
    next_run: datetime | None = None


def _read(words: str) -> TaskState:
    if not words:
        return TaskState(None)
    if words == "none":
        return TaskState(False)
    try:
        return TaskState(True, datetime.fromisoformat(words))
    except ValueError:
        # Registered, with no start to come: disabled, or past its last trigger.
        return TaskState(True)


def task_state(name: str = DAILY_TASK) -> TaskState:
    """Whether the task exists, and when it starts next. About a second."""
    if not re.fullmatch(r"[a-z-]+", name):
        raise ValueError(f"not a task name: {name!r}")
    query = _QUERY.format(name=name)
    return _read(run_probe(["powershell", "-NoProfile", "-NonInteractive", "-Command", query]))
