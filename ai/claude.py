"""Asking Claude one question, and getting back one checked answer -- MASTER_PLAN §3.2.

Runs the Claude Code program that is installed and signed in on this machine, so
there is no key to keep. Each question is a new process that remembers nothing.

**What it can reach is decided here, not in the question.** Every tool is off
except searching the web: it cannot read a file, run a command or open an
address. It starts in an empty folder with this system's settings taken out of
its environment, so the most a misleading web page can do is change the words
that come back, and those are checked against a fixed shape.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["MODEL", "Answer", "NoAnswerError", "Question", "ask", "find_program"]

MODEL = "claude-opus-5-6"

#: Long enough for a couple of dozen searches. An evening run waits for this.
TIMEOUT_SECONDS = 900

#: At list prices. A question that wanders stops here.
MOST_DOLLARS = "3"

#: Settings the answer has no use for. Taken out by prefix, so one added later
#: is left out without anybody remembering to.
PRIVATE_PREFIXES = ("NEUTRON_", "GROWW_", "KITE_", "MONGODB_", "ALPACA_")

#: Named here so a test can change it without changing `os.name`, which decides
#: what kind of path the whole process makes.
ON_WINDOWS = os.name == "nt"

#: Where npm puts the program, from the folder its launcher is in. The launcher
#: is a batch file, and those mangle an argument with a line break in it.
NPM_PROGRAM = Path("node_modules/@anthropic-ai/claude-code/bin/claude.exe")

#: How much of a complaint is worth repeating in a log.
COMPLAINT_LENGTH = 300


class NoAnswerError(Exception):
    """Claude was not asked, or did not answer in the shape asked for."""


@dataclass(frozen=True)
class Question:
    #: Who it is and what counts as an answer.
    role: str
    #: The facts, and what is being asked about them.
    text: str
    #: JSON schema of the answer.
    shape: dict[str, Any]


@dataclass(frozen=True)
class Answer:
    data: dict[str, Any]
    searches: int
    #: What it would cost at list prices. A subscription is not billed this.
    list_price: float


def find_program() -> str:
    """The Claude Code program, as something that can be started directly."""
    found = shutil.which("claude")
    if found is None:
        raise NoAnswerError("Claude Code is not installed on this machine")
    if not ON_WINDOWS or found.lower().endswith(".exe"):
        return found
    program = Path(found).parent / NPM_PROGRAM
    if not program.is_file():
        raise NoAnswerError(f"found {found}, but not the program it starts")
    return str(program)


def _arguments(program: str, question: Question) -> list[str]:
    return [
        program,
        "--print",
        *("--model", MODEL),
        *("--effort", "medium"),
        *("--output-format", "json"),
        *("--json-schema", json.dumps(question.shape)),
        *("--system-prompt", question.role),
        *("--tools", "WebSearch"),
        *("--allowedTools", "WebSearch"),
        *("--permission-prompts", "none"),
        *("--max-budget-usd", MOST_DOLLARS),
        "--safe-mode",
        "--restricted",
        "--strict-mcp-config",
        "--no-session-persistence",
    ]


def _environment() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.upper().startswith(PRIVATE_PREFIXES)}


def ask(question: Question, timeout: float = TIMEOUT_SECONDS) -> Answer:
    """Put one question and wait for the answer.

    Raises:
        NoAnswerError: for every way of not getting one. The caller carries on
            without an opinion, so it needs the reason and not the kind.
    """
    program = find_program()
    with tempfile.TemporaryDirectory(prefix="neutron-ai-") as empty:
        try:
            done = subprocess.run(  # noqa: S603 - resolved path, no shell
                _arguments(program, question),
                input=question.text,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                cwd=empty,
                env=_environment(),
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise NoAnswerError(f"no answer within {timeout:.0f} seconds") from exc
        except OSError as exc:
            raise NoAnswerError(f"could not start Claude Code: {exc}") from exc
    return _read(done.stdout, done.stderr)


def _read(output: str, complaint: str) -> Answer:
    try:
        reply = json.loads(output)
    except json.JSONDecodeError as exc:
        words = (output or complaint).strip()[:COMPLAINT_LENGTH]
        raise NoAnswerError(f"Claude Code answered with: {words or 'nothing'}") from exc
    if not isinstance(reply, dict):
        raise NoAnswerError("Claude Code answered in a form this does not know")
    data = reply.get("structured_output")
    if reply.get("is_error") or not isinstance(data, dict):
        words = str(reply.get("result") or reply.get("subtype") or "no reason given")
        raise NoAnswerError(f"Claude did not answer: {words[:COMPLAINT_LENGTH]}")
    return Answer(
        data=data,
        searches=_searches(reply),
        list_price=float(reply.get("total_cost_usd") or 0),
    )


def _searches(reply: dict[str, Any]) -> int:
    """Counted per model: searches are run by a smaller one than answers."""
    models = reply.get("modelUsage")
    if not isinstance(models, dict):
        return 0
    return sum(int(used.get("webSearchRequests") or 0) for used in models.values())
