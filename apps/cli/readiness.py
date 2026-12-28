"""Live-readiness checklist — MASTER_PLAN §M11, PDF §40.

    python -m apps.cli.readiness

The final build checklist, executable rather than ticked by hand. Items the
machine can verify are verified; items only a human can attest to are printed
as an explicit attestation list, because a checkbox nobody read is worse than
no checkbox.

**This does not authorise live trading.** It reports whether the mechanical
preconditions hold. The decision to deploy capital is yours, it belongs after
legal and tax advice (§32), and it should follow months of paper trading — not
a green console output.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from apps.cli.daily import held_sessions
from core.config import settings
from ops.attestations import AttestationStore, slug_for
from ops.schedule import feed_named

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str

    def format(self) -> str:
        mark = "PASS" if self.passed else "FAIL"
        return f"  [{mark}] {self.name:<38} {self.detail}"


def _run(command: list[str]) -> tuple[bool, str]:
    try:
        result = subprocess.run(  # noqa: S603 — fixed commands, no user input
            command,
            cwd=REPO,
            capture_output=True,
            # Named, because the default is the console's own code page. A tool
            # that prints one character outside it took the whole checklist
            # down with an error about decoding.
            encoding="utf-8",
            errors="replace",
            timeout=900,
            # A failing check is the answer, not an exception: the checklist
            # reports every result rather than aborting on the first failure.
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return False, f"could not run: {exc}"
    lines = (result.stdout + result.stderr).strip().splitlines()
    return result.returncode == 0, lines[-1][:80] if lines else "(no output)"


def machine_checks() -> list[Check]:
    """Everything verifiable without a human."""
    python = str(REPO / ".venv" / "Scripts" / "python.exe")
    if not Path(python).exists():
        python = sys.executable

    checks: list[Check] = []

    ok, detail = _run([python, "-m", "pytest", "-q"])
    checks.append(Check("test suite green", ok, detail))

    ok, detail = _run([python, "-m", "mypy", "core", "data", "quant", "engine", "trading"])
    checks.append(Check("types strict", ok, detail))

    ok, detail = _run([python, "-m", "tools.lints"])
    checks.append(Check("project lints clean", ok, detail))

    ok, _ = _run([str(REPO / ".venv" / "Scripts" / "lint-imports.exe")])
    checks.append(
        Check(
            "architecture boundaries",
            ok,
            "research cannot import trading; AI cannot reach secrets",
        )
    )

    ok, detail = _run([python, "-m", "pytest", "-m", "regression", "-q"])
    checks.append(Check("backtest regression pinned", ok, detail))

    # Live must be default-off. A checklist run that finds it already enabled is
    # itself a finding.
    checks.append(
        Check(
            "live disabled by default",
            not settings.live_enabled,
            f"NEUTRON_LIVE_ENABLED={settings.live_enabled}",
        )
    )

    runbooks = REPO / "ops" / "runbooks"
    required = {
        "reconciliation_break.md",
        "data_outage.md",
        "risk_breach.md",
        "kill_switch.md",
        "drawdown.md",
    }
    present = {p.name for p in runbooks.glob("*.md")} if runbooks.exists() else set()
    missing = required - present
    checks.append(
        Check(
            "runbooks written",
            not missing,
            "all present" if not missing else f"missing {sorted(missing)}",
        )
    )

    env_file = REPO / ".env"
    gitignore = (REPO / ".gitignore").read_text(encoding="utf-8")
    checks.append(
        Check(
            "secrets not committable",
            ".env" in gitignore,
            ".env is gitignored" + ("" if env_file.exists() else " (not yet created)"),
        )
    )

    return checks


#: Consecutive clean reconciliations the M9 gate asks for. One clean day proves
#: nothing; a run of them is the claim worth making.
RECONCILED_STREAK = 10

#: Sessions the M9 gate asks for: six weeks of trading, five days a week.
M9_SESSIONS = 30


def continuity_check(traded: set[date], held: list[date]) -> Check:
    """Six weeks *continuous*, which is what §M9 asks for.

    This counted rows. Thirty-four cycles read 34/30 and passed, spread over
    seventy-two sessions with more missed than traded -- a strategy observed on
    the evenings the laptop happened to be open, which is not the six weeks the
    gate is about.
    """
    window = sorted(held)[-M9_SESSIONS:]
    done = sum(1 for session in window if session in traded)
    if len(window) < M9_SESSIONS:
        detail = f"only {len(window)} sessions in the lake to measure against"
    else:
        detail = f"{done} of the last {M9_SESSIONS} sessions traded; {len(traded)} cycles in all"
    return Check("paper run: six weeks without a gap", done >= M9_SESSIONS, detail)


def operational_checks() -> list[Check]:
    """How far the run has actually got — MASTER_PLAN §M9.

    **Reported apart from the code gates, and not counted with them.** These
    measure a run in progress rather than a defect: "you have traded six of
    thirty sessions" is the expected state for weeks, and folding it into the
    mechanical result would leave the checklist red throughout. A checklist
    that is always red is one nobody reads, which is the failure the
    attestation section was written to avoid in the first place.

    They were human attestations until the log could answer them. Both now
    have a field behind them, so neither needs a person to vouch for it.
    """
    from trading.paper.state import PaperStateStore  # noqa: PLC0415 - trading layer

    rows = PaperStateStore(REPO / "paper").equity_history()
    checks: list[Check] = []

    traded = {date.fromisoformat(str(row["session"])[:10]) for row in rows if row.get("session")}
    checks.append(continuity_check(traded, held_sessions(feed_named("nse"), settings.lake)))

    # Counted from the end backwards: the question is whether the books agree
    # *now* and have agreed since, not whether they ever managed a run of ten.
    # `None` breaks the streak rather than extending it -- a cycle that could
    # not reconcile has not reconciled cleanly.
    streak = 0
    for row in reversed(rows):
        if row.get("reconciled") is not True:
            break
        streak += 1
    unrecorded = sum(1 for row in rows if "reconciled" not in row)
    detail = f"{streak}/{RECONCILED_STREAK} consecutive clean"
    if unrecorded:
        detail += f"; {unrecorded} cycle(s) predate the record"
    checks.append(Check("reconciliation clean run", streak >= RECONCILED_STREAK, detail))

    return checks


#: How long an attestation counts for, by slug.
#:
#: Only the items whose wording carries a period are here. "Kill switch tested
#: this month" is a claim about the last few weeks and means nothing older than
#: that; "legal advice obtained" does not expire on a timer, and inventing one
#: would manufacture a red line nobody agreed to.
ATTESTATION_VALIDITY = {
    "kill-switch-tested-this-month": 31,
}

#: Things no test can establish. Printed for explicit attestation, with the
#: reason each one matters, because an unread checkbox is worse than none.
HUMAN_ATTESTATIONS = [
    (
        "Legal and tax advice obtained",
        "Proprietary trading of own capital via a broker API is generally fine in "
        "India, but confirm it for your structure before deploying (§32).",
    ),
    (
        "Equity tax position understood",
        "STCG/LTCG treatment, turnover-based audit thresholds, and whether your "
        "activity is business income or capital gains. The answer changes what "
        "you owe on the same P&L (§32).",
    ),
    (
        "Broker terms and market-data licence reviewed",
        "API terms, rate limits and redistribution rules for anything you store.",
    ),
    (
        "Paper-vs-backtest drift explained",
        "The single most informative metric the system produces (§35). "
        "Unexplained drift means the backtest is not describing reality.",
    ),
    (
        "Kill switch tested this month",
        "An untested kill switch is not a kill switch (§8).",
    ),
    (
        "Drawdown ladder numbers pre-committed in writing",
        "Decided while calm. They are not negotiable during a drawdown.",
    ),
    (
        "Initial capital is tuition-sized",
        "An amount whose total loss changes nothing in your life (§M12).",
    ),
    (
        "At least one strategy passed the full 12-check gauntlet",
        "Including the locked out-of-sample test, touched once, ever (§5.3).",
    ),
    (
        "Independent review of that strategy completed",
        "Re-read your own gauntlet output as a sceptic. Try to break it.",
    ),
]


def print_attestations() -> list[str]:
    """Print the human section and return what is still outstanding.

    Three states, not one box: never attested, attested on a date, or attested
    and since expired. Expired reads differently from never -- it is a renewal
    rather than a first pass, and the checklist should not lose that.
    """
    print("\n── human attestation required " + "─" * 42)
    print("  These cannot be verified by any test. Read each one.\n")

    recorded = AttestationStore().records()
    outstanding: list[str] = []
    for title, why in HUMAN_ATTESTATIONS:
        found = recorded.get(slug_for(title))
        if found is not None and found.is_current():
            print(f"  [x] {title}")
            print(f"        attested: {found.describe()}")
            if found.note:
                print(f"        note: {found.note}")
            print("")
            continue
        outstanding.append(title)
        print(f"  [ ] {title}")
        if found is not None:
            print(f"        {found.describe()}")
        print(f"        {why}\n")

    signed = len(HUMAN_ATTESTATIONS) - len(outstanding)
    print(f"  {signed}/{len(HUMAN_ATTESTATIONS)} attested.  Record one with:")
    print("      python -m apps.cli.attest --list")
    return outstanding


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live-readiness checklist")
    parser.add_argument(
        "--skip-slow", action="store_true", help="Skip the test and regression runs"
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    print("NEUTRON live-readiness checklist (PDF §40)\n")
    print("── machine-verified " + "─" * 52)

    if args.skip_slow:
        print("  (skipped)")
    else:
        # Said before it starts: minutes of silence reads as a hang.
        print("  Running the whole test suite, which takes minutes.", flush=True)
        print("  --skip-slow leaves it out.\n", flush=True)
    checks = machine_checks() if not args.skip_slow else []
    for check in checks:
        print(check.format())

    failed = [c for c in checks if not c.passed]

    # Reported, never counted with the gates above. A run in progress is not a
    # defect, and a checklist that stays red for six weeks stops being read.
    print("\n── run in progress " + "─" * 53)
    operational = operational_checks()
    for check in operational:
        print(check.format())
    print("  Not counted below: these measure how far the run has got, not")
    print("  whether the code is sound.")

    outstanding = print_attestations()

    print("─" * 72)
    if failed:
        print(f"MECHANICAL CHECKS FAILED: {len(failed)}")
        for check in failed:
            print(f"  - {check.name}")
        return 1

    print("Mechanical checks pass.")
    if outstanding:
        print(f"{len(outstanding)} attestation(s) outstanding.")
    print(
        "\nThis does NOT authorise live trading. It reports that the machine is "
        "ready.\nThe decision to deploy capital is yours, and it belongs after "
        "the attestations\nabove — not after a green console output."
    )
    return 0


if __name__ == "__main__":
    sys.exit(run())
