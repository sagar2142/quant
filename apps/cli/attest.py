"""Signing off what no test can check — MASTER_PLAN §40.

The readiness checklist prints a dozen items that no machine can verify: a tax
position, a broker contract, whether the kill switch was actually pulled this
month. It printed them with an empty box beside each, every run, forever. That
is the same output on the first day and on the day capital goes in, which means
it stopped carrying information almost immediately.

This writes the other half. One item, one operator, one date, and whatever note
the operator wants the record to carry.

**It records a claim; it does not evaluate one.** Nothing here can tell whether
you really read the broker's API terms. What it can do is make the claim, its
author and its date durable, so that the question six months from now is "who
signed this and when" rather than "did anyone".

**It unblocks nothing.** Live trading is gated by `NEUTRON_ENV` and
`NEUTRON_LIVE_ENABLED` (§21), and neither of them reads this file. An
attestation that flipped a switch would be an incentive to tick boxes.
"""

from __future__ import annotations

import argparse
import sys

from apps.cli.readiness import ATTESTATION_VALIDITY, HUMAN_ATTESTATIONS
from ops.attestations import AttestationStore, slug_for

__all__ = ["run"]


def _titles() -> dict[str, str]:
    """Slug to title, for every item the checklist knows about."""
    return {slug_for(title): title for title, _why in HUMAN_ATTESTATIONS}


def _print_list(store: AttestationStore) -> None:
    recorded = store.records()
    print("")
    print("ATTESTATIONS")
    print("")
    for title, _why in HUMAN_ATTESTATIONS:
        slug = slug_for(title)
        found = recorded.get(slug)
        if found is not None and found.is_current():
            mark, detail = "[x]", found.describe()
        elif found is not None:
            mark, detail = "[ ]", found.describe()
        else:
            mark, detail = "[ ]", "never attested"
        print(f"  {mark} {slug}")
        print(f"        {title}")
        print(f"        {detail}")
        if found is not None and found.note:
            print(f"        note: {found.note}")
        print("")
    print("  record: python -m apps.cli.attest <slug> --operator NAME --note '...'")
    print(f"  file:   {store.path}")
    print("")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record a human attestation for the readiness checklist"
    )
    parser.add_argument("slug", nargs="?", help="Which item. Omit with --list.")
    parser.add_argument("--list", action="store_true", help="Show every item and its state")
    parser.add_argument("--operator", default="", help="Who is attesting. Required to record.")
    parser.add_argument("--note", default="", help="What the record should carry")
    parser.add_argument("--withdraw", action="store_true", help="Remove an attestation")
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    store = AttestationStore()

    if args.list or not args.slug:
        _print_list(store)
        return 0

    titles = _titles()
    if args.slug not in titles:
        print(f"unknown item: {args.slug}\n")
        print("The slug must be one the checklist prints. A free-text record")
        print("would attest to a sentence nothing else reads.\n")
        print("Run: python -m apps.cli.attest --list")
        return 1

    if args.withdraw:
        removed = store.withdraw(args.slug)
        print("withdrawn" if removed else "nothing recorded for that item")
        return 0

    try:
        recorded = store.record(
            args.slug,
            operator=args.operator,
            note=args.note,
            valid_days=ATTESTATION_VALIDITY.get(args.slug),
        )
    except ValueError as exc:
        print(f"{exc}\n")
        print("Run again with --operator YOUR_NAME")
        return 1

    print("")
    print(f"  recorded: {titles[args.slug]}")
    print(f"  by:       {recorded.operator}")
    print(f"  at:       {recorded.attested_at.isoformat()}")
    if recorded.expires_at is not None:
        print(f"  expires:  {recorded.expires_at.date()}  (this item is a claim about a period)")
    if recorded.note:
        print(f"  note:     {recorded.note}")
    print(f"  file:     {store.path}")
    print("")
    print("  This records the claim. It does not authorise live trading --")
    print("  that stays behind NEUTRON_ENV and NEUTRON_LIVE_ENABLED (21).")
    print("")
    return 0


if __name__ == "__main__":
    sys.exit(run())
