"""Fetch NSE's holiday list -- MASTER_PLAN §13.4.

    python -m apps.cli.ingest_holidays

The evening run does this itself before deciding what is due.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

from apps.cli.ingest_indices import NSE_HEADERS
from core.calendars import SessionCalendar, nse_equity_calendar
from core.config import settings
from data.feeds.nse_holidays import HOLIDAY_URL, HolidayFormatError, parse_holidays
from data.store.holidays import HolidayStore

__all__ = ["expected_sessions", "refresh", "run"]


def expected_sessions(lake: Path, update: bool = False) -> SessionCalendar:
    """The calendar for deciding what should have been published by now.

    **For that question only.** What to fetch still ignores the list: NSE does
    trade on some listed days, an hour on the evening of Diwali among them, and
    the next run has to pick such a session up.

    Args:
        update: Ask NSE for the list first.
    """
    if update:
        refresh(lake)
    return nse_equity_calendar(HolidayStore(lake).days())


def refresh(lake: Path, client: httpx.Client | None = None) -> bool:
    """Update the list. False, having said why, when it could not be.

    Not a failure of the evening: the list already held covers the year, and
    without one a holiday is reported as a missed session, as it always was.
    """
    http = client or httpx.Client(headers=NSE_HEADERS, timeout=30.0, follow_redirects=True)
    try:
        response = http.get(HOLIDAY_URL)
        response.raise_for_status()
        HolidayStore(lake).write(parse_holidays(response.content))
    except (httpx.HTTPError, HolidayFormatError, OSError) as exc:
        print(f"holiday list not updated: {exc}")
        return False
    finally:
        if client is None:
            http.close()
    return True


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch NSE's holiday list")
    parser.add_argument("--lake", type=Path, default=None)
    lake = parser.parse_args(argv).lake or settings.lake
    if not refresh(lake):
        return 1
    for day in sorted(HolidayStore(lake).days()):
        print(f"{day}  {day:%A}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
