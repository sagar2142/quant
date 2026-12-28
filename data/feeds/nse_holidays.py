"""The days NSE says it will be shut -- MASTER_PLAN §1.2, §13.4.

The calendar knew weekends and nothing else, so on a holiday the evening run
waited for a file that was never coming, failed, was retried all night, and the
overdue notice said the job had been missed. NSE publishes the list for the
current year; this reads it.
"""

from __future__ import annotations

import json
from datetime import date, datetime

__all__ = ["HOLIDAY_URL", "HolidayFormatError", "parse_holidays"]

HOLIDAY_URL = "https://www.nseindia.com/api/holiday-master?type=trading"

#: The equity segment's key in the reply. The others are debt, currency and so on.
EQUITY_SEGMENT = "CM"

#: NSE declares twelve to twenty a year. A list longer than this is not a list
#: of holidays, and believing it would silence the notice for a missed evening.
MOST_IN_A_YEAR = 30


class HolidayFormatError(ValueError):
    """The reply was not NSE's holiday list. Never guessed at."""


def parse_holidays(payload: bytes) -> frozenset[date]:
    """Every day the equity market is declared shut, weekends included.

    Raises:
        HolidayFormatError: for a web page, an unexpected layout, an empty
            list, or one too long to be true.
    """
    try:
        rows = json.loads(payload)[EQUITY_SEGMENT]
        # Calendar days with no time in them, so there is no zone to attach.
        days = frozenset(
            datetime.strptime(str(row["tradingDate"]), "%d-%b-%Y").date()  # noqa: DTZ007
            for row in rows
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise HolidayFormatError(f"not NSE's holiday list: {type(exc).__name__}: {exc}") from exc
    if not days:
        raise HolidayFormatError("NSE's holiday list was empty")
    for year in {d.year for d in days}:
        count = sum(d.year == year for d in days)
        if count > MOST_IN_A_YEAR:
            raise HolidayFormatError(f"{count} holidays listed for {year}")
    return days
