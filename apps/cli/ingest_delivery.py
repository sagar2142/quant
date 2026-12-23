"""Ingest NSE delivered quantities -- MASTER_PLAN §6, §13.4.

    python -m apps.cli.ingest_delivery --start 2020-01-01

About an hour from cold. Sessions already held are skipped, so it can be
stopped and started again.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import httpx

from apps.cli.ingest_indices import NSE_HEADERS
from core.calendars import nse_equity_calendar
from core.clock import utc_now
from core.config import settings
from data.feeds.nse_delivery import DeliveryFormatError, nse_delivery_url, parse_delivery
from data.store.delivery import DeliveryStore

__all__ = ["fetch_range", "run"]

DEFAULT_PAUSE = 1.0

#: Consecutive failures that are not "no file that day". An exchange refusing
#: requests is not helped by a thousand more of them.
GIVE_UP_AFTER = 5


def fetch_range(
    store: DeliveryStore,
    start: date,
    end: date,
    pause: float = DEFAULT_PAUSE,
    client: httpx.Client | None = None,
) -> tuple[int, int]:
    """Fetch every session in [start, end] not already held. (ingested, unavailable)"""
    have = set(store.sessions())
    calendar = nse_equity_calendar()
    days = [start + timedelta(days=n) for n in range((end - start).days + 1)]
    wanted = [d for d in days if d not in have and calendar.is_session(d)]
    http = client or httpx.Client(headers=NSE_HEADERS, timeout=45.0, follow_redirects=True)
    ok = failed = refused = 0
    try:
        for day in wanted:
            try:
                response = http.get(nse_delivery_url(day))
                if response.status_code == httpx.codes.NOT_FOUND:
                    failed += 1
                else:
                    response.raise_for_status()
                    count = store.write_session(day, parse_delivery(response.content, day))
                    print(f"{day}  {count:>5} companies")
                    ok += 1
                refused = 0
            except (httpx.HTTPError, DeliveryFormatError) as exc:
                print(f"{day}  FAIL  {exc}")
                failed += 1
                refused += 1
                if refused >= GIVE_UP_AFTER:
                    print(f"stopping: {refused} failures in a row")
                    break
            time.sleep(pause)
    finally:
        if client is None:
            http.close()
    return ok, failed


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest NSE delivered quantities")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, default=None)
    parser.add_argument("--lake", default=None)
    parser.add_argument("--pause", type=float, default=DEFAULT_PAUSE)
    args = parser.parse_args(argv)

    store = DeliveryStore(Path(args.lake) if args.lake else settings.lake)
    ok, failed = fetch_range(store, args.start, args.end or utc_now().date(), args.pause)
    held = store.sessions()
    print(f"\n{ok} session(s) ingested, {failed} unavailable, {len(held)} held")
    return 0 if ok or not failed else 1


if __name__ == "__main__":
    sys.exit(run())
