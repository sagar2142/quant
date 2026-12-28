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

#: Seconds to wait before asking again when no answer came back at all. A lookup
#: that fails does so instantly, so without these a network that is away for a
#: moment uses up every attempt in the same second.
RETRY_WAITS = (5.0, 20.0, 60.0)


def _get(http: httpx.Client, url: str) -> httpx.Response:
    """One file, asked for again only if the network failed rather than NSE."""
    for wait in RETRY_WAITS:
        try:
            return http.get(url)
        except httpx.TransportError as exc:
            print(f"  {type(exc).__name__}, asking again in {wait:.0f}s")
            time.sleep(wait)
    return http.get(url)


def fetch_range(
    store: DeliveryStore,
    start: date,
    end: date,
    pause: float = DEFAULT_PAUSE,
    client: httpx.Client | None = None,
) -> tuple[int, int]:
    """Fetch every session in [start, end] not already held. (ingested, unavailable)

    On a holiday NSE serves the session before it under the holiday's address.
    The parser refuses that by its date, and it counts as unavailable.

    Raises:
        ConnectionError: after several failures in a row. What arrived before
            them has been written, and the next run carries on from there.
    """
    have = set(store.sessions())
    calendar = nse_equity_calendar()
    days = [start + timedelta(days=n) for n in range((end - start).days + 1)]
    wanted = [d for d in days if d not in have and calendar.is_session(d)]
    http = client or httpx.Client(headers=NSE_HEADERS, timeout=45.0, follow_redirects=True)
    ok = failed = refused = 0
    try:
        for day in wanted:
            try:
                response = _get(http, nse_delivery_url(day))
                if response.status_code == httpx.codes.NOT_FOUND:
                    failed += 1
                else:
                    response.raise_for_status()
                    count = store.write_session(day, parse_delivery(response.content, day))
                    print(f"{day}  {count:>5} companies")
                    ok += 1
                refused = 0
            except DeliveryFormatError as exc:
                print(f"{day}  none  {exc}")
                failed += 1
            except httpx.HTTPError as exc:
                print(f"{day}  FAIL  {exc}")
                failed += 1
                refused += 1
                if refused >= GIVE_UP_AFTER:
                    raise ConnectionError(
                        f"stopped at {day} after {refused} failures in a row; {ok} ingested"
                    ) from exc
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
    try:
        ok, failed = fetch_range(store, args.start, args.end or utc_now().date(), args.pause)
    except ConnectionError as exc:
        print(f"\n{exc}. Run it again to carry on.")
        return 1
    held = store.sessions()
    print(f"\n{ok} session(s) ingested, {failed} unavailable, {len(held)} held")
    return 0 if ok or not failed else 1


if __name__ == "__main__":
    sys.exit(run())
