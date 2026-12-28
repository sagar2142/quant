"""Ingest quarterly results filed under SEBI's integrated filing — §3.3, §6.

    python -m apps.cli.ingest_integrated --days 7          # keep current
    python -m apps.cli.ingest_integrated --start 01-03-2025 --xbrl-limit 0

**This is where current results live.** The archive feed
(`apps.cli.ingest_results`) reaches back to 2019 and stops at the quarter
ending December 2024, because from March 2025 SEBI's integrated filing replaced
the standalone financial-result submission. Both are kept: one has the history,
the other has the present, and they write to the same store.

**Two costs, in very different sizes.** The listing is cheap -- fifty filings a
request. Each XBRL document is its own fetch, so a full backfill of the window
is tens of thousands of round trips and takes hours. `--days` exists for the
nightly case, where a week's window is a few pages and a few dozen documents.

**A filing whose symbol the panel does not carry is reported, not guessed.**
The store keys on ISIN (§1.1) and this feed carries only symbols, so identity
comes from the panel. SME-board names the EQ bhavcopy does not hold cannot be
resolved, and naming them is the difference between a known gap and a silent
one.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx
import polars as pl

from apps.cli.ingest_results import NSE_HEADERS, _document
from core.clock import as_decision_time, utc_now
from core.config import settings
from data.feeds.nse_integrated import PAGE_SIZE, integrated_url, parse_integrated, resolve_isins
from data.feeds.nse_results import FUNDAMENTAL_FACTS, ResultsFormatError, xbrl_is_plausible
from data.store.bars import NoDataError
from data.store.fundamentals import FundamentalStore
from data.store.panel import PanelStore

__all__ = ["run"]

#: Visited before the API is asked anything.
#:
#: NSE hands out the cookies its JSON endpoints require only to a caller that
#: has loaded the page those endpoints belong to. Without this the first
#: request returns an error page with a 200 on it.
WARMUP_URL = "https://www.nseindia.com/companies-listing/corporate-filings-financial-results"

#: Pages to walk before giving up on a window.
#:
#: A guard against a `totalCount` that never agrees with what arrives, which
#: would otherwise loop until the process was killed. Set well above any real
#: window -- at fifty rows a page this is a hundred thousand filings, where the
#: whole 2025-2026 gap is forty-five thousand. A cap that a genuine backfill
#: can reach is not a guard, it is a silent truncation: the first value here
#: was four hundred, which would have stopped this one at 20,000 of 44,641.
MAX_PAGES = 2_000


#: Attempts per request before a page is given up on.
#:
#: A backfill of this window is tens of thousands of requests over hours, and
#: it died on one `getaddrinfo failed` -- a DNS blip partway through, which
#: took the whole run with it. Anything that long meets a transient failure
#: eventually; treating the first one as fatal is what makes it expensive.
ATTEMPTS = 4


def _get(client: httpx.Client, url: str, pause: float) -> httpx.Response:
    """One request, retried through transient transport failures.

    Raises:
        ResultsFormatError: when every attempt failed. The window is then
            incomplete, and a partial page walk written as if whole is exactly
            the failure this feed already had once.

    Backs off between attempts rather than hammering: a name that will not
    resolve now often resolves a few seconds later, and a server that just
    refused a connection is not helped by an immediate retry.
    """
    last: Exception | None = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return client.get(url)
        except httpx.TransportError as exc:
            last = exc
            if attempt < ATTEMPTS:
                time.sleep(max(pause, 1.0) * attempt)
    raise ResultsFormatError(f"{ATTEMPTS} attempts failed for {url}: {last}")


def _as_date(value: str) -> date:
    """`DD-MM-YYYY`, as the endpoint spells it.

    A calendar day with no time in it, so there is no zone to attach: the
    window is a pair of dates the exchange filters on, not an instant.
    """
    parsed = datetime.strptime(value, "%d-%m-%Y")  # noqa: DTZ007 - a date, not an instant
    return parsed.date()


def panel_symbols(lake: Path) -> dict[str, str]:
    """Symbol to ISIN, from the most recent panel.

    Raises:
        NoDataError: if no panel has been ingested. Resolving filings without
            one would drop every row, which is a worse answer than saying why.
    """
    panel = PanelStore(lake, venue="NSE").view(as_of=as_decision_time(utc_now()))
    pairs = panel.select("instrument_id", "symbol").unique()
    isins = pairs["instrument_id"].str.split(":").list.last().to_list()
    return dict(zip(pairs["symbol"].to_list(), isins, strict=True))


def fetch_window(
    client: httpx.Client, lo: str, hi: str, pause: float
) -> tuple[pl.DataFrame, int, bool]:
    """Every integrated filing disseminated in one window.

    Returns:
        The filings, what the first page claimed the window holds, and whether
        the page cap was reached. The claim is a hint and nothing more -- this
        endpoint answers it inconsistently -- so the cap is what a caller
        should warn on. A feed that truncates silently looks exactly like a
        quarter in which few companies reported.
    """
    pages: list[pl.DataFrame] = []
    total = 0
    for page in range(1, MAX_PAGES + 1):
        response = _get(client, integrated_url(lo, hi, page, PAGE_SIZE), pause)
        if response.status_code != httpx.codes.OK:
            raise ResultsFormatError(f"HTTP {response.status_code} on page {page}")
        frame, claimed = parse_integrated(response.content)
        # The first page's claim only, and even that is a hint.
        #
        # `totalCount` is not stable across requests on this endpoint: the same
        # window answered 44,641 on one call and 15 on another. Letting a later
        # page overwrite the figure ended a backfill after ten pages, having
        # written five hundred filings and reported "500 of 15 claimed" without
        # anything reading as wrong.
        if page == 1:
            total = claimed
        if frame.is_empty():
            break
        pages.append(frame)
        # A short page is the end of the window. That is what the server
        # actually demonstrates, where the count is only what it asserts.
        if frame.height < PAGE_SIZE:
            break
        time.sleep(pause)
    else:
        # The loop ran to the cap without a short page: there is more behind it.
        return (pl.concat(pages) if pages else pl.DataFrame()), total, True
    return (pl.concat(pages) if pages else pl.DataFrame()), total, False


def attach_numbers(
    client: httpx.Client, filings: pl.DataFrame, limit: int, pause: float
) -> tuple[pl.DataFrame, int, int]:
    """Fetch each filing's XBRL and attach its facts.

    Returns:
        The filings with fact columns, how many carried numbers, and how many
        were refused as implausible.

    One document per filing, so this is the slow half. A refusal is counted
    rather than raised: a single unreadable document should cost one filing's
    numbers, not the run.
    """
    columns = list(FUNDAMENTAL_FACTS.values())
    rows = filings.to_dicts()
    wanted = rows if limit == 0 else rows[:limit]
    got = refused = 0

    for row in rows:
        for column in columns:
            row.setdefault(column, None)
    for row in wanted:
        url = str(row.get("xbrl_url") or "")
        if not url.endswith(".xml"):
            continue
        try:
            facts = _document(_get(client, url, pause))
        except (ResultsFormatError, httpx.HTTPError):
            continue
        finally:
            time.sleep(pause)
        refusal = xbrl_is_plausible(facts)
        if refusal:
            refused += 1
            continue
        for tag, column in FUNDAMENTAL_FACTS.items():
            _ = tag
            value = facts.values.get(column)
            row[column] = float(value) if value is not None else None
        got += 1

    schema = {**{c: pl.Float64() for c in columns}}
    return pl.DataFrame(rows, schema_overrides=schema), got, refused


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest NSE integrated-filing results")
    parser.add_argument("--lake", default=None)
    parser.add_argument("--days", type=int, default=7, help="Window back from today")
    parser.add_argument("--start", default=None, help="Window start, DD-MM-YYYY. Overrides --days.")
    parser.add_argument("--end", default=None, help="Window end, DD-MM-YYYY. Defaults to today.")
    parser.add_argument("--pause", type=float, default=0.8)
    parser.add_argument(
        "--xbrl-limit",
        type=int,
        default=0,
        help="Documents to fetch. 0 fetches every one -- hours, for a backfill.",
    )
    parser.add_argument("--no-xbrl", action="store_true", help="Filing dates only, no numbers")
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=30,
        help="Days per slice. Each is written before the next is fetched.",
    )
    return parser.parse_args(argv)


def _slices(lo: date, hi: date, days: int) -> list[tuple[date, date]]:
    """The window, cut into pieces each small enough to finish.

    One slice per `days`, inclusive at both ends. A whole eighteen-month
    backfill in a single walk is four hundred-odd pages and tens of thousands
    of documents, and losing the connection anywhere in it discards everything
    fetched -- which is what happened at page 470. Each slice is written before
    the next is asked for, so an interruption costs one slice and a re-run
    resumes from the store rather than from the beginning.
    """
    cuts: list[tuple[date, date]] = []
    edge = lo
    while edge <= hi:
        stop = min(edge + timedelta(days=days - 1), hi)
        cuts.append((edge, stop))
        edge = stop + timedelta(days=1)
    return cuts


def ingest_slice(  # noqa: PLR0913, PLR0917 - a slice is its window and its context
    client: httpx.Client,
    lake: Path,
    symbols: dict[str, str],
    lo: str,
    hi: str,
    args: argparse.Namespace,
) -> tuple[int, int, int]:
    """One slice, fetched and written.

    Returns:
        Rows written, how many carried numbers, and how many were refused.
    """
    filings, claimed, capped = fetch_window(client, lo, hi, args.pause)
    if filings.is_empty():
        print(f"  {lo}..{hi}: no filings")
        return 0, 0, 0

    resolved, unresolved = resolve_isins(filings, symbols)
    print(f"  {lo}..{hi}: {filings.height:,} filings (claimed {claimed:,})")
    if capped:
        # The one truncation this can actually detect. The claim is not usable
        # for it: the same window has answered 44,641 and 15.
        print(f"    TRUNCATED at the {MAX_PAGES:,}-page cap; narrow --chunk-days.")
    if unresolved:
        # Named, never silent. These are real filings this system cannot key.
        print(f"    unresolved ({len(unresolved)}): {', '.join(unresolved[:8])}")
    if resolved.is_empty():
        return 0, 0, 0

    if args.no_xbrl:
        return FundamentalStore(lake).write(resolved), 0, 0

    priced, got, refused = attach_numbers(client, resolved, args.xbrl_limit, args.pause)
    written = FundamentalStore(lake).write(priced)
    print(f"    {written:,} written, {got:,} with numbers, {refused:,} refused")
    return written, got, refused


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lake = Path(args.lake) if args.lake else settings.lake

    today = utc_now().date()
    hi = _as_date(args.end) if args.end else today
    lo = _as_date(args.start) if args.start else today - timedelta(days=args.days)
    if lo > hi:
        print(f"the window ends before it starts: {lo} .. {hi}")
        return 1

    try:
        symbols = panel_symbols(lake)
    except NoDataError as exc:
        print(f"{exc}\nRun: python -m apps.cli.ingest_nse --start 2019-01-01")
        return 1

    cuts = _slices(lo, hi, args.chunk_days)
    print(f"{lo} .. {hi}  in {len(cuts)} slice(s) of up to {args.chunk_days} day(s)")

    written = got = refused = 0
    failed: list[str] = []
    with httpx.Client(headers=NSE_HEADERS, timeout=60, follow_redirects=True) as client:
        client.get(WARMUP_URL)
        for piece_lo, piece_hi in cuts:
            lo_s = piece_lo.strftime("%d-%m-%Y")
            hi_s = piece_hi.strftime("%d-%m-%Y")
            try:
                rows, numbers, bad = ingest_slice(client, lake, symbols, lo_s, hi_s, args)
            except ResultsFormatError as exc:
                # One slice lost, not the run. Named at the end so a partial
                # backfill is a stated fact rather than a silent shortfall.
                print(f"    FAILED {lo_s}..{hi_s}: {exc}")
                failed.append(f"{lo_s}..{hi_s}")
                continue
            written += rows
            got += numbers
            refused += bad

    print("")
    print(f"{written:,} rows written, {got:,} with numbers, {refused:,} refused")
    if failed:
        print(f"{len(failed)} slice(s) failed and hold no data: {', '.join(failed[:6])}")
        print("Re-run the same command; stored filings are merged, not duplicated.")
    print("Read them point-in-time: FundamentalStore(lake).view(as_of)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
