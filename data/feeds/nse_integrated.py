"""Quarterly results filed under SEBI's integrated filing — §3.3, §6.

**The old feed stopped, and nothing said so.** `corporates-financial-results`
serves every quarterly result back to 2019 and its newest row describes the
quarter ending December 2024. Not a gap in the middle — an end. From the March
2025 quarter, SEBI's integrated filing replaced the standalone financial-result
submission, and NSE publishes those at a different endpoint.

The symptom was a fundamentals store that looked healthy: 45,090 filings, 95%
carrying numbers, quality gate clean. Every one of them old. A value factor
scored the cross-section on figures a year and a half stale and nothing in the
pipeline could tell, because "no filing arrived" and "no filing exists" reach a
point-in-time join identically.

**Paginated, unlike the archive.** The response carries `totalCount` and serves
`size` rows at a time, so a window is walked rather than read once. The count
is checked against what arrives: a feed that silently truncates would look
exactly like a quarter in which few companies reported.

**Symbols, not ISINs.** Like the event calendar, this endpoint carries no
`isin`, so identity has to be resolved through the panel (§1.1). A symbol the
recent panel does not carry cannot be resolved and is *reported*, never dropped
quietly — the same rule the calendar follows, for the same reason.

**The XBRL is the same Ind-AS taxonomy**, so `parse_xbrl` reads these documents
unchanged, contexts and all. That is worth stating because it is the reason
this module is a listing feed and not a second parser: the filing route moved,
the accounting did not.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import polars as pl

from core.clock import UTC
from data.feeds.nse_results import FILING_SCHEMA, ResultsFormatError, _parse_date

__all__ = [
    "INTEGRATED_BASE",
    "PAGE_SIZE",
    "integrated_url",
    "parse_integrated",
    "resolve_isins",
]

INTEGRATED_BASE = "https://www.nseindia.com/api/integrated-filing-results"

#: Rows per request. The endpoint defaults to twenty, which turns a quarter
#: into hundreds of round trips; fifty is polite and a fifth of the requests.
PAGE_SIZE = 50

#: Keys a row must carry before it is a filing rather than a layout change.
REQUIRED_KEYS = ("symbol", "qe_Date", "creation_Date")


def integrated_url(from_date: str, to_date: str, page: int = 1, size: int = PAGE_SIZE) -> str:
    """One page of the integrated-filing list.

    Args:
        from_date: Inclusive start, `DD-MM-YYYY`.
        to_date: Inclusive end, `DD-MM-YYYY`.
        page: One-based.
        size: Rows per page.

    The window filters on when the filing was *made*, which is what this feed
    is for: the archive is queried by reporting period, and asking that of a
    live feed returns whatever it happens to hold for a quarter nobody has
    finished reporting yet.
    """
    return (
        f"{INTEGRATED_BASE}?index=equities"
        f"&from_date={from_date}&to_date={to_date}&page={page}&size={size}"
    )


def _rows_of(body: Any) -> tuple[list[dict[str, Any]], int]:
    """The page's rows and the window's total, whatever shape it arrives in."""
    if isinstance(body, list):
        return [r for r in body if isinstance(r, dict)], len(body)
    if not isinstance(body, dict):
        raise ResultsFormatError(
            f"integrated filings returned {type(body).__name__}, not an object"
        )
    rows = body.get("data")
    if not isinstance(rows, list):
        raise ResultsFormatError(f"integrated filings carried no data array: {sorted(body)}")
    total = body.get("totalCount")
    return [r for r in rows if isinstance(r, dict)], int(total) if total is not None else len(rows)


def _quarter_start(period_end: Any) -> Any:
    """The quarter's first day, from its last.

    The feed gives only the quarter-end date, and the store keys on the period
    at both ends. Three months back rather than assumed: a December end is an
    October start, and hard-coding a calendar quarter would misplace every
    company whose year does not run January to December.
    """
    if period_end is None:
        return None
    month = period_end.month - 2
    year = period_end.year
    if month <= 0:
        month += 12
        year -= 1
    return period_end.replace(year=year, month=month, day=1)


def parse_integrated(payload: bytes) -> tuple[pl.DataFrame, int]:
    """One page of integrated filings, in the store's own schema.

    Returns:
        The rows, and the total the endpoint reports for the whole window.

    Raises:
        ResultsFormatError: if the response is not the documented shape.

    `isin` comes back empty: this feed does not carry one, and `resolve_isins`
    fills it from the panel. Empty rather than absent so the frame already has
    the store's schema and a caller cannot forget the step.
    """
    try:
        body = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ResultsFormatError(f"integrated filings were not JSON: {exc}") from exc

    rows, total = _rows_of(body)
    built: list[dict[str, Any]] = []
    for row in rows:
        missing = [key for key in REQUIRED_KEYS if not row.get(key)]
        if missing:
            # Reported by absence rather than raised: one malformed row should
            # cost one filing, not the page it arrived in.
            continue
        period_end = _parse_date(str(row.get("qe_Date") or ""))
        received = _parse_date(str(row.get("creation_Date") or ""))
        if period_end is None or received is None:
            continue
        url = str(row.get("xbrl") or "")
        built.append(
            {
                "isin": "",
                "symbol": str(row.get("symbol") or "").strip().upper(),
                "company": str(row.get("cmName") or row.get("smName") or "").strip(),
                # Dates, not datetimes: a reporting period is a pair of days,
                # and `_parse_date` hands back a datetime for both of them.
                "period_start": _quarter_start(period_end).date(),
                "period_end": period_end.date(),
                "receive_time": received.replace(tzinfo=UTC)
                if isinstance(received, datetime) and received.tzinfo is None
                else received,
                # The feed spells these as words, not flags.
                "consolidated": str(row.get("consolidated") or "").strip().lower()
                == "consolidated",
                "audited": str(row.get("audited") or "").strip().lower() == "audited",
                "xbrl_url": url if url.endswith(".xml") or not url else url + ".xml",
            }
        )

    frame = (
        pl.DataFrame(built, schema=FILING_SCHEMA) if built else pl.DataFrame(schema=FILING_SCHEMA)
    )
    return frame, total


def resolve_isins(filings: pl.DataFrame, symbols: dict[str, str]) -> tuple[pl.DataFrame, list[str]]:
    """Attach each filing's ISIN, and name the symbols that have none.

    Args:
        filings: Rows from `parse_integrated`.
        symbols: Symbol to ISIN, from the panel.

    Returns:
        The resolvable filings, and the sorted symbols that could not be.

    **Unresolved filings are dropped and named, never guessed.** The store keys
    on ISIN, so a filing without one cannot be written; inventing an identity
    from the symbol would attach a company's numbers to whichever listing holds
    that ticker today, which is exactly the error ISINs exist to prevent.
    """
    if filings.is_empty():
        return filings, []

    mapped = filings.with_columns(
        pl.col("symbol").replace_strict(symbols, default=None).alias("_isin")
    )
    unresolved = sorted(set(mapped.filter(pl.col("_isin").is_null())["symbol"].to_list()))
    resolved = (
        mapped.filter(pl.col("_isin").is_not_null())
        .with_columns(pl.col("_isin").alias("isin"))
        .drop("_isin")
        .select(list(FILING_SCHEMA))
    )
    return resolved, unresolved
