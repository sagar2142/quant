"""Put the right label on the 2019-2025 results -- MASTER_PLAN §3.3, §9.

    python -m apps.cli.repair_results

**What went wrong.** NSE labels a parent company's own accounts
"Non-Consolidated". The feed looked for "consolidat" in the label, found it in
both words, and called every filing up to February 2025 a group's. Two things
followed. A company that filed both kept only one of them, whichever was
published last, so its group and its parent took turns from one quarter to the
next. And from April 2025, when a newer feed with the right labels took over, a
parent's results had no year-ago figure to be compared with.

**How it is put right.** NSE's own list of filings is fetched again, one request
a year, and read with the right label. Numbers already downloaded are matched to
it by the name of their document, so only documents never read are fetched, and
of those only the ones that would be used: a parent's accounts are skipped where
its group filed for the same quarter.

The store as it was is kept beside it, and a second run does not save over that
copy. It relabels what is already right, which changes nothing, and reads only
the documents still missing. So a run that was cut off is finished by running it
again.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import date
from pathlib import Path

import httpx
import polars as pl

from apps.cli.ingest_results import FIRST_YEAR, NSE_HEADERS, fetch_filings, fetch_xbrl
from core.config import settings
from data.feeds.nse_results import FUNDAMENTAL_FACTS, ResultsFormatError, xbrl_document_expr
from data.store.fundamentals import FILING_KEY, FundamentalStore

__all__ = ["rebuild", "run", "worth_reading"]

#: The last year the old feed covers, and when the newer one took over.
LAST_YEAR = 2025
NEWER_FEED = date(2025, 3, 1)

#: Kept beside the store, inside the lake.
KEPT = "fundamentals_before_repair"

#: Documents fetched between one write and the next, so that a dropped line
#: costs a couple of minutes.
BATCH = 200

FACTS = tuple(FUNDAMENTAL_FACTS.values())

#: A document's name. The exchange has moved its archive from one address to
#: another since these were first read, and the names stayed.
_DOCUMENT = pl.col("xbrl_url").str.split("/").list.last()


def rebuild(stored: pl.DataFrame, listed: pl.DataFrame) -> pl.DataFrame:
    """The store as it would have been with the right labels from the start.

    Args:
        listed: NSE's list for the old feed's years, rightly labelled.

    Old rows that are not on the list are left out. Their label is known to be
    unreliable and there is nothing to correct it from.
    """
    numbers = (
        stored.filter(xbrl_document_expr())
        .with_columns(_DOCUMENT.alias("_document"))
        .unique(subset=["_document"], keep="first", maintain_order=True)
        .select("_document", *FACTS)
    )
    old = (
        listed.with_columns(_DOCUMENT.alias("_document"))
        .join(numbers, on="_document", how="left")
        .with_columns(
            pl.when(xbrl_document_expr()).then(pl.col(column)).alias(column) for column in FACTS
        )
    )
    newer = stored.with_columns(_DOCUMENT.alias("_document")).filter(
        (pl.col("receive_time").dt.date() >= NEWER_FEED)
        & ~(xbrl_document_expr() & pl.col("_document").is_in(old["_document"].implode()))
    )
    return pl.concat([old, newer.select(old.columns)], how="vertical_relaxed").drop("_document")


def worth_reading(
    listed: pl.DataFrame, stored: pl.DataFrame, isins: frozenset[str] | None = None
) -> pl.DataFrame:
    """Filings on the list whose document was never read and would be used.

    A company may file the same quarter more than once. The store keeps the
    last, so the others would be fetched to be thrown away.
    """
    read = stored.filter(xbrl_document_expr()).select(_DOCUMENT)["xbrl_url"].unique()
    grouped = (pl.col("consolidated") & xbrl_document_expr()).any().over("isin", "period_end")
    wanted = (
        listed.filter(pl.col("consolidated") | ~grouped)
        .sort("receive_time", descending=True)
        .unique(subset=list(FILING_KEY), keep="first", maintain_order=True)
        .filter(xbrl_document_expr() & ~_DOCUMENT.is_in(read.implode()))
    )
    return wanted if isins is None else wanted.filter(pl.col("isin").is_in(list(isins)))


def _already_read(lake: Path, stored: pl.DataFrame) -> pl.DataFrame:
    """Rows whose document has been read, by the old feed or by an earlier run.

    Once the store is relabelled it lists every filing, read or not, so after
    that only the ones with numbers say anything.
    """
    if not (lake / KEPT).exists():
        return stored
    numbered = pl.any_horizontal(pl.col(fact).is_not_null() for fact in FACTS)
    before = [pl.read_parquet(path) for path in sorted((lake / KEPT).glob("*.parquet"))]
    return pl.concat([*before, stored.filter(numbered)], how="vertical_relaxed")


def _replace(lake: Path, frame: pl.DataFrame) -> None:
    """Swap the store for `frame`, having kept the first one there was."""
    if not (lake / KEPT).exists():
        # Under another name until it is whole, or half a copy would be kept.
        copying = lake / f"{KEPT}_copying"
        shutil.rmtree(copying, ignore_errors=True)
        shutil.copytree(lake / "fundamentals", copying)
        copying.rename(lake / KEPT)
    fresh = lake / "fundamentals_being_repaired"
    shutil.rmtree(fresh, ignore_errors=True)
    FundamentalStore(fresh).write(frame)
    for path in sorted((fresh / "fundamentals").glob("*.parquet")):
        path.replace(lake / "fundamentals" / path.name)
    shutil.rmtree(fresh)


def _list_everything(client: httpx.Client) -> pl.DataFrame:
    """Every filing of the old feed's years. Raises if any year is missing."""
    years = [fetch_filings(client, year) for year in range(FIRST_YEAR, LAST_YEAR + 1)]
    return pl.concat(years).unique(maintain_order=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Relabel the 2019-2025 quarterly results")
    parser.add_argument("--lake", default=None)
    parser.add_argument("--pause", type=float, default=0.4)
    parser.add_argument(
        "--isins", default=None, help="Fetch documents only for the ISINs in this file, one a line"
    )
    return parser.parse_args(argv)


def run(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    lake = Path(args.lake) if args.lake else settings.lake
    only = frozenset(Path(args.isins).read_text().split()) if args.isins else None
    store = FundamentalStore(lake)
    stored = store.view().rows  # lint: allow-unbounded-read

    with httpx.Client(headers=NSE_HEADERS, timeout=90.0, follow_redirects=True) as client:
        try:
            listed = _list_everything(client)
        except (httpx.HTTPError, ResultsFormatError) as exc:
            print(f"the list did not arrive, nothing changed: {exc}")
            return 1
        wanted = worth_reading(listed, _already_read(lake, stored), only)
        _replace(lake, rebuild(stored, listed))
        groups = int(listed["consolidated"].sum())
        print(f"{listed.height:,} filings relabelled, {groups:,} of them a group's")
        print(f"{wanted.height:,} documents to read", flush=True)

        read = refused = 0
        for batch in wanted.iter_slices(BATCH):
            priced, got, bad = fetch_xbrl(client, batch, 0, args.pause)
            store.write(priced)
            read, refused = read + got, refused + bad
            print(f"  {read:,} read, {refused:,} without usable numbers", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(run())
