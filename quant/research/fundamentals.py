"""Attaching quarterly results to the panel — MASTER_PLAN §3.3, §6.

**Every one of the twenty-eight factors in this library is price and volume.**
So was every hypothesis the register has rejected. `factors.py` said why, and
said it honestly: *"there is no clean free source for Indian fundamentals, so
value and quality factors are absent rather than approximated badly."* That was
true when it was written. NSE's corporate-filings API is that source, and this
module is the join that makes it usable.

**The join is the entire difficulty, and it is a point-in-time join.** A vendor
fundamentals table gives you the quarter and the numbers, so the obvious join —
match the March quarter to March — reads a filing published in July from a
decision made in April. The distortion is enormous and invisible: it looks like
skill. Here each session is matched to the newest filing whose *dissemination*
preceded it, which is the only join that describes what a decision could have
known.

**Matched on dissemination date, not period.** A filing published on session D
is available to a decision made on D's close, because this system decides after
the close and fills on D+1. It was not in D's closing price — the market shut at
15:30 and the filing landed at 17:18 — so using it on D+1 is trading on it, not
peeking at it.

**Per-share figures follow the price's basis.** Prices are back-adjusted, so a
close from before a 1:1 bonus is halved; the EPS filed that quarter is not. Left
alone, every company looked twice as cheap up to the day of its bonus -- and
companies that issue them are mostly ones that have already gone up. That is
tomorrow's news in a value factor. Each EPS is scaled by the split factor in
force when it was filed, which is the basis the filing was written on.

**Matched by company, not by identifier.** A split that changes the face value
gives the share a new identifier, and a company's filings move to it late: 306
companies have filings under one that was replaced. Matched by identifier,
those lost their earnings on the day of the split.

**Backward as-of, per company.** A name that has not reported in two years
carries its last filing forward and is reported as stale rather than dropped:
the staleness is a fact about the company, and the factor's user should see it
rather than have the name silently vanish from the cross-section.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

__all__ = [
    "FUNDAMENTAL_COLUMNS",
    "MAX_FILING_AGE_DAYS",
    "attach_fundamentals",
]

#: Columns lifted from the filing onto every session that could see it.
#:
#: The filing's dissemination stamp is carried as `filing_receive_time`, not
#: `receive_time`. The panel has a `receive_time` of its own -- the bar's -- and
#: a join that produced two columns of the same name left the second as
#: `receive_time_right`, which nothing read. The age computation went on
#: reading the panel's stamp, so every filing measured as nought days old and
#: `filing_stale` never once fired: a two-year-old set of numbers scored as
#: freshly reported. Naming the column for what it is makes the collision
#: impossible rather than merely unlikely.
FUNDAMENTAL_COLUMNS = (
    "revenue",
    "net_profit",
    "eps_basic",
    "eps_prior_year",
    "filing_close",
    "period_end",
    "filing_receive_time",
)

#: Beyond this, the last filing is too old to describe the company.
#:
#: A quarterly filer is 30-120 days stale in normal operation; the tail beyond
#: two quarters is a company that has stopped reporting, and carrying its
#: numbers forward would score it on figures nobody has confirmed since. Named
#: rather than dropped silently: `filing_age_days` is on every row.
MAX_FILING_AGE_DAYS = 250


def attach_fundamentals(
    panel: pl.DataFrame,
    lake: Path,
    max_age_days: int = MAX_FILING_AGE_DAYS,
) -> pl.DataFrame:
    """Panel with each session's newest *knowable* filing joined on.

    Args:
        panel: Rows carrying `instrument_id` and `event_time`, and `company_id`
            where a company has been followed from one identifier to the next.
        lake: Lake root, for the fundamentals store.
        max_age_days: Filings older than this are attached but marked; set 0 to
            keep every one regardless of age.

    Returns:
        The panel plus `revenue`, `net_profit`, `eps_basic`, `eps_prior_year`
        (the same quarter a year before, if already public), `filing_close` (the
        close on the day it was filed), `period_end`,
        `filing_age_days` and `filing_stale`. A name with no filing readable at
        that session gets nulls, which is the honest answer — it is not a zero
        and it is not last quarter's.

    Consolidated wins where a company filed both on the same period: that is
    the group's economics, and mixing the two would put a parent's revenue
    beside a group's in the same cross-section.
    """
    from data.store.fundamentals import FundamentalStore  # noqa: PLC0415 - data layer

    filings = FundamentalStore(lake).view().rows  # lint: allow-unbounded-read
    if filings.is_empty() or panel.is_empty():
        return _empty_columns(panel)

    # The stores key differently and deliberately so: filings arrive keyed on
    # ISIN, which is the identity (§1.1), while the panel addresses a listing
    # on a venue. The prefix is taken from the panel rather than assumed, so
    # this works for BSE without a second code path.
    prefix = str(panel["instrument_id"][0]).split(":", 1)[0]
    if "company_id" not in panel.columns:
        panel = panel.with_columns(pl.col("instrument_id").alias("company_id"))
    followed = dict(panel.select("instrument_id", "company_id").unique().iter_rows())
    filings = filings.with_columns(
        (pl.lit(prefix + ":") + pl.col("isin")).replace(followed).alias("company_id")
    )

    usable = _newest_as_published(
        _with_prior_year(filings).filter(
            pl.col("eps_basic").is_not_null() | pl.col("revenue").is_not_null()
        )
    ).with_columns(pl.col("receive_time").alias("filing_receive_time"))
    if usable.is_empty():
        return _empty_columns(panel.drop("company_id"))
    usable = _on_price_basis(usable, panel).select("company_id", *FUNDAMENTAL_COLUMNS)

    # The as-of key is a date on both sides. A filing disseminated on session D
    # is knowable for a decision taken on D's close, which is after the
    # exchange has shut and before the D+1 fill this system always uses.
    left = panel.with_columns(pl.col("event_time").dt.date().alias("_asof")).sort(
        ["_asof", "company_id"]
    )
    right = usable.with_columns(pl.col("filing_receive_time").dt.date().alias("_asof")).sort(
        ["_asof", "company_id"]
    )

    joined = left.join_asof(
        right,
        on="_asof",
        by="company_id",
        strategy="backward",
    )

    age = (pl.col("_asof") - pl.col("filing_receive_time").dt.date()).dt.total_days()
    return joined.with_columns(
        age.alias("filing_age_days"),
        (age > max_age_days).alias("filing_stale") if max_age_days > 0 else pl.lit(False),
    ).drop("_asof", "company_id")


def _newest_as_published(filings: pl.DataFrame) -> pl.DataFrame:
    """The filings that changed what was known about a company, one a day at most.

    **The group's figures win from the day they are public.** The parent's own
    accounts for the same quarter are often published minutes apart from the
    group's, and whichever landed second used to be read as the newest.

    **An old quarter filed again is not news.** A company resubmitting its
    September figures in March has reported nothing since December's.
    """
    day = pl.col("receive_time").dt.date()
    group_from = day.filter(pl.col("consolidated")).min().over("company_id", "period_end")
    return (
        filings.filter(pl.col("consolidated") | group_from.is_null() | (day < group_from))
        .sort(["company_id", "receive_time", "period_end", "consolidated"])
        .filter(pl.col("period_end") >= pl.col("period_end").cum_max().over("company_id"))
        .with_columns(day.alias("_published"))
        .unique(subset=["company_id", "_published"], keep="last", maintain_order=True)
        .drop("_published")
    )


def _with_prior_year(filings: pl.DataFrame) -> pl.DataFrame:
    """Each filing with the EPS the company reported a year earlier.

    Only where that figure was already public. The store keeps the latest
    version of a filing, so a quarter restated since carries the restatement's
    date, and there is no telling what the market had been shown before it.
    Matched like with like: a group's earnings less its parent's is not growth.
    """
    first = (
        filings.sort("receive_time")
        .unique(
            subset=["company_id", "consolidated", "period_end"], keep="first", maintain_order=True
        )
        .select(
            "company_id",
            "consolidated",
            pl.col("period_end").alias("_year_ago"),
            pl.col("eps_basic").alias("eps_prior_year"),
            pl.col("receive_time").alias("_prior_receive_time"),
        )
    )
    known = pl.col("_prior_receive_time") < pl.col("receive_time")
    return (
        filings.with_columns(pl.col("period_end").dt.offset_by("-1y").alias("_year_ago"))
        .join(first, on=["company_id", "consolidated", "_year_ago"], how="left")
        .with_columns(pl.when(known).then(pl.col("eps_prior_year")).alias("eps_prior_year"))
    )


def _on_price_basis(filings: pl.DataFrame, panel: pl.DataFrame) -> pl.DataFrame:
    """EPS scaled the way the panel's prices were, and the close at each filing.

    A panel without `split_factor` holds prices as traded, and needs no scaling.
    """
    has_factor = "split_factor" in panel.columns
    sessions = panel.select(
        "company_id",
        pl.col("event_time").dt.date().alias("_day"),
        pl.col("close").alias("_close"),
        (pl.col("split_factor") if has_factor else pl.lit(1.0)).alias("_basis"),
    ).sort("_day")
    # A filing older than the name's first session here is on that session's
    # basis, as far as this panel can tell.
    earliest = sessions.group_by("company_id", maintain_order=True).agg(
        pl.col("_basis").first().alias("_earliest")
    )

    def at(frame: pl.DataFrame, stamp: str, *names: tuple[str, str]) -> pl.DataFrame:
        return (
            frame.with_columns(pl.col(stamp).dt.date().alias("_day"))
            .sort("_day", nulls_last=True)
            .join_asof(
                sessions.select("company_id", "_day", *[pl.col(a).alias(b) for a, b in names]),
                on="_day",
                by="company_id",
                strategy="backward",
            )
            .drop("_day")
        )

    placed = at(filings, "filing_receive_time", ("_basis", "_now"), ("_close", "filing_close"))
    placed = at(placed, "_prior_receive_time", ("_basis", "_then")).join(
        earliest, on="company_id", how="left"
    )
    basis = pl.col("_earliest").fill_null(1.0)
    return placed.with_columns(
        pl.col("eps_basic") * pl.col("_now").fill_null(basis),
        pl.col("eps_prior_year") * pl.col("_then").fill_null(basis),
    )


def _empty_columns(panel: pl.DataFrame) -> pl.DataFrame:
    """The same shape, all nulls.

    Returned rather than raising when nothing has been ingested, so a factor
    built on this scores nothing instead of failing — and nulls propagate to a
    dropped row rather than to a zero that would rank as the cheapest name in
    the market.
    """
    return panel.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("revenue"),
        pl.lit(None, dtype=pl.Float64).alias("net_profit"),
        pl.lit(None, dtype=pl.Float64).alias("eps_basic"),
        pl.lit(None, dtype=pl.Float64).alias("eps_prior_year"),
        pl.lit(None, dtype=pl.Float64).alias("filing_close"),
        pl.lit(None, dtype=pl.Date).alias("period_end"),
        pl.lit(None, dtype=pl.Datetime(time_unit="us", time_zone="UTC")).alias(
            "filing_receive_time"
        ),
        pl.lit(None, dtype=pl.Int64).alias("filing_age_days"),
        pl.lit(True).alias("filing_stale"),
    )
