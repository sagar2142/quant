"""Relabelling the 2019-2025 results -- MASTER_PLAN §3.3, §9."""

from __future__ import annotations

from datetime import date, datetime

import httpx
import polars as pl
import pytest

from apps.cli import repair_results
from apps.cli.repair_results import KEPT, rebuild, worth_reading
from core.clock import UTC
from data.feeds.nse_results import FILING_SCHEMA
from data.store.fundamentals import FUNDAMENTAL_SCHEMA, FundamentalStore

OLD_HOST = "https://nsearchives.nseindia.com/corporate/xbrl/"
NEW_HOST = "https://nsearchives.nseindia.in/corporate/xbrl/"
ISIN = "INE000A01011"


def listed(name: str, *, group: bool, end: str = "2024-09-30", hour: int = 10) -> dict:
    return {
        "isin": ISIN,
        "symbol": "AAA",
        "company": "AAA Ltd",
        "period_start": date(2024, 7, 1),
        "period_end": date.fromisoformat(end),
        "receive_time": datetime(2024, 10, 20, hour, tzinfo=UTC),
        "consolidated": group,
        "audited": False,
        "xbrl_url": NEW_HOST + name,
    }


def held(name: str, eps: float | None, **over) -> dict:
    """A row as the old feed stored it: always a group's."""
    row = {**listed(name, group=True), "xbrl_url": OLD_HOST + name, "eps_basic": eps}
    return {**dict.fromkeys(FUNDAMENTAL_SCHEMA), **row, **over}


def stored(*rows: dict) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=FUNDAMENTAL_SCHEMA)


def on_list(*rows: dict) -> pl.DataFrame:
    return pl.DataFrame(list(rows), schema=FILING_SCHEMA)


BOTH = on_list(listed("group.xml", group=True), listed("own.xml", group=False, hour=11))


class TestRebuild:
    def test_a_parents_numbers_move_to_the_parent(self) -> None:
        """The store kept the parent's document and called it the group's."""
        got = rebuild(stored(held("own.xml", 6.44)), BOTH)
        by_label = dict(got.select("consolidated", "eps_basic").iter_rows())
        assert by_label == {False: 6.44, True: None}

    def test_both_survive_a_write(self, tmp_path) -> None:
        store = FundamentalStore(tmp_path)
        store.write(rebuild(stored(held("own.xml", 6.44)), BOTH))
        assert store.view().rows.height == 2

    def test_an_old_row_that_is_not_on_the_list_is_left_out(self) -> None:
        got = rebuild(stored(held("gone.xml", 1.0)), BOTH)
        assert got["eps_basic"].null_count() == got.height == 2

    def test_the_newer_feed_is_untouched(self) -> None:
        later = datetime(2025, 10, 20, tzinfo=UTC)
        newer = held("new.xml", 7.0, receive_time=later, consolidated=False)
        got = rebuild(stored(newer), BOTH)
        kept = got.filter(pl.col("receive_time") == later)
        assert kept.select("consolidated", "eps_basic").rows() == [(False, 7.0)]

    def test_filings_without_a_document_do_not_share_numbers(self) -> None:
        """NSE names a missing document "-", so they all have one name."""
        bare = on_list(listed("-", group=True), listed("-", group=False, hour=11))
        got = rebuild(stored(held("-", 9.0)), bare)
        assert got["eps_basic"].null_count() == 2


class TestWorthReading:
    def test_the_group_is_fetched_when_only_the_parent_was_read(self) -> None:
        got = worth_reading(BOTH, stored(held("own.xml", 6.44)))
        assert got["xbrl_url"].to_list() == [NEW_HOST + "group.xml"]

    def test_the_parent_is_not_fetched_beside_its_group(self) -> None:
        assert worth_reading(BOTH, stored(held("group.xml", 24.48))).is_empty()

    def test_a_parent_with_no_group_is_fetched(self) -> None:
        nothing = stored(held("x.xml", 1.0))
        assert worth_reading(on_list(listed("own.xml", group=False)), nothing).height == 1
        # A group filing with no document behind it has no numbers to win with.
        bare = on_list(listed("-", group=True), listed("own.xml", group=False))
        assert worth_reading(bare, nothing)["xbrl_url"].to_list() == [NEW_HOST + "own.xml"]

    def test_only_the_last_version_of_a_filing_is_fetched(self) -> None:
        again = on_list(listed("first.xml", group=True), listed("again.xml", group=True, hour=12))
        assert worth_reading(again, stored(held("x.xml", 1.0)))["xbrl_url"].to_list() == [
            NEW_HOST + "again.xml"
        ]
        # The last one has been read, so an earlier one has nothing to add.
        assert worth_reading(again, stored(held("again.xml", 1.0))).is_empty()

    def test_only_the_companies_asked_for(self) -> None:
        nothing = stored(held("x.xml", 1.0))
        assert worth_reading(BOTH, nothing, frozenset({"INE999Z01011"})).is_empty()
        assert worth_reading(BOTH, nothing, frozenset({ISIN})).height == 1


class TestTheCommand:
    @pytest.fixture
    def lake(self, tmp_path, monkeypatch):
        FundamentalStore(tmp_path).write(stored(held("own.xml", 6.44)))
        monkeypatch.setattr(repair_results, "_list_everything", lambda client: BOTH)
        monkeypatch.setattr(
            repair_results,
            "fetch_xbrl",
            lambda client, batch, limit, pause: (
                batch.with_columns(pl.lit(24.48).alias("eps_basic")),
                batch.height,
                0,
            ),
        )
        return tmp_path

    def test_it_ends_with_both_and_keeps_the_old_store(self, lake) -> None:
        assert repair_results.run(["--lake", str(lake), "--pause", "0"]) == 0
        rows = FundamentalStore(lake).view().rows
        assert dict(rows.select("consolidated", "eps_basic").iter_rows()) == {
            True: 24.48,
            False: 6.44,
        }
        kept = pl.read_parquet(lake / KEPT / "2024.parquet")
        assert kept.select("consolidated", "eps_basic").rows() == [(True, 6.44)]
        assert sorted(p.name for p in lake.iterdir()) == ["fundamentals", KEPT]

    def test_a_second_run_finds_nothing_to_do(self, lake, capsys) -> None:
        repair_results.run(["--lake", str(lake)])
        after = (lake / "fundamentals" / "2024.parquet").read_bytes()
        kept = (lake / KEPT / "2024.parquet").read_bytes()
        capsys.readouterr()
        assert repair_results.run(["--lake", str(lake)]) == 0
        assert "0 documents to read" in capsys.readouterr().out
        assert (lake / "fundamentals" / "2024.parquet").read_bytes() == after
        assert (lake / KEPT / "2024.parquet").read_bytes() == kept

    def test_a_run_that_was_cut_off_is_finished_by_the_next(self, lake, monkeypatch) -> None:
        reads = repair_results.fetch_xbrl

        def cut_off(*_):
            raise KeyboardInterrupt

        monkeypatch.setattr(repair_results, "fetch_xbrl", cut_off)
        with pytest.raises(KeyboardInterrupt):
            repair_results.run(["--lake", str(lake)])
        half = FundamentalStore(lake).view().rows
        assert dict(half.select("consolidated", "eps_basic").iter_rows()) == {
            True: None,
            False: 6.44,
        }
        monkeypatch.setattr(repair_results, "fetch_xbrl", reads)
        self.test_it_ends_with_both_and_keeps_the_old_store(lake)

    def test_a_list_that_does_not_arrive_changes_nothing(self, lake, monkeypatch) -> None:
        def down(client):
            raise httpx.ConnectError("getaddrinfo failed")

        before = (lake / "fundamentals" / "2024.parquet").read_bytes()
        monkeypatch.setattr(repair_results, "_list_everything", down)
        assert repair_results.run(["--lake", str(lake)]) == 1
        assert (lake / "fundamentals" / "2024.parquet").read_bytes() == before
        assert not (lake / KEPT).exists()
