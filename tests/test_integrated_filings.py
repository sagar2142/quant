"""The feed that carries current quarterly results — MASTER_PLAN §3.3, §6.

The archive feed stops at the quarter ending December 2024, because SEBI's
integrated filing replaced the standalone financial-result submission from
March 2025. Nothing said so: the store held 45,090 filings, 95% with numbers,
and a clean quality gate, every one of them old.

These pin what that cost. A feed that truncates must not look like a quarter
nobody reported in, and a filing whose symbol cannot be resolved must be named
rather than written under a guessed identity.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from itertools import pairwise

import polars as pl
import pytest

from data.feeds.nse_integrated import (
    integrated_url,
    parse_integrated,
    resolve_isins,
)
from data.feeds.nse_results import ResultsFormatError


def row(**over: object) -> dict[str, object]:
    base = {
        "symbol": "INTERARCH",
        "cmName": "Interarch Building Solutions Limited",
        "qe_Date": "31-Mar-2025",
        "creation_Date": "19-Sep-2026 15:19:04",
        "consolidated": "Standalone",
        "audited": "Audited",
        "xbrl": "https://nsearchives.nseindia.com/corporate/xbrl/INTEGRATED_FILING_INDAS_1",
    }
    return {**base, **over}


def payload(rows: list[dict[str, object]], total: int | None = None) -> bytes:
    body = {
        "data": rows,
        "page": -1,
        "size": 20,
        "totalCount": total if total is not None else len(rows),
    }
    return json.dumps(body).encode()


class TestTheUrl:
    def test_the_window_and_page_are_carried(self) -> None:
        url = integrated_url("01-03-2025", "20-09-2026", page=3, size=50)
        assert "from_date=01-03-2025" in url
        assert "to_date=20-09-2026" in url
        assert "page=3" in url
        assert "size=50" in url


class TestParsing:
    def test_a_filing_becomes_a_store_row(self) -> None:
        frame, total = parse_integrated(payload([row()]))
        assert total == 1
        got = frame.row(0, named=True)
        assert got["symbol"] == "INTERARCH"
        assert got["period_end"] == date(2025, 3, 31)
        # Derived from the quarter end, three months back.
        assert got["period_start"] == date(2025, 1, 1)
        assert got["receive_time"].year == 2026
        assert got["consolidated"] is False
        assert got["audited"] is True

    def test_consolidated_is_read_from_the_word(self) -> None:
        frame, _ = parse_integrated(payload([row(consolidated="Consolidated")]))
        assert frame.row(0, named=True)["consolidated"] is True

    def test_the_xbrl_link_gains_its_extension(self) -> None:
        """The archive's links end in `.xml` and these do not; the fetcher
        checks the suffix before spending a request."""
        frame, _ = parse_integrated(payload([row()]))
        assert frame.row(0, named=True)["xbrl_url"].endswith(".xml")

    def test_a_december_quarter_starts_in_october(self) -> None:
        frame, _ = parse_integrated(payload([row(qe_Date="31-Dec-2025")]))
        got = frame.row(0, named=True)
        assert got["period_start"] == date(2025, 10, 1)
        assert got["period_end"] == date(2025, 12, 31)

    def test_the_total_is_reported_not_the_page_size(self) -> None:
        """The caller walks pages until it has the total. A page mistaken for
        the whole window is a feed that silently truncates."""
        _frame, total = parse_integrated(payload([row()], total=44_641))
        assert total == 44_641

    def test_a_row_missing_its_dates_is_skipped_not_guessed(self) -> None:
        frame, total = parse_integrated(payload([row(), row(symbol="X", qe_Date="")]))
        assert frame.height == 1
        # The total still reports what the endpoint claimed, so the shortfall
        # is visible rather than absorbed.
        assert total == 2

    def test_a_non_json_body_is_refused(self) -> None:
        with pytest.raises(ResultsFormatError, match="not JSON"):
            parse_integrated(b"<html>rate limited</html>")

    def test_a_body_without_a_data_array_is_refused(self) -> None:
        """A layout change fails loudly. Returning nothing would read as a week
        in which nobody filed."""
        with pytest.raises(ResultsFormatError, match="no data array"):
            parse_integrated(json.dumps({"page": 1, "size": 20}).encode())


class TestResolvingIdentity:
    def test_the_isin_comes_from_the_panel(self) -> None:
        frame, _ = parse_integrated(payload([row()]))
        resolved, missing = resolve_isins(frame, {"INTERARCH": "INE000A01011"})
        assert missing == []
        assert resolved.row(0, named=True)["isin"] == "INE000A01011"

    def test_an_unresolvable_symbol_is_named_and_dropped(self) -> None:
        """The store keys on ISIN (§1.1). Inventing one from the symbol would
        attach a company's numbers to whichever listing holds that ticker."""
        frame, _ = parse_integrated(payload([row(), row(symbol="SMEONLY")]))
        resolved, missing = resolve_isins(frame, {"INTERARCH": "INE000A01011"})
        assert resolved.height == 1
        assert missing == ["SMEONLY"]

    def test_the_schema_survives_resolution(self) -> None:
        from data.feeds.nse_results import FILING_SCHEMA

        frame, _ = parse_integrated(payload([row()]))
        resolved, _missing = resolve_isins(frame, {"INTERARCH": "INE000A01011"})
        assert list(resolved.columns) == list(FILING_SCHEMA)

    def test_nothing_resolvable_yields_an_empty_frame_not_an_error(self) -> None:
        frame, _ = parse_integrated(payload([row()]))
        resolved, missing = resolve_isins(frame, {})
        assert resolved.is_empty()
        assert missing == ["INTERARCH"]

    def test_an_empty_frame_passes_through(self) -> None:
        empty = pl.DataFrame(schema={"symbol": pl.String()})
        resolved, missing = resolve_isins(empty, {"A": "B"})
        assert resolved.is_empty()
        assert missing == []


class TestWalkingTheWindow:
    """`totalCount` is not a termination signal on this endpoint.

    The same window answered 44,641 on one call and 15 on another. A walk that
    stopped when its running count reached the claim ended a backfill after ten
    pages, having written five hundred filings and printed "500 of 15 claimed"
    with nothing reading as wrong.
    """

    @staticmethod
    def _client(pages: list[list[dict[str, object]]], totals: list[int]):
        import httpx

        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            index = calls["n"]
            calls["n"] += 1
            rows = pages[index] if index < len(pages) else []
            total = totals[index] if index < len(totals) else 0
            return httpx.Response(200, json={"data": rows, "totalCount": total})

        return httpx.Client(transport=httpx.MockTransport(handler)), calls

    def test_a_later_page_cannot_shrink_the_walk(self) -> None:
        from apps.cli.ingest_integrated import fetch_window
        from data.feeds.nse_integrated import PAGE_SIZE

        full = [row(symbol=f"S{i:03d}") for i in range(PAGE_SIZE)]
        # Second page claims fifteen; the walk must not believe it and stop.
        client, _calls = self._client([full, full, [row(symbol="LAST")]], [44_641, 15, 15])
        with client:
            frame, claimed, capped = fetch_window(client, "01-03-2025", "21-09-2026", 0.0)
        assert frame.height == PAGE_SIZE * 2 + 1
        assert claimed == 44_641
        assert capped is False

    def test_a_short_page_ends_the_window(self) -> None:
        from apps.cli.ingest_integrated import fetch_window
        from data.feeds.nse_integrated import PAGE_SIZE

        full = [row(symbol=f"S{i:03d}") for i in range(PAGE_SIZE)]
        client, calls = self._client([full, [row(symbol="TAIL")]], [999, 999])
        with client:
            frame, _claimed, capped = fetch_window(client, "01-03-2025", "21-09-2026", 0.0)
        assert frame.height == PAGE_SIZE + 1
        assert capped is False
        # Two pages fetched, not a third: a short page is the end.
        assert calls["n"] == 2

    def test_hitting_the_cap_is_reported(self, monkeypatch) -> None:
        """The one truncation this can detect, since the count cannot be
        trusted for it."""
        import apps.cli.ingest_integrated as module
        from data.feeds.nse_integrated import PAGE_SIZE

        monkeypatch.setattr(module, "MAX_PAGES", 3)
        full = [row(symbol=f"S{i:03d}") for i in range(PAGE_SIZE)]
        client, _calls = self._client([full] * 5, [9_999] * 5)
        with client:
            frame, _claimed, capped = module.fetch_window(client, "01-03-2025", "21-09-2026", 0.0)
        assert capped is True
        assert frame.height == PAGE_SIZE * 3


class TestTransientFailures:
    """A multi-hour backfill must survive one bad lookup.

    The first full run died on `getaddrinfo failed` partway through and took
    hours of fetching with it. Anything that long meets a transient failure
    eventually; treating the first one as fatal is what makes it expensive.
    """

    def test_a_blip_is_retried_not_fatal(self) -> None:
        import httpx

        from apps.cli.ingest_integrated import _get

        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] < 3:
                raise httpx.ConnectError("[Errno 11001] getaddrinfo failed")
            return httpx.Response(200, json={"data": [], "totalCount": 0})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            response = _get(client, "https://example.test/x", 0.0)
        assert response.status_code == 200
        assert calls["n"] == 3

    def test_a_sustained_outage_is_refused_not_written(self) -> None:
        """Raised, not returned empty. A partial window written as if whole is
        the failure this feed has already had once."""
        import httpx

        from apps.cli.ingest_integrated import ATTEMPTS, _get

        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            raise httpx.ConnectError("down")

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            pytest.raises(ResultsFormatError, match="attempts failed"),
        ):
            _get(client, "https://example.test/x", 0.0)
        assert calls["n"] == ATTEMPTS


class TestSlicingTheWindow:
    """An eighteen-month backfill is written in pieces, not at the end.

    The whole window in one walk is four hundred-odd pages and tens of
    thousands of documents, and losing the connection anywhere in it discards
    everything fetched. That happened at page 470.
    """

    def test_a_window_is_cut_into_inclusive_slices(self) -> None:
        from apps.cli.ingest_integrated import _slices

        cuts = _slices(date(2026, 1, 1), date(2026, 3, 31), 30)
        assert cuts[0] == (date(2026, 1, 1), date(2026, 1, 30))
        assert cuts[1][0] == date(2026, 1, 31)
        # The last slice stops at the window's end, never past it.
        assert cuts[-1][1] == date(2026, 3, 31)

    def test_the_slices_cover_the_window_without_overlapping(self) -> None:
        from apps.cli.ingest_integrated import _slices

        lo, hi = date(2025, 3, 1), date(2026, 9, 21)
        cuts = _slices(lo, hi, 30)
        assert cuts[0][0] == lo
        assert cuts[-1][1] == hi
        for earlier, later in pairwise(cuts):
            # Contiguous: a day between two slices is a day nobody fetches.
            assert later[0] == earlier[1] + timedelta(days=1)

    def test_a_window_shorter_than_a_slice_is_one_slice(self) -> None:
        from apps.cli.ingest_integrated import _slices

        assert _slices(date(2026, 9, 1), date(2026, 9, 3), 30) == [
            (date(2026, 9, 1), date(2026, 9, 3))
        ]

    def test_a_single_day_still_produces_a_slice(self) -> None:
        from apps.cli.ingest_integrated import _slices

        day = date(2026, 9, 21)
        assert _slices(day, day, 30) == [(day, day)]
