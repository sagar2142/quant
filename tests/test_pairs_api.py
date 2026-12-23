"""The pairs screen — MASTER_PLAN §6.

Cointegration was built, tested and unreachable: `engle_granger`, `hedge_ratio`
and `spread_series` had no caller outside their own tests, so a whole strategy
family was library-only.

Searching every pair is also the textbook way to manufacture a false positive,
which is why the symbol list is capped and the trial count is stated.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta
from itertools import combinations

import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from core.clock import UTC

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def client() -> TestClient:
    from apps.api.main import app

    return TestClient(app, raise_server_exceptions=False)


BANKS = "HDFCBANK,ICICIBANK,AXISBANK,KOTAKBANK,SBIN,INDUSINDBK"

#: How many of the six share the trend and nothing else. The rest wander off.
TIED = 3


@pytest.fixture(scope="module", autouse=True)
def prices():
    """Six names, three of them tied to one trend.

    These read the lake and asked Yahoo for corporate actions. Without a lake
    they failed; with one, whether a pair existed at all was up to the market,
    and a test about tradable pairs could pass by there being none.
    """
    rng = np.random.default_rng(7)
    days = 520
    trend = np.cumsum(rng.normal(0, 0.012, days))
    start = datetime(2024, 1, 1, tzinfo=UTC)
    frames = []
    for index, name in enumerate(BANKS.split(",")):
        own = rng.normal(0, 0.004, days)
        if index >= TIED:
            own = np.cumsum(rng.normal(0, 0.012, days))
        close = 500.0 * np.exp(trend + own)
        frames.append(
            pl.DataFrame(
                {
                    "instrument_id": f"NSE:INE{index:03d}A01010",
                    "symbol": name,
                    "event_time": [start + timedelta(days=d) for d in range(days)],
                    **dict.fromkeys(("open", "high", "low", "close"), close),
                    "volume": 1e6,
                }
            )
        )
    history = pl.concat(frames)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("apps.api.pairs._panel", lambda _venue: history)
        patch.setattr("apps.api.pairs.load_actions", lambda _history, _symbols: {})
        yield


class TestPairsScreen:
    def test_every_unordered_pair_is_tested(self, client: TestClient) -> None:
        """Which pair cointegrates is exactly what is not known in advance."""
        found = client.get(f"/pairs?symbols={BANKS}&sessions=500").json()
        # 6 names -> 6*5/2 = 15 pairs.
        assert found["tested"] == 15

    def test_one_symbol_is_refused(self, client: TestClient) -> None:
        assert client.get("/pairs?symbols=SBIN").status_code == 422

    def test_unknown_symbols_are_refused_not_emptied(self, client: TestClient) -> None:
        response = client.get("/pairs?symbols=NOTREAL1,NOTREAL2&sessions=500")
        assert response.status_code == 404

    def test_the_verdict_needs_both_tests_to_agree(self, client: TestClient) -> None:
        """A spread can reject the unit root and still not be stationary.

        ADF alone would call that a pair. The report carries the verdict so a
        reader can see why a low p-value did not become a `true`.
        """
        rows = client.get(f"/pairs?symbols={BANKS}&sessions=500").json()["rows"]
        for row in rows:
            if row["cointegrated"]:
                assert row["spread_verdict"] == "STATIONARY"
            else:
                assert row["spread_verdict"] != "STATIONARY"

    def test_tradable_is_stricter_than_cointegrated(self, client: TestClient) -> None:
        """A spread that takes a year to close is a directional position."""
        rows = client.get(f"/pairs?symbols={BANKS}&sessions=500").json()["rows"]
        for row in rows:
            if row["tradable"]:
                assert row["cointegrated"]

    def test_the_tied_names_are_found(self, client: TestClient) -> None:
        """Without this, every test above passes on a screen that finds nothing.

        Not that nothing else is: twelve untied pairs at the five percent level
        produce a false one now and then, which is what the note is for.
        """
        rows = client.get(f"/pairs?symbols={BANKS}&sessions=500").json()["rows"]
        found = {(r["a"], r["b"]) for r in rows if r["tradable"]}
        tied = set(combinations(sorted(BANKS.split(",")[:TIED]), 2))
        assert tied <= found
        assert len(found) < len(rows) / 2

    def test_tradable_pairs_sort_first(self, client: TestClient) -> None:
        rows = client.get(f"/pairs?symbols={BANKS}&sessions=500").json()["rows"]
        flags = [r["tradable"] for r in rows]
        assert flags == sorted(flags, reverse=True)

    def test_the_note_declares_the_trial_count(self, client: TestClient) -> None:
        """Fifteen tests and one significant result is not one significant
        result — the count is what makes the p-value readable."""
        found = client.get(f"/pairs?symbols={BANKS}&sessions=500").json()
        assert str(found["tested"]) in found["note"]

    def test_a_half_life_that_is_not_finite_is_null(self, client: TestClient) -> None:
        """Never zero: a spread that does not revert has no half-life, and
        zero would read as one that reverts instantly."""
        rows = client.get(f"/pairs?symbols={BANKS}&sessions=500").json()["rows"]
        for row in rows:
            assert row["half_life_bars"] is None or row["half_life_bars"] > 0
