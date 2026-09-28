"""Candles — MASTER_PLAN §1.2, §12.6.

Two sources and one boundary. Daily and weekly come from the stored panel,
because a bhavcopy is one row per session. Everything finer comes from Yahoo,
because Groww does not sell it: `/historical/candle/range` answers 403 on a key
without that entitlement while the trading endpoints on the same token answer
200, so intraday had no source at all and every button offering it failed.

Nothing here touches the network.
"""

from __future__ import annotations

import httpx
import pytest
from fastapi import HTTPException

from apps.api.candles import BY_KEY, _from_yahoo, _intraday_available
from data.feeds import yahoo_candles
from data.feeds.yahoo_candles import (
    YAHOO_INTERVALS,
    CandleFetchError,
    fetch_candles,
    yahoo_symbol,
)


def transport(handler: object) -> httpx.Client:
    """A client backed by a handler instead of a socket."""
    return httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]


def body(stamps: list[int], closes: list[float | None]) -> dict[str, object]:
    """Yahoo's shape, trimmed to what this module reads."""
    return {
        "chart": {
            "error": None,
            "result": [
                {
                    "timestamp": stamps,
                    "indicators": {
                        "quote": [
                            {
                                "open": list(closes),
                                "high": list(closes),
                                "low": list(closes),
                                "close": closes,
                                "volume": [100] * len(stamps),
                            }
                        ]
                    },
                }
            ],
        }
    }


def answering(payload: dict[str, object], status: int = 200) -> httpx.Client:
    return transport(lambda request: httpx.Response(status, json=payload))


class TestIntradayNeedsNoAccount:
    """It needed a broker, and then it needed the right broker.

    This asked `live_gates` first, so charting a one-minute bar required the
    system to be armed for real trading and the reason it gave pointed at a
    setting the operator should not change. It then asked `credential_gate`,
    which was right while Groww was the source and wrong the moment it stopped
    being one. The candle source now wants no credentials, no account and no
    plane, so the only question left is whether it publishes the interval.
    """

    @pytest.mark.parametrize("key", ["1m", "5m", "15m", "1h"])
    def test_every_offered_intraday_interval_is_available(self, key: str) -> None:
        usable, _ = _intraday_available(BY_KEY[key])
        assert usable is True

    def test_availability_takes_no_session(self) -> None:
        """There is no argument to pass, which is the point: the answer is the
        same for a signed-out visitor and a funded account."""
        import inspect

        assert list(inspect.signature(_intraday_available).parameters) == ["interval"]

    def test_intervals_the_source_does_not_publish_are_not_offered(self) -> None:
        """10m and 4H were on the toolbar and could never be served. Folding
        finer bars into them would put a number on screen no source published,
        and on a 6h15m session a 4H bar is one bar and a stub."""
        assert "4h" not in BY_KEY
        assert "10m" not in BY_KEY
        with pytest.raises(CandleFetchError, match="does not serve"):
            fetch_candles("RELIANCE", "4h", 5, client=answering({}))


class TestTheWindowIsCappedRatherThanTruncated:
    """Yahoo returns fewer bars rather than an error when the range exceeds
    what it holds, so asking for too much loses data without saying so.
    """

    def test_one_minute_is_held_to_seven_days(self) -> None:
        seen: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(dict(request.url.params))
            return httpx.Response(200, json=body([1, 2], [10.0, 11.0]))

        fetch_candles("RELIANCE", "1m", 60, client=transport(handler))
        assert seen["range"] == "7d"
        assert seen["interval"] == "1m"

    def test_the_hourly_ceiling_is_sixty_days(self) -> None:
        seen: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(dict(request.url.params))
            return httpx.Response(200, json=body([1], [10.0]))

        fetch_candles("RELIANCE", "1h", 900, client=transport(handler))
        assert seen["range"] == "60d"
        # Our key is "1h"; Yahoo calls the same thing "60m".
        assert seen["interval"] == "60m"

    def test_the_ceilings_match_what_the_console_is_told(self) -> None:
        """The interval list quotes these to the operator, and a button greyed
        at the wrong span is wrong in either direction."""
        for key, (_, ceiling) in YAHOO_INTERVALS.items():
            assert BY_KEY[key].max_span_days == ceiling
            assert BY_KEY[key].history_days == ceiling


class TestAFormingBarIsDroppedWholeOrNotAtAll:
    """A bar still forming arrives with nulls in it, and a null drawn as zero
    is a candle that wicks to the axis.
    """

    def test_incomplete_bars_are_dropped(self) -> None:
        got = fetch_candles(
            "RELIANCE", "5m", 5, client=answering(body([1, 2, 3], [10.0, None, 12.0]))
        )
        assert got.close == [10.0, 12.0]

    def test_every_series_stays_the_same_length(self) -> None:
        """Dropped by index across all five at once. Filtering them one at a
        time is how a close ends up beside another bar's volume."""
        got = fetch_candles(
            "RELIANCE", "5m", 5, client=answering(body([1, 2, 3, 4], [10.0, None, 12.0, None]))
        )
        assert {
            len(got.timestamps),
            len(got.open),
            len(got.high),
            len(got.low),
            len(got.close),
            len(got.volume),
        } == {2}


class TestTheSymbolCarriesItsVenue:
    def test_each_venue_has_its_own_namespace(self) -> None:
        assert yahoo_symbol("RELIANCE", "NSE") == "RELIANCE.NS"
        assert yahoo_symbol("RELIANCE", "BSE") == "RELIANCE.BO"

    def test_an_unknown_venue_is_refused_rather_than_guessed(self) -> None:
        with pytest.raises(CandleFetchError, match="no Yahoo namespace"):
            yahoo_symbol("RELIANCE", "MCX")


class TestASourceFailureSaysWhoFailed:
    """This server is fine and the one upstream of it is not. A bare failure
    sends an operator into their own logs looking for a fault of their own.
    """

    def test_a_refusal_becomes_a_502_naming_the_source(self, monkeypatch) -> None:
        def refuse(*args: object, **kwargs: object) -> object:
            raise CandleFetchError("Yahoo returned HTTP 429")

        monkeypatch.setattr(yahoo_candles, "fetch_candles", refuse)
        with pytest.raises(HTTPException) as caught:
            _from_yahoo("RELIANCE", "NSE", 5, BY_KEY["5m"])
        assert caught.value.status_code == 502
        assert "Yahoo" in str(caught.value.detail)

    def test_an_empty_series_is_never_invented(self) -> None:
        """A blank chart reads as a security that did not trade rather than a
        request that failed."""
        with pytest.raises(CandleFetchError):
            fetch_candles("RELIANCE", "5m", 5, client=answering({}, status=500))

    def test_a_bad_payload_is_refused_not_parsed_into_nothing(self) -> None:
        with pytest.raises(CandleFetchError, match="no chart block"):
            fetch_candles("RELIANCE", "5m", 5, client=answering({"nope": 1}))
