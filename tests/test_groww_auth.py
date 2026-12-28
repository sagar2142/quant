"""Minting a Groww token -- MASTER_PLAN §21.

Every failure has to say what to do about it. The person reading the message is
locked out of an account during market hours.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal

import httpx
import pytest

from core.clock import UTC, utc_now
from core.secrets import BrokerCredentials, SecretValue
from trading.execution import groww_auth
from trading.execution.groww import GrowwBroker, GrowwRejectedError
from trading.execution.groww_auth import (
    GrowwAuthError,
    MintedToken,
    cached_access_token,
    forget_cached_tokens,
    groww_expiry,
    mint_access_token,
    mint_history,
)


@pytest.fixture(autouse=True)
def no_tokens():
    forget_cached_tokens()
    yield
    forget_cached_tokens()


def answering(response: httpx.Response) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(lambda _request: response))


def mint(response: httpx.Response) -> MintedToken:
    return mint_access_token("key", "secret", client=answering(response))


class TestMinting:
    def test_a_token_comes_back_with_its_expiry(self):
        minted = mint(httpx.Response(200, json={"token": "abc"}))
        assert minted.token == "abc"
        assert utc_now() < minted.expires_at <= utc_now() + timedelta(days=1)

    @pytest.mark.parametrize(
        ("response", "says"),
        [
            (
                httpx.Response(400, json={"error": {"displayMessage": "key not approved"}}),
                "key not approved",
            ),
            (httpx.Response(400, text="<html>"), "bad request"),
            (httpx.Response(429), "150 mints"),
            (httpx.Response(503), "HTTP 503"),
            (httpx.Response(200, json={}), "did not contain a token"),
            (httpx.Response(200, text="<html>"), "did not contain a token"),
            (httpx.Response(200, json={"token": ""}), "empty token"),
        ],
    )
    def test_each_failure_is_named(self, response, says):
        with pytest.raises(GrowwAuthError, match=says):
            mint(response)

    @pytest.mark.parametrize(("key", "secret"), [(" ", "secret"), ("key", " ")])
    def test_a_blank_credential_is_not_sent(self, key, secret):
        with pytest.raises(GrowwAuthError, match="is empty"):
            mint_access_token(key, secret)

    def test_an_unreachable_server_is_named_and_the_client_is_closed(self, monkeypatch):
        def drop(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route", request=request)

        own = httpx.Client(transport=httpx.MockTransport(drop))
        monkeypatch.setattr(groww_auth.httpx, "Client", lambda **_kwargs: own)
        with pytest.raises(GrowwAuthError, match="could not reach Groww"):
            mint_access_token("key", "secret")
        assert own.is_closed


class TestExpiry:
    @pytest.mark.parametrize(
        ("now", "expires"),
        [
            # 05:50 IST: ten minutes of life, not a day.
            (datetime(2026, 9, 1, 0, 20, tzinfo=UTC), datetime(2026, 9, 1, 0, 30, tzinfo=UTC)),
            (datetime(2026, 9, 1, 4, 0, tzinfo=UTC), datetime(2026, 9, 2, 0, 30, tzinfo=UTC)),
        ],
    )
    def test_it_is_six_in_the_morning_in_india(self, now, expires):
        assert groww_expiry(now) == expires


class TestTheCache:
    def test_mints_are_counted(self):
        client = answering(httpx.Response(200, json={"token": "abc"}))
        cached_access_token("key", "secret", client=client)
        cached_access_token("key", "secret", client=client)
        assert mint_history("key") == 1

    def test_an_expired_token_is_not_served_during_the_cooldown(self, monkeypatch):
        """Both conditions at once: too soon to mint, and nothing worth reusing."""
        stale = MintedToken("old", utc_now() - timedelta(minutes=1))
        monkeypatch.setattr(groww_auth, "mint_access_token", lambda *_a, **_k: stale)
        cached_access_token("key", "secret", force=True)
        with pytest.raises(GrowwAuthError, match="credential problem"):
            cached_access_token("key", "secret", force=True, replacing="old")


class TestTheAdapterWithoutAToken:
    def broker(self, client: httpx.Client, *, token: str = "", secret: str = "s") -> GrowwBroker:
        return GrowwBroker(
            credentials=BrokerCredentials(
                broker="groww",
                api_key=SecretValue("key"),
                api_secret=SecretValue(secret),
                access_token=SecretValue(token),
            ),
            instruments={},
            client=client,
        )

    def test_a_mint_that_fails_is_a_refusal(self):
        """No token means no request, so nothing can have reached the venue."""
        with pytest.raises(GrowwRejectedError, match="150 mints"):
            self.broker(answering(httpx.Response(429))).funds()

    def test_a_rejected_token_with_no_secret_cannot_be_replaced(self):
        broker = self.broker(answering(httpx.Response(401)), token="given", secret="")
        with pytest.raises(GrowwRejectedError, match="secret is not set"):
            broker.funds()

    def test_a_body_that_is_not_an_object_is_an_error(self):
        broker = self.broker(answering(httpx.Response(200, json=[1])), token="given")
        with pytest.raises(Exception, match="expected an object"):
            broker.funds()

    def test_its_own_client_is_closed_after_each_call(self, monkeypatch):
        body = {"payload": {"cnc_balance_available": 10, "cnc_margin_used": 0}}
        own = answering(httpx.Response(200, json=body))
        monkeypatch.setattr("trading.execution.groww.httpx.Client", lambda **_kwargs: own)
        broker = self.broker(own, token="given")
        broker.client = None
        assert broker.funds().available == Decimal(10)
        assert own.is_closed

    def test_a_cancel_names_the_order(self, monkeypatch):
        from core.config import settings

        monkeypatch.setattr(type(settings), "require_live_permission", lambda self: None)
        sent: list[str] = []

        def take(request: httpx.Request) -> httpx.Response:
            sent.append(request.content.decode())
            return httpx.Response(200, json={})

        broker = self.broker(httpx.Client(transport=httpx.MockTransport(take)), token="given")
        broker.cancel("GRW-7")
        assert "GRW-7" in sent[0]


def test_it_only_ever_trades_live():
    from trading.execution.orders import TradingMode

    broker = TestTheAdapterWithoutAToken().broker(answering(httpx.Response(200)), token="given")
    assert broker.mode is TradingMode.LIVE


def test_a_number_that_is_not_one_reads_as_zero():
    from trading.execution.groww_rows import as_decimal

    assert [as_decimal(v) for v in ("1.5", None, "n/a")] == [Decimal("1.5"), 0, 0]


class TestCandles:
    def ask(self, body: dict[str, object]) -> list[tuple[int, float, float, float, float, float]]:
        broker = TestTheAdapterWithoutAToken().broker(
            answering(httpx.Response(200, json=body)), token="given"
        )
        return broker.candles("RELIANCE", "a", "b", 5)

    def test_unreadable_rows_are_dropped_and_readable_ones_kept(self):
        rows = [[1, 10, 12, 9, 11, 100], [2, 10], "junk", [3, "x", 1, 1, 1, 1]]
        assert self.ask({"payload": {"candles": rows}}) == [(1, 10.0, 12.0, 9.0, 11.0, 100.0)]

    def test_no_candles_is_an_empty_answer(self):
        assert self.ask({"payload": {}}) == []
