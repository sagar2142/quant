"""The Groww adapter — MASTER_PLAN §8, §21.

No test here touches the network. What is worth pinning is not that a happy
path parses, but that the three ways this broker differs from Kite are handled
rather than papered over: the daily token expiry, the absent trades feed, and
symbol-versus-ISIN addressing.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import ClassVar

import httpx
import pytest

from core.clock import UTC
from core.instruments import AssetClass, Currency, Exchange, Instrument, InstrumentId
from core.orders import OrderType, Side
from core.secrets import BrokerCredentials, SecretValue
from trading.execution.broker import BrokerError
from trading.execution.orders import Order, TradingMode

RELIANCE = InstrumentId("NSE:INE002A01018")


def credentials(token: str = "a-live-token", secret: str = "a-secret") -> BrokerCredentials:
    """What Groww actually issues: a key and a secret. The token is derived."""
    return BrokerCredentials(
        broker="groww",
        api_key=SecretValue("a-key"),
        api_secret=SecretValue(secret),
        access_token=SecretValue(token),
    )


def instruments() -> dict[InstrumentId, Instrument]:
    return {
        RELIANCE: Instrument(
            instrument_id=RELIANCE,
            symbol="RELIANCE",
            asset_class=AssetClass.EQUITY,
            exchange=Exchange.NSE,
            currency=Currency.INR,
            tick_size=Decimal("0.05"),
        )
    }


def an_order(quantity: int = 1) -> Order:
    return Order(
        strategy_id="test",
        instrument_id=RELIANCE,
        side=Side.BUY,
        quantity=Decimal(quantity),
        order_type=OrderType.MARKET,
        mode=TradingMode.LIVE,
        decision_time=datetime(2026, 9, 1, 10, 0, tzinfo=UTC),
    )


def transport(handler) -> httpx.Client:
    """An httpx client backed by a handler instead of a socket."""
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def live(monkeypatch):
    """Pretend the environment permits live trading.

    The adapter refuses to construct otherwise, which is the correct default
    and is asserted separately below.
    """
    from core.config import settings

    monkeypatch.setattr(type(settings), "require_live_permission", lambda self: None)
    return settings


def broker(live, handler, credentials_=None, **kwargs):
    from trading.execution.groww import GrowwBroker

    _ = live
    return GrowwBroker(
        credentials=credentials_ or credentials(),
        instruments=instruments(),
        client=transport(handler),
        **kwargs,
    )


class TestItRefusesToExist:
    def test_construction_needs_only_credentials(self, monkeypatch):
        """Reading is not trading, so building the adapter does not need the plane.

        The guard used to fire here, and the cost was every read: funds,
        positions, the order book and intraday candles all died constructing
        this in paper mode, which is the state the system is supposed to be in.
        The permission moved to `submit` and `cancel`, asserted below.
        """
        from core.config import settings
        from trading.execution.groww import GrowwBroker

        def refuse(self) -> None:
            raise PermissionError("live trading blocked")

        monkeypatch.setattr(type(settings), "require_live_permission", refuse)
        assert GrowwBroker(credentials=credentials(), instruments=instruments())

    def test_an_order_still_needs_live_permission(self, monkeypatch):
        """Guard 1, moved rather than removed -- and now checked per order.

        Groww's `submit` had no permission check of its own; it relied entirely
        on the constructor being unreachable outside a live environment. Moving
        the guard without adding this would have left the order path open.
        """
        from core.config import settings
        from trading.execution.groww import GrowwBroker

        built = GrowwBroker(credentials=credentials(), instruments=instruments())

        def refuse(self) -> None:
            raise PermissionError("live trading blocked")

        monkeypatch.setattr(type(settings), "require_live_permission", refuse)
        with pytest.raises(PermissionError, match="live trading blocked"):
            built.submit(an_order(), Decimal(500))

    def test_a_cancel_still_needs_live_permission(self, monkeypatch):
        """Cancelling reaches the venue too."""
        from core.config import settings
        from trading.execution.groww import GrowwBroker

        built = GrowwBroker(credentials=credentials(), instruments=instruments())

        def refuse(self) -> None:
            raise PermissionError("live trading blocked")

        monkeypatch.setattr(type(settings), "require_live_permission", refuse)
        with pytest.raises(PermissionError, match="live trading blocked"):
            built.cancel("GRW123")

    def test_a_paper_order_is_refused(self, live):
        """Guard 2, which Groww never had: a mode mismatch is how a paper order
        reaches a real venue. Kite has always checked this; Groww did not."""
        from trading.execution.groww import GrowwBroker

        built = GrowwBroker(credentials=credentials(), instruments=instruments())
        paper = Order(
            strategy_id="test",
            instrument_id=RELIANCE,
            side=Side.BUY,
            quantity=Decimal(1),
            order_type=OrderType.MARKET,
            mode=TradingMode.PAPER,
            decision_time=datetime(2026, 9, 1, 10, 0, tzinfo=UTC),
        )
        with pytest.raises(BrokerError, match="only LIVE orders"):
            built.submit(paper, Decimal(500))

    def test_neither_a_token_nor_a_secret_is_refused(self, live):
        """A key alone cannot trade: without a secret there is nothing to mint
        a token from, and without a token there is nothing to present."""
        from trading.execution.groww import GrowwBroker

        with pytest.raises(BrokerError, match="API key and secret"):
            GrowwBroker(credentials=credentials(token="", secret=""), instruments=instruments())

    def test_a_secret_alone_is_enough(self, live):
        """The ordinary case. Groww hands out a key and a secret; the token is
        minted from them on first use, so demanding one up front was demanding
        a value the operator never had."""
        from trading.execution.groww import GrowwBroker

        assert GrowwBroker(credentials=credentials(token=""), instruments=instruments())


class TestTheDailyToken:
    def test_a_401_mints_a_fresh_token_and_retries(self, live):
        """The token dies at 06:00 IST every morning, mid-session for anyone
        who started before it. One re-mint and a retry, rather than an error
        the operator has to act on."""
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url.path))
            if request.url.path.endswith("/token/api/access"):
                return httpx.Response(200, json={"token": "a-fresh-token"})
            # Unauthorised once, then accepted with the new token.
            if seen.count("/v1/order/list") == 1:
                return httpx.Response(401, json={"error": "unauthorized"})
            return httpx.Response(200, json={"payload": {"order_list": []}})

        assert broker(live, handler, credentials_=credentials(token="")).orders() == []
        assert any(path.endswith("/token/api/access") for path in seen), "should have minted"

    def test_a_second_401_is_a_real_failure(self, live):
        """One retry, not a loop. A key that is simply wrong must surface as
        wrong rather than as an endless re-mint."""

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/token/api/access"):
                return httpx.Response(200, json={"token": "a-fresh-token"})
            return httpx.Response(401, json={"error": "unauthorized"})

        with pytest.raises(BrokerError, match="Check the API key and secret"):
            broker(live, handler, credentials_=credentials(token="")).orders()

    def test_other_failures_are_not_called_a_token_problem(self, live):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="upstream exploded")

        with pytest.raises(BrokerError, match="HTTP 500"):
            broker(live, handler).orders()


class TestFillsAreNotAvailable:
    def test_it_raises_rather_than_returning_an_empty_list(self, live):
        """The load-bearing test.

        Groww documents no trades endpoint. An empty list is the claim
        "nothing filled", which this adapter cannot establish, and
        reconciliation would believe it — which is how a real fill goes
        unnoticed (§9).
        """

        def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - never called
            return httpx.Response(200, json={})

        with pytest.raises(BrokerError, match="no trades endpoint"):
            broker(live, handler).fills_since(None)


class TestOrders:
    def test_it_sends_the_symbol_not_the_isin(self, live):
        """Groww addresses orders by trading symbol; this system keys positions
        on ISIN. Sending the id would be an order the venue cannot match."""
        seen: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            seen.update(json.loads(request.content))
            return httpx.Response(200, json={"payload": {"groww_order_id": "GRW-1"}})

        assert broker(live, handler).submit(an_order(), Decimal(1300)) == "GRW-1"
        assert seen["trading_symbol"] == "RELIANCE"
        assert seen["segment"] == "CASH"
        assert seen["transaction_type"] == "BUY"

    def test_an_unknown_symbol_is_refused_rather_than_guessed(self, live):
        def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
            return httpx.Response(200, json={})

        from trading.execution.groww import GrowwBroker

        empty = GrowwBroker(credentials=credentials(), instruments={}, client=transport(handler))
        with pytest.raises(BrokerError, match="no trading symbol known"):
            empty.submit(an_order(), Decimal(1300))

    def test_a_response_without_an_id_is_an_error(self, live):
        """Never fabricate an order id. A caller that believes an order exists
        when it does not is worse off than one that saw an error."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"payload": {}})

        with pytest.raises(BrokerError, match="returned no id"):
            broker(live, handler).submit(an_order(), Decimal(1300))

    def test_the_session_budget_is_a_circuit_breaker(self, live):
        def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
            return httpx.Response(200, json={"payload": {"groww_order_id": "GRW-1"}})

        small = broker(live, handler, session_notional_budget=Decimal(1000))
        with pytest.raises(BrokerError, match="session budget"):
            small.submit(an_order(quantity=10), Decimal(1300))


class TestPositions:
    def test_positions_are_keyed_on_isin(self, live):
        """§1.1: a symbol can wear more than one ISIN over its life, so the
        ISIN is the identity wherever Groww supplies it."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "payload": {
                        "positions": [
                            {
                                "trading_symbol": "RELIANCE",
                                "symbol_isin": "INE002A01018",
                                "quantity": 5,
                                "net_price": 1287.5,
                            }
                        ]
                    }
                },
            )

        held = broker(live, handler).positions()
        assert len(held) == 1
        assert str(held[0].instrument_id) == "NSE:INE002A01018"
        assert held[0].average_price == Decimal("1287.5")

    def test_flat_positions_are_dropped(self, live):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"payload": {"positions": [{"trading_symbol": "X", "quantity": 0}]}},
            )

        assert broker(live, handler).positions() == []

    def test_holdings_are_not_positions(self, live):
        """A position is today's net exposure; a holding is what is in demat.
        They differ for anything bought today and unsettled."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "payload": {
                        "holdings": [
                            {"isin": "INE002A01018", "quantity": 12, "average_price": 1200.0}
                        ]
                    }
                },
            )

        held = broker(live, handler).holdings()
        assert held[0].quantity == Decimal(12)
        assert held[0].average_price == Decimal("1200.0")


class TestResponseShapes:
    def test_an_unrecognised_shape_yields_nothing_rather_than_raising(self, live):
        """A portfolio screen that cannot parse one endpoint should still
        render the rest."""

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"payload": {"unexpected": "shape"}})

        assert broker(live, handler).positions() == []

    def test_a_non_json_body_is_named(self, live):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="<html>maintenance</html>")

        with pytest.raises(BrokerError, match="non-JSON"):
            broker(live, handler).orders()


class TestTheMintBudgetSurvivesAPerRequestBroker:
    """150 mints a day, shared by everything holding the key.

    The token was cached on the instance, and `broker_for` builds an adapter
    per request -- deliberately, so a session notional budget cannot be spent
    across unrelated requests. So the cache lived exactly one request. Once
    reads stopped needing a live environment, the console's one-second `/vitals`
    poll reached this path: 150 mints in two and a half minutes, then a locked
    out account for the rest of the day, during market hours.
    """

    def _counting_mint(self, monkeypatch) -> list[int]:
        """Count mints and hand back a token that is fresh for an hour."""
        from datetime import timedelta

        from core.clock import utc_now
        from trading.execution import groww_auth

        groww_auth.forget_cached_tokens()
        calls: list[int] = []

        def fake(api_key, secret, client=None):
            calls.append(1)
            return groww_auth.MintedToken(
                token=f"minted-{len(calls)}", expires_at=utc_now() + timedelta(hours=1)
            )

        monkeypatch.setattr(groww_auth, "mint_access_token", fake)
        return calls

    def test_separate_brokers_share_one_token(self, live, monkeypatch):
        """The property that matters: a per-request adapter is not a per-request mint."""
        from trading.execution.groww import GrowwBroker

        calls = self._counting_mint(monkeypatch)
        for _ in range(25):
            built = GrowwBroker(credentials=credentials(token=""), instruments=instruments())
            assert built._access_token() == "minted-1"
        assert len(calls) == 1

    def test_a_forced_remint_still_mints(self, live, monkeypatch):
        """The 401 retry must be able to replace the token it just failed with."""
        from trading.execution.groww import GrowwBroker

        calls = self._counting_mint(monkeypatch)
        built = GrowwBroker(credentials=credentials(token=""), instruments=instruments())
        assert built._access_token() == "minted-1"
        assert built._access_token(force=True) == "minted-2"
        assert len(calls) == 2

    def test_an_explicit_token_is_never_minted_over(self, live, monkeypatch):
        """Someone who set a token out of band chose that credential."""
        from trading.execution.groww import GrowwBroker

        calls = self._counting_mint(monkeypatch)
        built = GrowwBroker(credentials=credentials(token="chosen"), instruments=instruments())
        assert built._access_token() == "chosen"
        assert not calls


class TestFundsReadTheFieldsGrowwActuallySends:
    """Every funds read raised, so the bar reported no account.

    `parse_funds` looked for `net_available_margin` and `available_margin`.
    A live `/margins/detail/user` returns neither: the equity block holds
    `cnc_balance_available`, `cnc_margin_used`, `mis_balance_available`,
    `mis_margin_used` and `net_equity_margin_used`.
    """

    #: The shape of a real response, trimmed to the equity block.
    LIVE: ClassVar[dict] = {
        "status": "SUCCESS",
        "payload": {
            "clear_cash": 0.0,
            "equity_margin_details": {
                "net_equity_margin_used": 120.0,
                "cnc_margin_used": 100.0,
                "mis_margin_used": 20.0,
                "cnc_balance_available": 4500.0,
                "mis_balance_available": 900.0,
            },
        },
    }

    def test_it_reads_the_cnc_balance(self):
        """CNC, because CNC is what this system trades -- delivery, never MIS."""
        from trading.execution.groww_rows import parse_funds

        funds = parse_funds(self.LIVE)
        assert funds.available == Decimal("4500.0")
        assert funds.used == Decimal("100.0")

    def test_a_zero_balance_is_an_answer_not_a_failure(self):
        """An unfunded account reports zero. That is Groww's answer, not a miss."""
        from trading.execution.groww_rows import parse_funds

        body = {"payload": {"equity_margin_details": {"cnc_balance_available": 0.0}}}
        assert parse_funds(body).available == Decimal(0)

    def test_an_unrecognised_shape_still_raises(self):
        """Absent is not zero. A limit sized against an invented balance either
        blocks everything or trades real money on a guess."""
        from trading.execution.groww_rows import parse_funds

        with pytest.raises(BrokerError, match="no available margin"):
            parse_funds({"payload": {"equity_margin_details": {"something_else": 1.0}}})


class TestABurstOfRejectionsCostsOneMint:
    """Groww allows 150 mints a day and reaching it locks the account out
    until 06:00 IST.

    The 401 retry asked for a forced mint, and `broker_for` builds an adapter
    per request, so `_retried` reset with every request. A persistent 401
    therefore minted once per request -- and the console polls once a second,
    which is the whole allowance in two and a half minutes, during market
    hours. This happened.
    """

    def _counted(self, monkeypatch) -> list[int]:
        from datetime import timedelta

        from core.clock import utc_now
        from trading.execution import groww_auth

        groww_auth.forget_cached_tokens()
        calls: list[int] = []

        def fake(api_key, secret, client=None):
            calls.append(1)
            return groww_auth.MintedToken(
                token=f"minted-{len(calls)}", expires_at=utc_now() + timedelta(hours=1)
            )

        monkeypatch.setattr(groww_auth, "mint_access_token", fake)
        return calls

    def test_callers_holding_a_replaced_token_do_not_mint_again(self, monkeypatch) -> None:
        """The burst collapse. Everyone who was carrying the rejected token
        gets the replacement rather than minting their own."""
        from trading.execution.groww_auth import cached_access_token

        calls = self._counted(monkeypatch)
        first = cached_access_token("key", "secret")
        # Twenty adapters all discover the same token was rejected.
        replacements = [
            cached_access_token("key", "secret", force=True, replacing=first.token)
            for _ in range(20)
        ]
        assert len({r.token for r in replacements}) == 1
        # One to establish it, one to replace it. Not twenty-one.
        assert len(calls) == 2

    def test_a_second_forced_mint_is_held_off_by_the_cooldown(self, monkeypatch) -> None:
        """A token that fails immediately after minting is a credential
        problem, not an expiry, and re-minting cannot fix it."""
        from trading.execution.groww_auth import cached_access_token

        calls = self._counted(monkeypatch)
        first = cached_access_token("key", "secret")
        second = cached_access_token("key", "secret", force=True, replacing=first.token)
        # Now claim the *new* one failed too, immediately.
        third = cached_access_token("key", "secret", force=True, replacing=second.token)
        assert third.token == second.token
        assert len(calls) == 2

    def test_the_process_refuses_before_groww_does(self, monkeypatch) -> None:
        """Refused here with a count, rather than upstream with a lockout."""
        from trading.execution import groww_auth
        from trading.execution.groww_auth import (
            DAILY_MINT_BUDGET,
            GrowwAuthError,
            cached_access_token,
        )

        self._counted(monkeypatch)
        monkeypatch.setattr(groww_auth, "REMINT_COOLDOWN_SECONDS", 0.0)
        token = cached_access_token("key", "secret")
        for _ in range(DAILY_MINT_BUDGET + 5):
            try:
                token = cached_access_token("key", "secret", force=True, replacing=token.token)
            except GrowwAuthError as exc:
                assert "will not mint more" in str(exc)
                break
        else:
            pytest.fail("the budget was never enforced")

    def test_the_ceiling_leaves_headroom_under_growws(self, monkeypatch) -> None:
        """Other processes and machines share the key and this one cannot see
        their mints, so the local cap sits below the real one."""
        from trading.execution.groww_auth import DAILY_MINT_BUDGET

        assert DAILY_MINT_BUDGET < 150


class TestRefusedAndUnansweredAreDifferent:
    """A refused order may be sent again. Resending an unanswered one is how an
    account ends up holding double (§19)."""

    @pytest.mark.parametrize(
        "answer",
        [
            httpx.Response(503, text="unavailable"),
            httpx.Response(200, text="<html>"),
            httpx.Response(200, json={"payload": {}}),
        ],
    )
    def test_a_server_that_did_not_answer_leaves_it_unknown(self, live, answer):
        from trading.execution.broker import BrokerOutcomeUnknownError

        with pytest.raises(BrokerOutcomeUnknownError):
            broker(live, lambda _request: answer).submit(an_order(), Decimal(1300))

    def test_a_dropped_connection_leaves_it_unknown(self, live):
        from trading.execution.broker import BrokerOutcomeUnknownError

        def drop(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("no answer", request=request)

        with pytest.raises(BrokerOutcomeUnknownError):
            broker(live, drop).submit(an_order(), Decimal(1300))

    def test_a_client_error_is_a_refusal(self, live):
        from trading.execution.broker import BrokerOutcomeUnknownError

        with pytest.raises(BrokerError, match="HTTP 400") as caught:
            broker(live, lambda _request: httpx.Response(400, text="margin")).submit(
                an_order(), Decimal(1300)
            )
        assert not isinstance(caught.value, BrokerOutcomeUnknownError)

    def test_the_order_book_carries_the_fill_price(self, live):
        rows = [
            {"groww_order_id": "A", "average_fill_price": 1290.5, "filled_quantity": 1},
            {"groww_order_id": "B", "average_fill_price": 0},
        ]
        body = {"payload": {"order_list": rows}}
        found = broker(live, lambda _request: httpx.Response(200, json=body)).orders()
        assert [o.average_price for o in found] == [Decimal("1290.5"), None]
