"""Live NSE and BSE trading through Groww — MASTER_PLAN §8, §21.

Written against the documented Groww Trading API: base `https://api.groww.in/v1`,
bearer authentication, `POST /order/create`, `POST /order/cancel`,
`GET /order/list`, `GET /order/detail/{id}`, `GET /positions/user` and
`GET /holdings/user`.

**Reads are open; orders are not.** Building this needs credentials alone --
funds, positions, orders and candles place none. `submit` and `cancel` re-check
`require_live_permission` per call, so §21 stands at the moment of consequence.

**Three things differ from Kite, and each is handled rather than papered over.**

*The access token expires daily at 06:00 IST.* It is minted from an API key and
a TOTP outside this process, so a token that worked yesterday is simply gone
this morning. That failure arrives as a 401 in the middle of a session, and it
is reported as "the daily token has expired" rather than as a generic auth
error, because those need different actions from an operator at 09:16.

*There is no trades endpoint.* Groww documents holdings and positions but no
fills feed, so `fills_since` raises instead of returning an empty list. An
empty list would say "nothing filled", which is a claim this adapter cannot
make, and reconciliation reading it as truth is exactly how a real fill goes
unnoticed (§9).

*Symbols, not ISINs, address an order.* Groww's order API takes a
`trading_symbol`, while this system keys positions on ISIN (§1.1) precisely
because a symbol can wear more than one ISIN over its life. The conversion
happens here, at the boundary, and the ISIN comes back on positions where
Groww does supply it as `symbol_isin`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

import httpx

from core.config import settings
from core.instruments import Instrument, InstrumentId
from core.secrets import BrokerCredentials
from trading.execution.broker import (
    SESSION_NOTIONAL_BUDGET,
    BrokerCapabilityError,
    BrokerError,
    BrokerFill,
    BrokerFunds,
    BrokerOrder,
    BrokerOutcomeUnknownError,
    BrokerPosition,
    is_refusal,
)
from trading.execution.groww_auth import GrowwAuthError, cached_access_token
from trading.execution.groww_rows import (
    SEGMENT_CASH,
    order_payload,
    parse_candles,
    parse_funds,
    parse_holdings,
    parse_orders,
    parse_positions,
    rows_of,
)
from trading.execution.orders import Order, TradingMode

__all__ = ["GROWW_API_BASE", "GrowwBroker"]

logger = logging.getLogger(__name__)

GROWW_API_BASE = "https://api.groww.in/v1"
REQUEST_TIMEOUT_SECONDS = 15.0


class GrowwRejectedError(BrokerError):
    """Groww answered and said no. Nothing was placed."""


@dataclass
class GrowwBroker:
    """Live trading through Groww.

    Args:
        credentials: From `core.secrets.load_broker_credentials("groww")`,
            which itself refuses to load outside a live-enabled environment.
        instruments: Instrument master, for resolving an id to the trading
            symbol Groww's order API expects.
        exchange: Which exchange orders are routed to.
        session_notional_budget: Total notional this process may transact
            before refusing everything. A circuit breaker against a runaway
            loop that passes every per-order check individually. Exhausted
            rather than reset — a new budget needs a new process, which needs
            a human.
        client: Injected for testing. No test in this repo touches the network.
    """

    credentials: BrokerCredentials
    instruments: dict[InstrumentId, Instrument]
    exchange: str = "NSE"
    session_notional_budget: Decimal = SESSION_NOTIONAL_BUDGET
    client: httpx.Client | None = None
    _spent: Decimal = Decimal(0)
    #: The token in use, and when it dies. Minted from the key and secret on
    #: first need and reused until 06:00 IST — Groww allows 150 mints a day,
    #: and one per request would exhaust that before lunch and lock the account
    #: out of trading during market hours.
    _token: str = ""
    _token_expires: datetime | None = None

    def __post_init__(self) -> None:
        # Credentials, not the plane: §21 is enforced in `submit` and `cancel`.
        # Checked here, it broke every read the moment a broker was connected --
        # the gate passed on stored keys, then this raised and nobody caught it.
        if not (self.credentials.access_token.is_set or self.credentials.api_secret.is_set):
            raise BrokerError(
                "Groww needs an API key and secret. The access token is minted from them "
                "and refreshed automatically."
            )
        logger.info("GrowwBroker built for reads; orders need §21 arming.")

    @property
    def mode(self) -> TradingMode:
        return TradingMode.LIVE

    @property
    def remaining_budget(self) -> Decimal:
        return max(Decimal(0), self.session_notional_budget - self._spent)

    def _access_token(self, force: bool = False) -> str:
        """A live token, minting one if the cached one has expired.

        A token supplied explicitly is used as-is and never replaced: someone
        who set one out of band has said which credential to trade under, and
        silently swapping it would ignore that.
        """
        if self.credentials.access_token.is_set and not force:
            return str(self.credentials.access_token.reveal())

        if not self.credentials.api_secret.is_set:
            raise GrowwRejectedError(
                "Groww API secret is not set, so an access token cannot be minted."
            )
        # Process-wide, not per instance: `broker_for` builds an adapter per
        # request, so instance state lives exactly one request.
        try:
            minted = cached_access_token(
                self.credentials.api_key.reveal(),
                self.credentials.api_secret.reveal(),
                client=self.client,
                force=force,
                # Which token was rejected, so the cache can tell "mine failed"
                # from "someone already replaced it".
                replacing=self._token or None,
            )
        except GrowwAuthError as exc:
            # No token means no request: nothing can have reached the venue.
            raise GrowwRejectedError(str(exc)) from exc

        self._token = minted.token
        self._token_expires = minted.expires_at
        return self._token

    def _headers(self, token: str | None = None) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {token or self._access_token()}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "x-client-id": "neutron",
            "x-api-version": "1.0",
        }

    def _http(self) -> httpx.Client:
        return self.client or httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS)

    def _call(
        self,
        method: str,
        path: str,
        json: dict[str, object] | None = None,
        params: dict[str, str] | None = None,
        _retried: bool = False,
    ) -> dict[str, object]:
        """One request, with the failures named.

        `json` and `params` are named rather than taken as `**kwargs`: the two
        this adapter uses are the two httpx needs typed, and a loose kwargs bag
        would let a misspelled option through to be silently ignored.

        A 401 here is almost always the daily token expiry rather than a wrong
        key, and saying which one costs nothing and saves a morning.
        """
        client = self._http()
        try:
            response = client.request(
                method,
                f"{GROWW_API_BASE}{path}",
                headers=self._headers(),
                json=json,
                params=params,
            )
        except httpx.HTTPError as exc:
            raise BrokerError(f"Groww {method} {path} failed: {exc}") from exc
        finally:
            if self.client is None:
                client.close()

        if response.status_code == httpx.codes.UNAUTHORIZED and not _retried:
            # The token expired mid-session, which happens every morning at
            # 06:00 IST. Mint once and retry; a second failure is real.
            self._access_token(force=True)
            return self._call(method, path, json=json, params=params, _retried=True)
        if response.status_code == httpx.codes.UNAUTHORIZED:
            raise GrowwRejectedError(
                "Groww rejected the credentials. Check the API key and secret in Settings."
            )
        if response.status_code != httpx.codes.OK:
            refused = is_refusal(response.status_code)
            raise (GrowwRejectedError if refused else BrokerError)(
                f"Groww {method} {path} returned HTTP {response.status_code}: {response.text[:200]}"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise BrokerError(f"Groww {path} returned a non-JSON body") from exc
        if not isinstance(body, dict):
            raise BrokerError(f"Groww {path} returned {type(body).__name__}, expected an object")
        return body

    def _symbol_for(self, instrument_id: InstrumentId) -> str:
        """The trading symbol Groww's order API expects.

        Resolved from the instrument master rather than by stripping the venue
        prefix off the id: an id is `NSE:INE002A01018`, and sending an ISIN
        where a symbol is expected is an order the venue cannot match.
        """
        instrument = self.instruments.get(instrument_id)
        if instrument is None or not instrument.symbol:
            raise BrokerError(
                f"no trading symbol known for {instrument_id}; "
                "Groww addresses orders by symbol, and guessing one is not an option"
            )
        return instrument.symbol

    def submit(self, order: Order, reference_price: Decimal) -> str:
        """Place a live order. Returns Groww's order id.

        Raises:
            BrokerError: on any guard failure or venue rejection. Never returns
                a fabricated id: a caller that believes an order exists when it
                does not is worse off than one that saw an error.
        """
        # Guard 1: per order, because configuration can change under a process.
        settings.require_live_permission()

        # Guard 2: a mode mismatch is how a paper order reaches a real venue.
        if order.mode is not TradingMode.LIVE:
            raise BrokerError(
                f"GrowwBroker refuses a {order.mode.value} order — "
                "only LIVE orders may reach a real venue"
            )

        notional = abs(order.quantity) * reference_price
        if notional > self.remaining_budget:
            raise BrokerError(
                f"order notional {notional} exceeds the remaining session budget "
                f"{self.remaining_budget}; a new budget requires a new process"
            )

        payload = order_payload(order, self._symbol_for(order.instrument_id), self.exchange)
        body = self._create(payload)
        inner = body.get("payload")
        placed = inner if isinstance(inner, dict) else body
        order_id = placed.get("groww_order_id") or placed.get("order_id")
        if not order_id:
            raise BrokerOutcomeUnknownError(f"Groww accepted the order but returned no id: {body}")

        self._spent += notional
        logger.warning(
            "LIVE order placed via Groww: %s %s x%s -> %s",
            order.side.value,
            order.instrument_id,
            order.quantity,
            order_id,
        )
        return str(order_id)

    def _create(self, payload: dict[str, object]) -> dict[str, object]:
        """Send the order, separating "refused" from "no idea".

        A 4xx is Groww declining. Anything else that is not a readable 200 --
        a dropped connection, a 5xx, a body that is not JSON -- may have
        happened after the order was taken.
        """
        try:
            return self._call("POST", "/order/create", json=payload)
        except GrowwRejectedError:
            raise
        except BrokerError as exc:
            raise BrokerOutcomeUnknownError(
                f"no usable answer from Groww; the order may or may not exist: {exc}"
            ) from exc

    def cancel(self, broker_order_id: str) -> None:
        """Cancel a working order."""
        settings.require_live_permission()
        self._call(
            "POST",
            "/order/cancel",
            json={"groww_order_id": broker_order_id, "segment": SEGMENT_CASH},
        )

    def orders(self) -> list[BrokerOrder]:
        """Today's order book, as Groww reports it."""
        body = self._call("GET", "/order/list", params={"segment": SEGMENT_CASH})
        return parse_orders(rows_of(body, "order_list", "orders"), self.exchange)

    def candles(  # lint: allow-money-float
        self,
        trading_symbol: str,
        start: str,
        end: str,
        interval_minutes: int,
        segment: str = SEGMENT_CASH,
    ) -> list[tuple[int, float, float, float, float, float]]:
        """Historical candles: (epoch, open, high, low, close, volume).

        **Intraday only exists here.** The panel this system stores is daily
        bhavcopy, so anything finer than a session has to come from the broker.
        Groww keeps three months of intraday and caps how much can be asked for
        at once — a minute of history is seven days per request, an hour is a
        hundred and fifty days — and those limits are the caller's to respect;
        exceeding them returns an error rather than a truncated answer, which
        is the better failure.

        Never mixed into the panel. Everything in `quant/` and `engine/` reads
        rows carrying a `receive_time`, and these have none (§3).
        """
        body = self._call(
            "GET",
            "/historical/candle/range",
            params={
                "exchange": self.exchange,
                "segment": segment,
                "trading_symbol": trading_symbol,
                "start_time": start,
                "end_time": end,
                "interval_in_minutes": str(interval_minutes),
            },
        )
        return parse_candles(body)

    def funds(self) -> BrokerFunds:
        """Available margin, from Groww's `/margins/detail/user`."""
        return parse_funds(self._call("GET", "/margins/detail/user"))

    def positions(self) -> list[BrokerPosition]:
        """What Groww believes is held. The reconciliation baseline (§9)."""
        body = self._call("GET", "/positions/user", params={"segment": SEGMENT_CASH})
        return parse_positions(rows_of(body, "positions", "position_list"), self.exchange)

    def holdings(self) -> list[BrokerPosition]:
        """Demat holdings, which are not the same thing as positions."""
        body = self._call("GET", "/holdings/user")
        return parse_holdings(rows_of(body, "holdings", "holding_list"), self.exchange)

    def fills_since(self, marker: str | None) -> list[BrokerFill]:
        """Not available from Groww.

        **Raises rather than returning an empty list.** Groww documents
        holdings and positions but no trades feed, so this adapter cannot say
        what filled. An empty list is a claim — "nothing filled" — and
        reconciliation would believe it, which is precisely how a real fill
        goes unnoticed (§9, §14.1.5).

        Reconcile against `positions()` instead: it is what Groww actually
        knows, and it is the baseline §9 was written around.
        """
        _ = marker
        raise BrokerCapabilityError(
            "Groww exposes no trades endpoint, so fills cannot be read. "
            "Reconcile against positions() instead — an empty fill list would "
            "assert that nothing traded, which this adapter cannot establish."
        )
