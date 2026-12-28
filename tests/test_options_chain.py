"""Pricing the chain — MASTER_PLAN §14.1.2.

The numbers here are a real RELIANCE chain, four days from expiry, and they
are the ones that exposed the defect: five contracts inverting to volatilities
above 100% because the chain was priced off the last trade rather than the
exchange's mark.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from apps.api.options_chain import _leg

#: Spot implied by put-call parity on the chain these rows came from.
SPOT = 1225.5674910742355
RATE = 0.065
YEARS = 4 / 365.0


def row(strike: float, close: float, settlement: float, right: str = "CE") -> dict[str, object]:
    return {
        "contract_id": f"NFO:RELIANCE:20260929:{strike:.2f}:{right}",
        "strike": strike,
        "right": right,
        "close": close,
        "settlement": settlement,
        "open_interest": 0.0,
        "oi_change": 0.0,
        # Zero on every one of these. A contract that did not trade today has
        # a close from whenever it last did, which is the whole problem.
        "volume": 0.0,
        "trades": 0.0,
    }


class TestTheMarkIsTheSettlement:
    """A stale print is not a price.

    `close` is the last trade. On a strike nobody traded today it is hours or
    days old while the underlying has moved, so inverting it asks what
    volatility explains a price that was never a market. On this chain that
    produced 219%, 116%, 208%, 274% and 189% on four-day options.
    """

    #: strike, last trade, settlement, and the vol each implies.
    STALE: ClassVar[list[tuple[float, float, float]]] = [
        (1110.0, 174.75, 116.72),
        (1120.0, 125.00, 106.73),
        (1130.0, 157.25, 96.74),
        (1140.0, 182.55, 86.77),
        (1170.0, 125.00, 57.23),
    ]

    @pytest.mark.parametrize(("strike", "close", "settlement"), STALE)
    def test_a_stale_print_no_longer_sets_the_volatility(
        self, strike: float, close: float, settlement: float
    ) -> None:
        """Every one of these inverted above 100% before."""
        leg = _leg(row(strike, close, settlement), SPOT, YEARS, RATE)
        assert leg.implied_vol is not None
        assert leg.implied_vol < 1.0, f"{strike}: {leg.implied_vol:.3f}"

    def test_the_smile_falls_away_from_the_money(self) -> None:
        """Deep in the money should be the *low* end of the smile, not 274%.

        Priced off the last trade these five ran 2.194, 1.158, 2.078, 2.744,
        1.886 -- not a smile, just noise.
        """
        vols = [
            _leg(row(strike, close, settlement), SPOT, YEARS, RATE).implied_vol
            for strike, close, settlement in self.STALE
        ]
        assert all(v is not None for v in vols)
        assert vols == sorted(vols, reverse=True), vols

    def test_the_last_trade_is_still_reported(self) -> None:
        """Replaced as the pricing input, not hidden. The print is a fact and
        the screen shows both."""
        leg = _leg(row(1110.0, 174.75, 116.72), SPOT, YEARS, RATE)
        assert leg.close == 174.75
        assert leg.settlement == 116.72

    def test_close_is_the_fallback_when_there_is_no_settlement(self) -> None:
        """A row the exchange did not mark still gets priced off what there is,
        rather than losing its Greeks to a missing field."""
        leg = _leg(row(1230.0, 5.95, 0.0), SPOT, YEARS, RATE)
        assert leg.implied_vol is not None

    def test_greeks_come_with_the_volatility_or_not_at_all(self) -> None:
        """A Greek computed from a volatility that could not be inverted is a
        number derived from nothing. Priced far enough out that no volatility
        explains the premium."""
        leg = _leg(row(2000.0, 0.0, 0.0), SPOT, YEARS, RATE)
        assert leg.implied_vol is None
        assert leg.delta is None
        assert leg.gamma is None
        assert leg.vega is None
        assert leg.theta is None
