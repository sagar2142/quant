class TestIntradayNeedsCredentialsNotLiveTrading:
    """Reading a candle is not placing an order.

    `_broker_available` asked `live_gates` — live environment, live flag,
    credentials, kill switch — and the first failure decided the answer. Three
    of those four have no bearing on market data, so charting a one-minute bar
    required the system to be armed for live trading, and the reason it gave
    was "(Environment)": paper mode, which is the correct state to be in.
    """

    def test_paper_mode_alone_does_not_block_intraday(self, monkeypatch) -> None:
        """The whole point: credentials present, environment paper, charts on."""
        from apps.api.candles import _broker_available
        from apps.api.trade_models import GateStatus
        from core.config import settings

        monkeypatch.setattr(
            "apps.api.trade_gates.credential_gate",
            lambda session=None: GateStatus(
                name="Broker credentials", ready=True, detail="Groww connected"
            ),
        )
        # Paper, and deliberately so. Under the old gate this alone was enough
        # to refuse a one-minute chart.
        assert not settings.env.is_live
        usable, _reason = _broker_available()
        assert usable is True

    def test_the_reason_names_the_credential_not_the_environment(self, monkeypatch) -> None:
        from apps.api.candles import _broker_available
        from apps.api.trade_models import GateStatus

        monkeypatch.setattr(
            "apps.api.trade_gates.credential_gate",
            lambda session=None: GateStatus(
                name="Broker credentials", ready=False, detail="Groww account not connected"
            ),
        )
        usable, reason = _broker_available()
        assert usable is False
        assert reason == "Groww account not connected"
        # The old message pointed at a setting the operator should not change.
        assert "Environment" not in reason

    def test_ready_credentials_make_intraday_available(self, monkeypatch) -> None:
        from apps.api.candles import _broker_available
        from apps.api.trade_models import GateStatus

        monkeypatch.setattr(
            "apps.api.trade_gates.credential_gate",
            lambda session=None: GateStatus(
                name="Broker credentials", ready=True, detail="Groww connected"
            ),
        )
        usable, _reason = _broker_available()
        assert usable is True
