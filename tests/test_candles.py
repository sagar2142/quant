import pytest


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
        import core.config as config_module
        from apps.api.candles import _broker_available
        from apps.api.trade_models import GateStatus
        from core.config import Environment, Settings

        monkeypatch.setattr(
            "apps.api.trade_gates.credential_gate",
            lambda session=None: GateStatus(
                name="Broker credentials", ready=True, detail="Groww connected"
            ),
        )
        # Paper, and constructed rather than assumed. This read `settings` off
        # the machine and asserted it was not live, so it proved the premise
        # only while the developer's `.env` happened to agree -- and it began
        # failing the day that `.env` said live, which is the one configuration
        # the test has no opinion about. Under the old gate paper mode alone
        # was enough to refuse a one-minute chart; that is what is pinned here.
        paper = Settings(env=Environment.PAPER, live_enabled=False)
        monkeypatch.setattr(config_module, "settings", paper)
        assert not paper.env.is_live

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


class TestThePlaneGuardIsAConflictNotACrash:
    """The interval list lights a button the fetch then refuses.

    `_broker_available` passes on credentials alone — deliberately, because
    reading a candle places no order. The adapter still refuses to construct
    outside a live environment, so an operator with working keys clicked a lit
    5m button and got a 500. The request is well formed and the state is not,
    which is the 409 the no-credentials path already returns.
    """

    def _papered(self, monkeypatch) -> None:
        from apps.api.trade_models import GateStatus

        monkeypatch.setattr(
            "apps.api.trade_gates.credential_gate",
            lambda session=None: GateStatus(
                name="Broker credentials", ready=True, detail="Groww connected"
            ),
        )

        def refuse(session=None):
            raise PermissionError(
                "live trading blocked: env=paper, live_enabled=False. Both must be set (§21)."
            )

        monkeypatch.setattr("apps.api.trade_account.broker_for", refuse)

    def test_it_is_a_409(self, monkeypatch) -> None:
        from fastapi import HTTPException

        from apps.api.candles import BY_KEY, _frombroker_for

        self._papered(monkeypatch)
        with pytest.raises(HTTPException) as caught:
            _frombroker_for("RELIANCE", "NSE", 1, BY_KEY["5m"])
        assert caught.value.status_code == 409

    def test_the_detail_names_the_environment(self, monkeypatch) -> None:
        """The guard's own words. The environment is the thing to change, and
        an operator told only "unavailable" goes looking for a missing key that
        is present and readable."""
        from fastapi import HTTPException

        from apps.api.candles import BY_KEY, _frombroker_for

        self._papered(monkeypatch)
        with pytest.raises(HTTPException) as caught:
            _frombroker_for("RELIANCE", "NSE", 1, BY_KEY["5m"])
        assert "env=paper" in str(caught.value.detail)


class TestABrokerRefusalIsNotAServerFault:
    """Groww answers 403 on `/historical/candle/range` when the key has no
    historical-data entitlement. That is a real state an operator fixes on
    their broker account, and it reached the console as "Internal Server
    Error" -- which names nothing and reads as a defect in this code.
    """

    def _refusing(self, monkeypatch) -> None:
        from apps.api.trade_models import GateStatus
        from trading.execution.broker import BrokerError

        monkeypatch.setattr(
            "apps.api.trade_gates.credential_gate",
            lambda session=None: GateStatus(
                name="Broker credentials", ready=True, detail="Groww connected"
            ),
        )

        class Refusing:
            def candles(self, *args):
                raise BrokerError(
                    "Groww GET /historical/candle/range returned HTTP 403: "
                    "Access forbidden for this request."
                )

        monkeypatch.setattr("apps.api.trade_account.broker_for", lambda session=None: Refusing())

    def test_it_is_a_502(self, monkeypatch) -> None:
        """The venue refused. This server did not fail."""
        from fastapi import HTTPException

        from apps.api.candles import BY_KEY, _frombroker_for

        self._refusing(monkeypatch)
        with pytest.raises(HTTPException) as caught:
            _frombroker_for("RELIANCE", "NSE", 1, BY_KEY["5m"])
        assert caught.value.status_code == 502

    def test_the_detail_carries_the_venue_s_own_words(self, monkeypatch) -> None:
        from fastapi import HTTPException

        from apps.api.candles import BY_KEY, _frombroker_for

        self._refusing(monkeypatch)
        with pytest.raises(HTTPException) as caught:
            _frombroker_for("RELIANCE", "NSE", 1, BY_KEY["5m"])
        assert "403" in str(caught.value.detail)
