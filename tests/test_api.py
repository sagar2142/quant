"""Ops console API (§13.6, §26).

The kill switch is the only mutating endpoint, so it is the one that gets
tested hardest.
"""

from __future__ import annotations

from datetime import date

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from core.config import Settings
from ops.alerts import Alert, AlertRouter
from trading.risk.engine import RiskEngine


class RecordingSink:
    """Captures alerts instead of sending them."""

    def __init__(self) -> None:
        self.alerts: list[Alert] = []

    def send(self, alert: Alert) -> bool:
        self.alerts.append(alert)
        return True


#: The kill switch is unavailable until a token is configured — that is the
#: point of the guard, so these tests configure one rather than working around
#: it. Reads stay open either way, which is why the read tests need no header.
HARNESS_TOKEN = "harness-token"


@pytest.fixture
def harness():
    """A client whose kill switch is reachable.

    Authenticating here rather than disabling the guard: a harness that
    bypassed authentication would stop testing the endpoint that ships.

    Settings are restored *before* the auth module is reloaded, not by
    monkeypatch afterwards. Fixture teardown runs ahead of monkeypatch teardown,
    so reloading first would rebind the module to the still-patched token and
    leak it into every later test.
    """
    import importlib

    import core.config as config_module

    original = config_module.settings
    config_module.settings = Settings(api_token=HARNESS_TOKEN)
    import apps.api.auth as auth_module

    importlib.reload(auth_module)

    engine = RiskEngine()
    sink = RecordingSink()
    client = TestClient(create_app(engine, AlertRouter([sink])))
    client.headers.update({"Authorization": f"Bearer {HARNESS_TOKEN}"})
    yield client, engine, sink

    config_module.settings = original
    importlib.reload(auth_module)


class TestHealth:
    def test_reports_environment_and_kill_state(self, harness):
        client, _, _ = harness
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["kill_engaged"] is False

    def test_live_is_disabled_by_default(self):
        """Default-off is deliberate (§21).

        Asserted on the field's default rather than through the API, because
        `Settings` reads the developer's `.env` — a machine with
        `NEUTRON_LIVE_ENABLED=true` in it would fail this test while the claim
        it makes about the shipped default is still perfectly true. The claim
        is about what an unconfigured install does.
        """
        assert Settings.model_fields["live_enabled"].default is False

    def test_health_reports_the_configured_live_flag(self, harness):
        """And the endpoint reports whatever is actually set, either way."""
        from core.config import settings as live_settings

        client, _, _ = harness
        assert client.get("/health").json()["live_enabled"] == live_settings.live_enabled


class TestVitals:
    def test_exposes_the_ladder_rungs(self, harness):
        client, _, _ = harness
        body = client.get("/vitals").json()
        # The console draws the same rungs the risk engine acts on.
        assert len(body["ladder_rungs"]) == 3
        assert all(float(r) < 0 for r in body["ladder_rungs"])

    def test_reflects_kill_state(self, harness):
        client, engine, _ = harness
        engine.engage_kill("test halt", "operator")
        assert client.get("/vitals").json()["kill_engaged"] is True


class TestKillSwitch:
    def test_engaging_halts_the_engine(self, harness):
        client, engine, _ = harness
        response = client.post("/kill", json={"reason": "feed gap", "operator": "sagar"})
        assert response.status_code == 200
        assert response.json()["engaged"] is True
        assert engine.is_killed

    def test_engaging_raises_an_alert(self, harness):
        """The console is never the only place a halt is recorded (§12.7)."""
        client, _, sink = harness
        client.post("/kill", json={"reason": "feed gap", "operator": "sagar"})
        assert len(sink.alerts) == 1
        assert "kill switch ENGAGED" in sink.alerts[0].title

    def test_reason_is_required(self, harness):
        client, engine, _ = harness
        response = client.post("/kill", json={"reason": "", "operator": "sagar"})
        assert response.status_code == 422
        assert not engine.is_killed

    def test_operator_is_required(self, harness):
        client, engine, _ = harness
        response = client.post("/kill", json={"reason": "a real reason", "operator": ""})
        assert response.status_code == 422
        assert not engine.is_killed

    def test_release_resumes_trading(self, harness):
        client, engine, _ = harness
        client.post("/kill", json={"reason": "feed gap", "operator": "sagar"})
        response = client.post("/kill/release", json={"reason": "cause found", "operator": "sagar"})
        assert response.status_code == 200
        assert not engine.is_killed

    def test_release_is_also_alerted(self, harness):
        client, _, sink = harness
        client.post("/kill", json={"reason": "feed gap", "operator": "sagar"})
        client.post("/kill/release", json={"reason": "fixed", "operator": "sagar"})
        assert "RELEASED" in sink.alerts[-1].title


class TestReadOnlySurface:
    def test_no_order_entry_endpoint(self, harness):
        """Only halting is exposed. Its failure mode is recoverable; placing
        orders over a network surface is not."""
        client, _, _ = harness
        paths = set(client.app.openapi()["paths"])
        assert "/orders" not in paths
        mutating = {p for p in paths if p.startswith("/kill")}
        assert mutating == {"/kill", "/kill/release"}


class TestHostValidation:
    """§13.7, §21 — binding to 127.0.0.1 is necessary and not sufficient.

    A browser is already inside the loopback boundary. A page the operator
    visits can re-resolve its own hostname to 127.0.0.1 after loading, at which
    point its requests are same-origin and CORS does not apply. The Host header
    is what still distinguishes them, because the attacking page must send its
    own name.
    """

    def client(self):
        from fastapi.testclient import TestClient

        from apps.api.main import create_app

        return TestClient(create_app())

    def test_the_local_console_is_served(self):
        assert self.client().get("/health").status_code == 200

    def test_a_foreign_host_header_is_refused(self):
        response = self.client().get("/health", headers={"host": "evil.example.com"})
        assert response.status_code == 400

    def test_the_kill_switch_cannot_be_released_cross_origin(self):
        """The direction that matters. Engaging a halt is fail-safe; releasing
        one is the last thing standing between a known-bad book and the
        market."""
        body = {"reason": "released by an attacker", "operator": "evil"}
        response = self.client().post(
            "/kill/release", json=body, headers={"host": "evil.example.com"}
        )
        assert response.status_code == 400

    def test_localhost_is_also_accepted(self):
        assert self.client().get("/health", headers={"host": "localhost"}).status_code == 200

    def test_the_allowed_hosts_carry_no_port(self):
        """Starlette strips the port before comparing, so pinning one would
        break every other port without adding protection."""
        from apps.api.main import ALLOWED_HOSTS

        assert all(":" not in host for host in ALLOWED_HOSTS)


def _feed(client, name: str) -> dict:
    """One feed from /vitals, by name.

    By name rather than by index: the bar carries one light per venue and
    position is not identity.
    """
    feeds = {f["name"]: f for f in client.get("/vitals").json()["feeds"]}
    return feeds[name]


class TestVitalsReadRealState:
    """`/vitals` used to return literal zeros with a docstring calling them
    placeholders. The paper daemon writes real state, and these assert the bar
    reads it rather than inventing a flat, fresh, healthy book.
    """

    def paper_book(self, monkeypatch, tmp_path, **kwargs):
        """Point every state-reading endpoint at an isolated directory."""
        from tests.test_snapshot import write_state

        write_state(tmp_path, **kwargs)
        monkeypatch.setattr("apps.api.main.DEFAULT_STATE_DIR", tmp_path)
        monkeypatch.setattr("apps.api.book.DEFAULT_STATE_DIR", tmp_path)

    def test_the_bar_reports_no_account_rather_than_the_forward_test(
        self, harness, monkeypatch, tmp_path
    ):
        """The bar reads the connected broker, not the simulation.

        It used to read the paper book, so a console with no broker and no
        capital showed a P&L in rupees, a drawdown and a risk utilisation from
        a notional ten lakh nobody had funded. A forward test with a 10%
        notional drawdown must leave this bar empty.
        """
        from decimal import Decimal

        client, _, _ = harness
        self.paper_book(
            monkeypatch,
            tmp_path,
            cash=Decimal(900_000),
            peak_equity=Decimal(1_000_000),
        )
        body = client.get("/vitals").json()
        assert body["account_connected"] is False
        assert body["drawdown"] is None
        assert body["day_pnl"] is None
        assert body["risk_utilisation"] is None

    def test_the_forward_test_still_reports_its_own_drawdown(self, harness, monkeypatch, tmp_path):
        """Moved, not deleted. It is the M9 gate and the drift baseline."""
        from decimal import Decimal

        client, _, _ = harness
        self.paper_book(
            monkeypatch,
            tmp_path,
            cash=Decimal(900_000),
            peak_equity=Decimal(1_000_000),
        )
        monkeypatch.setattr("apps.api.paper_book.DEFAULT_STATE_DIR", tmp_path)
        assert client.get("/paper/book").json()["absent"] is False

    def test_an_unmeasured_quantity_is_null_not_zero(self, harness, monkeypatch, tmp_path):
        """One cycle cannot produce a day-over-day change, and reporting ₹0.00
        would claim a flat session that was never measured."""
        from decimal import Decimal

        client, _, _ = harness
        self.paper_book(monkeypatch, tmp_path, equity_rows=[Decimal(998_000)])
        body = client.get("/vitals").json()
        assert body["day_pnl"] is None
        assert body["day_pnl_pct"] is None

    def test_an_absent_book_is_reported_as_absent(self, harness, monkeypatch, tmp_path):
        client, _, _ = harness
        monkeypatch.setattr("apps.api.main.DEFAULT_STATE_DIR", tmp_path / "nothing")
        monkeypatch.setattr("apps.api.book.DEFAULT_STATE_DIR", tmp_path / "nothing")
        body = client.get("/vitals").json()
        assert body["book_present"] is False
        assert body["drawdown"] is None
        # An absent book does not blank the staleness reading — the lake still
        # has an age, and the bar must keep reporting it.
        assert body["staleness_seconds"] is None or body["staleness_seconds"] >= 0

    def test_a_book_that_never_ran_reports_nothing_rather_than_zero(
        self, harness, monkeypatch, tmp_path
    ):
        """Green on an unstarted system is the same lie as a zero drawdown on
        a losing one."""
        client, _, _ = harness
        monkeypatch.setattr("apps.api.main.DEFAULT_STATE_DIR", tmp_path / "nothing")
        monkeypatch.setattr("apps.api.book.DEFAULT_STATE_DIR", tmp_path / "nothing")
        body = client.get("/vitals").json()
        assert body["book_present"] is False
        assert body["day_pnl"] is None
        assert body["risk_utilisation"] is None

    def test_a_stale_lake_degrades_its_feed(self, harness, monkeypatch):
        from apps.api import main as main_module

        client, _, _ = harness
        monkeypatch.setattr(main_module, "_lake_staleness", lambda venue="NSE": 5 * 24 * 3600)
        assert _feed(client, "nse")["health"] == "degraded"

    def test_a_very_stale_lake_marks_its_feed_down(self, harness, monkeypatch):
        from apps.api import main as main_module

        client, _, _ = harness
        monkeypatch.setattr(main_module, "_lake_staleness", lambda venue="NSE": 30 * 24 * 3600)
        assert _feed(client, "nse")["health"] == "down"

    def test_a_fresh_lake_is_healthy(self, harness, monkeypatch):
        from apps.api import main as main_module

        client, _, _ = harness
        monkeypatch.setattr(main_module, "_lake_staleness", lambda venue="NSE": 3600.0)
        assert _feed(client, "nse")["health"] == "ok"

    def test_a_daily_lake_is_not_judged_on_the_tick_feed_thresholds(self):
        """§12.7's 2s/10s describe a live tick feed. A once-a-session batch
        judged by them would sit red permanently, which teaches the operator to
        ignore the colour."""
        from apps.api.main import LAKE_WARN_SECONDS, STALE_WARN_SECONDS

        assert LAKE_WARN_SECONDS > STALE_WARN_SECONDS * 1000


class TestRiskLimitsObservations:
    def test_limits_are_listed_even_with_no_book(self, harness):
        """The engine enforces them whether or not an account exists."""
        client, _, _ = harness
        rows = client.get("/risk/limits").json()
        assert len(rows) == 10
        assert all(row["threshold"] for row in rows)

    def test_per_order_limits_are_null_rather_than_zero(self, harness, monkeypatch, tmp_path):
        client, _, _ = harness
        monkeypatch.setattr("apps.api.book.DEFAULT_STATE_DIR", tmp_path / "nothing")
        rows = {row["name"]: row for row in client.get("/risk/limits").json()}
        assert rows["price_band"]["observed"] is None
        assert rows["price_band"]["passed"] is None


class TestPaperLogEndpoints:
    def test_fills_are_empty_rather_than_missing_before_a_cycle(
        self, harness, monkeypatch, tmp_path
    ):
        client, _, _ = harness
        monkeypatch.setattr("apps.api.book.DEFAULT_STATE_DIR", tmp_path)
        assert client.get("/fills").json() == []

    def test_an_unreconciled_book_does_not_claim_agreement(self, harness, monkeypatch, tmp_path):
        """The console rendered "Broker and internal records agree." from an
        array nothing populated — an affirmative safety claim about a check
        that had not run."""
        client, _, _ = harness
        monkeypatch.setattr("apps.api.book.DEFAULT_STATE_DIR", tmp_path / "nothing")
        body = client.get("/reconciliation").json()
        assert body["checked"] is False
        assert body["halted"] is False

    def test_a_reconciled_book_reports_its_cycle_count(self, harness, monkeypatch, tmp_path):
        from tests.test_snapshot import write_state

        client, _, _ = harness
        write_state(tmp_path, cycles=4)
        monkeypatch.setattr("apps.api.book.DEFAULT_STATE_DIR", tmp_path)
        monkeypatch.setattr("apps.api.paper_book.DEFAULT_STATE_DIR", tmp_path)

        # The account has reconciled nothing: no broker has been compared
        # against anything, which is not the same as a comparison that found
        # nothing.
        account = client.get("/reconciliation").json()
        assert account["checked"] is False

        # The forward test's own cycle count is its own endpoint. `/paper/book`
        # reads the state file's counter; `/paper/status` counts rows in the
        # equity log, and this fixture writes the former without the latter.
        assert client.get("/paper/book").json()["cycles"] == 4

    def test_a_halt_survives_into_the_endpoint(self, harness, monkeypatch, tmp_path):
        from tests.test_snapshot import write_state
        from trading.paper.state import PaperStateStore

        client, _, _ = harness
        write_state(tmp_path)
        store = PaperStateStore(tmp_path)
        state = store.restore()
        state.engage_halt("broker disagrees on 3 names")
        store.save(state)
        monkeypatch.setattr("apps.api.book.DEFAULT_STATE_DIR", tmp_path)
        monkeypatch.setattr("apps.api.paper_book.DEFAULT_STATE_DIR", tmp_path)
        # A halt in the forward test is the forward test's to report. The
        # account endpoint has no broker and nothing to halt.
        book = client.get("/paper/book").json()
        assert book["halted"] is True
        assert "broker disagrees" in book["halt_reason"]
        assert client.get("/reconciliation").json()["halted"] is False


class TestEnvironmentIsNotAsserted:
    def test_health_reports_the_configured_environment(self, harness):
        """The console badge was hardcoded to DEV. It exists to tell the
        operator which environment they are acting in, so asserting one is the
        worst thing it could do — it now reads this field."""
        client, _, _ = harness
        assert client.get("/health").json()["environment"] in {"dev", "paper", "live"}


class TestEveryFeedIsReported:
    """The three lakes are ingested separately and go stale separately.

    NSE runs from 2019 and BSE only from 2024, and the F&O archive is a third
    job again. One light labelled for "the lake" would sit green on NSE while
    BSE quietly stopped, so there is one per venue and the headline staleness
    is the worst of them — none can hide behind another.
    """

    def test_each_venue_is_its_own_feed(self, harness):
        client, _, _ = harness
        names = {f["name"] for f in client.get("/vitals").json()["feeds"]}
        assert names == {"nse", "bse", "nfo"}

    def test_headline_staleness_is_the_worse_of_the_two(self):
        from apps.api.main import _worst

        assert _worst(10.0, 500.0) == 500.0
        assert _worst(None, 500.0) == 500.0
        assert _worst(10.0, None) == 10.0
        assert _worst(None, None) is None

    def test_an_unknown_feed_is_down_not_healthy(self):
        from apps.api.main import _health

        assert _health(None, 100, 200) == "down"

    def test_health_walks_the_thresholds(self):
        from apps.api.main import _health

        assert _health(50, 100, 200) == "ok"
        assert _health(150, 100, 200) == "degraded"
        assert _health(250, 100, 200) == "down"

    def test_the_lake_is_judged_on_days_not_seconds(self):
        """A weekend alone leaves the newest bar two days old, and a lake judged
        on the tick feed's 2-second threshold would sit red permanently."""
        from apps.api.main import LAKE_WARN_SECONDS, STALE_WARN_SECONDS

        assert LAKE_WARN_SECONDS > STALE_WARN_SECONDS * 10000


class TestConnectingABrokerDoesNotBlankTheBar:
    """The §21 plane guard must not reach the operator as a failed poll.

    `credential_gate` passes on stored credentials alone, so an account that
    connected a broker through the console gets past the early return in
    `live_snapshot` — and `GrowwBroker.__post_init__` then raises
    `PermissionError` because the environment is paper. That is correct; it was
    not caught. `/vitals` returned 500, the console read the failed poll as no
    account at all, and the bar showed NO ACCOUNT with every figure an em dash
    and a staleness it had never read. Connecting a broker was the act that
    broke the bar.
    """

    def _connected_but_papered(self, monkeypatch) -> None:
        """Credentials the gate accepts, behind a plane that refuses."""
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

        monkeypatch.setattr("apps.api.live_account.broker_for", refuse)
        monkeypatch.setattr("apps.api.live_account._displayed", {})

    def test_the_bar_still_answers(self, harness, monkeypatch):
        """200, not 500. A bar that cannot be fetched is a bar with no state."""
        client, _, _ = harness
        self._connected_but_papered(monkeypatch)
        assert client.get("/vitals").status_code == 200

    def test_it_reports_no_account_rather_than_inventing_one(self, harness, monkeypatch):
        """Paper has no live account, and every money figure stays null.

        The honest answer, and the one `live_snapshot` already exists to give.
        Zeros here would report an unfunded, unread account as flat.
        """
        client, _, _ = harness
        self._connected_but_papered(monkeypatch)
        body = client.get("/vitals").json()
        assert body["account_connected"] is False
        assert body["day_pnl"] is None
        assert body["drawdown"] is None
        assert body["risk_utilisation"] is None

    def test_staleness_is_still_read(self, harness, monkeypatch):
        """The lake age has nothing to do with the broker.

        This is what the 500 actually cost: staleness is read from the panel on
        disk, and losing the whole response took it with it — so the bar could
        not say how old its data was either.
        """
        client, _, _ = harness
        self._connected_but_papered(monkeypatch)
        # The age itself, rather than whatever lake this machine has: on one
        # with none, there was no staleness to read and nothing to test.
        monkeypatch.setattr("apps.api.main._lake_staleness", lambda _venue="NSE": 3600.0)
        assert client.get("/vitals").json()["staleness_seconds"] is not None


class TestTheBarSaysWhetherTheMarketIsOpen:
    """A stopped feed and a closed market look identical on a bar that reports
    only staleness, and they call for opposite responses: one is a thing to
    fix, the other a thing to wait for. The bar could say nothing about the
    second.
    """

    def _at(self, local: str):
        """A UTC instant from an IST wall-clock string."""
        from datetime import datetime

        from core.calendars import IST
        from core.clock import UTC

        return datetime.fromisoformat(local).replace(tzinfo=IST).astimezone(UTC)

    def test_mid_session_is_open(self):
        from apps.api.market_phase import market_phase

        # Tuesday 2026-09-29, 11:00 IST.
        found = market_phase(self._at("2026-09-29T11:00"))
        assert found.phase == "open"
        assert found.closes_at is not None
        # Never both: a countdown must not run against a passed boundary.
        assert found.next_open is None

    def test_the_pre_open_call_is_its_own_phase(self):
        """09:00-09:15 is order entry and price discovery. A bar that jumps
        CLOSED -> OPEN at 09:15 says there is no time to act when there was."""
        from apps.api.market_phase import market_phase

        assert market_phase(self._at("2026-09-29T09:05")).phase == "pre_open"
        assert market_phase(self._at("2026-09-29T09:14")).phase == "pre_open"
        assert market_phase(self._at("2026-09-29T09:16")).phase == "open"

    def test_the_close_is_exclusive(self):
        from apps.api.market_phase import market_phase

        assert market_phase(self._at("2026-09-29T15:29")).phase == "open"
        assert market_phase(self._at("2026-09-29T15:30")).phase == "closed"

    def test_after_the_close_the_next_open_is_not_today(self):
        """The boundary that has already gone is never the one counted to."""
        from apps.api.market_phase import market_phase

        found = market_phase(self._at("2026-09-29T16:00"))
        assert found.phase == "closed"
        assert found.next_open is not None
        assert found.next_open > self._at("2026-09-29T16:00")
        assert found.closes_at is None

    def test_a_weekend_is_closed_and_points_at_monday(self):
        from apps.api.market_phase import market_phase
        from core.calendars import IST

        # Saturday 2026-10-03; the next session is Monday the 5th.
        found = market_phase(self._at("2026-10-03T11:00"))
        assert found.phase == "closed"
        assert found.next_open is not None
        monday = found.next_open.astimezone(IST)
        assert monday.date().isoformat() == "2026-10-05"
        assert (monday.hour, monday.minute) == (9, 15)

    def test_a_declared_holiday_closes_the_day(self):
        """The mechanism works; nothing in this system supplies a list yet."""
        from datetime import date

        from apps.api.market_phase import market_phase
        from core.calendars import nse_equity_calendar

        shut = nse_equity_calendar(holidays=[date(2026, 9, 29)])
        found = market_phase(self._at("2026-09-29T11:00"), calendar=shut)
        assert found.phase == "closed"
        assert found.holidays_known is True

    def test_it_admits_when_no_holiday_list_is_configured(self):
        """The honest part. Without a declared list a holiday reads as a
        scheduled session, and the console prints the caveat rather than
        implying the exchange was consulted."""
        from apps.api.market_phase import market_phase

        assert market_phase(self._at("2026-09-29T11:00")).holidays_known is False

    @pytest.mark.parametrize("declared", [frozenset(), frozenset({date(2026, 12, 25)})])
    def test_the_endpoint_carries_it(self, harness, monkeypatch, declared):
        """With the lake's own holiday list, and saying so when there is none."""
        from apps.api.market_phase import market_phase
        from core.calendars import nse_equity_calendar

        calendar = nse_equity_calendar(declared)
        monkeypatch.setattr("apps.api.main.expected_sessions", lambda _lake: calendar)
        client, _, _ = harness
        body = client.get("/vitals").json()
        assert body["market_phase"] in {"open", "pre_open", "closed"}
        assert body["market_phase"] == market_phase(calendar=calendar).phase
        assert body["market_holidays_known"] is bool(declared)
        assert body["broker"]

    def test_the_bar_says_which_session_the_prices_reach(self, harness, monkeypatch):
        """And which has been published, so a weekend is not reported as a fault."""
        from types import SimpleNamespace

        held = SimpleNamespace(newest=date(2026, 12, 24), due=date(2026, 12, 24))
        monkeypatch.setattr("apps.api.main.prices_held", lambda: held)
        client, _, _ = harness
        body = client.get("/vitals").json()
        assert body["prices_through"] == body["prices_due"] == "2026-12-24"
