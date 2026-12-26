"""A halt that a restart undoes is not a halt (§8)."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import apps.api.auth as auth_module
import core.config as config_module
from apps.api import kill_switch
from apps.api.kill_switch import PostgresKillStore, build_kill_router
from apps.api.lifespan import lifespan_for
from apps.api.main import create_app
from ops.alerts import AlertRouter
from tests.live_helpers import Uncommitted
from trading.risk.engine import RiskEngine

TOKEN = "k" * 32
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
BODY = {"reason": "feed gap", "operator": "op"}


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setattr(auth_module, "settings", config_module.Settings(api_token=TOKEN))


def server(risk: RiskEngine, store) -> TestClient:
    app = FastAPI(lifespan=lifespan_for(risk, store))
    app.include_router(build_kill_router(risk, AlertRouter([]), store))
    return TestClient(app, headers=HEADERS)


@pytest.fixture
def database(db, monkeypatch):
    @contextmanager
    def connection():
        yield Uncommitted(db)

    monkeypatch.setattr(kill_switch, "optional_connection", connection)


@pytest.fixture
def no_database(monkeypatch):
    @contextmanager
    def connection():
        yield None

    monkeypatch.setattr(kill_switch, "optional_connection", connection)


@pytest.mark.integration
class TestARestart:
    def test_a_halt_survives_it(self, armed, database):
        with server(RiskEngine(), PostgresKillStore()) as before:
            assert before.post("/kill", json=BODY).json()["persisted"] is True
        after = RiskEngine()
        with server(after, PostgresKillStore()):
            assert after.is_killed

    def test_a_release_survives_it_too(self, armed, database):
        with server(RiskEngine(), PostgresKillStore()) as before:
            before.post("/kill", json=BODY)
            assert before.post("/kill/release", json=BODY).status_code == 200
        after = RiskEngine()
        with server(after, PostgresKillStore()):
            assert not after.is_killed


class TestWithoutADatabase:
    def test_a_halt_still_takes_effect_and_says_it_is_not_saved(self, armed, no_database):
        risk = RiskEngine()
        with server(risk, PostgresKillStore()) as client:
            assert client.post("/kill", json=BODY).json()["persisted"] is False
        assert risk.is_killed

    def test_the_vitals_keep_saying_so(self, armed, no_database):
        """The warning has to outlive the page that was open when it happened."""
        app = create_app(RiskEngine(), AlertRouter([]), PostgresKillStore())
        with TestClient(app, headers=HEADERS) as client:
            assert client.get("/vitals").json()["kill_saved"] is True
            client.post("/kill", json=BODY)
            vitals = client.get("/vitals").json()
        assert vitals["kill_engaged"] is True
        assert vitals["kill_saved"] is False
        assert vitals["kill_reason"] == "feed gap"

    def test_a_release_is_refused(self, armed, no_database):
        """Only this process would know, and the record would still say halted."""
        risk = RiskEngine()
        risk.engage_kill("feed gap", "op")
        with server(risk, PostgresKillStore()) as client:
            assert client.post("/kill/release", json=BODY).status_code == 503
        assert risk.is_killed

    def test_an_error_mid_query_is_handled_the_same_way(self, armed, monkeypatch):
        def broken():
            raise RuntimeError("connection reset")

        monkeypatch.setattr(kill_switch, "optional_connection", broken)
        store, risk = PostgresKillStore(), RiskEngine()
        store.restore(risk)
        assert not risk.is_killed
        assert not store.save_engaged("feed gap", "op")
        assert not store.save_released("op")


def test_a_blank_operator_cannot_halt_either(armed):
    risk = RiskEngine()
    with server(risk, None) as client:
        response = client.post("/kill", json={"reason": "feed gap", "operator": "  "})
    assert response.status_code == 422


def test_a_blank_operator_cannot_release(armed):
    risk = RiskEngine()
    risk.engage_kill("feed gap", "op")
    with server(risk, None) as client:
        response = client.post("/kill/release", json={"reason": "fixed", "operator": "  "})
    assert response.status_code == 422
    assert risk.is_killed
