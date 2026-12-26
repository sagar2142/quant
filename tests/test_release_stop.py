"""Releasing a stop from the terminal, against a real router and no real state."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import apps.api.auth as auth_module
import core.config as config_module
from apps.api.kill_switch import build_kill_router
from apps.cli import release_stop
from ops.alerts import AlertRouter
from trading.risk.engine import RiskEngine

TOKEN = "k" * 32
ARGS = ["--operator", "op", "--reason", "feed is back"]


class RefusesToSave:
    """A database that is down."""

    def restore(self, risk: RiskEngine) -> None: ...

    def save_engaged(self, reason: str, operator: str) -> bool:
        return False

    def save_released(self, operator: str) -> bool:
        return False


@pytest.fixture
def configured(monkeypatch):
    settings = config_module.Settings(api_token=TOKEN)
    monkeypatch.setattr(auth_module, "settings", settings)
    monkeypatch.setattr(release_stop, "settings", settings)


@pytest.fixture
def stopped() -> RiskEngine:
    risk = RiskEngine()
    risk.engage_kill("feed gap", "op")
    return risk


def posting_to(risk: RiskEngine, store=None):
    """Stand in for `httpx.post`, answered by the real route."""
    app = FastAPI()
    app.include_router(build_kill_router(risk, AlertRouter([]), store))
    client = TestClient(app)

    def post(url, **kwargs):
        kwargs.pop("timeout")
        return client.post(httpx.URL(url).path, **kwargs)

    return post


def raising(error: Exception):
    def post(url, **kwargs):
        raise error

    return post


def test_it_releases_the_stop(configured, stopped, capsys):
    assert release_stop.run(ARGS, posting_to(stopped)) == 0
    assert not stopped.is_killed
    assert "Released by op" in capsys.readouterr().out


def test_a_release_that_cannot_be_saved_is_reported_as_not_released(configured, stopped, capsys):
    """The API refuses it, and the command must not say otherwise."""
    assert release_stop.run(ARGS, posting_to(stopped, RefusesToSave())) == 1
    assert stopped.is_killed
    assert "Not released" in capsys.readouterr().out


def test_the_wrong_token_releases_nothing(configured, stopped, monkeypatch, capsys):
    other = config_module.Settings(api_token="x" * 32)
    monkeypatch.setattr(release_stop, "settings", other)
    assert release_stop.run(ARGS, posting_to(stopped)) == 1
    assert stopped.is_killed
    assert "Not released" in capsys.readouterr().out


def test_without_a_token_nothing_is_sent(monkeypatch, capsys):
    monkeypatch.setattr(release_stop, "settings", config_module.Settings(api_token=""))
    assert release_stop.run(ARGS, raising(AssertionError("sent"))) == 1
    assert "NEUTRON_API_TOKEN" in capsys.readouterr().out


def test_no_api_running_says_the_stop_still_holds(configured, capsys):
    assert release_stop.run(ARGS, raising(httpx.ConnectError("refused"))) == 1
    assert "still in force" in capsys.readouterr().out


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.ReadError("dropped")])
def test_a_lost_answer_claims_neither_outcome(configured, capsys, error):
    """The request may have arrived, so "still stopped" could be false."""
    assert release_stop.run(ARGS, raising(error)) == 1
    out = capsys.readouterr().out
    assert "still in force" not in out
    assert "did not answer" in out


def test_an_answer_that_is_not_json_is_reported_by_status(configured, capsys):
    """A port held by some other program answers in its own way."""
    page = httpx.Response(404, text="<html>")
    assert release_stop.run(ARGS, lambda url, **kwargs: page) == 1
    assert "HTTP 404" in capsys.readouterr().out


@pytest.mark.parametrize("missing", ["--operator", "--reason"])
def test_both_a_name_and_a_reason_are_required(missing):
    at = ARGS.index(missing)
    with pytest.raises(SystemExit):
        release_stop.parse_args(ARGS[:at] + ARGS[at + 2 :])


def test_the_port_follows_the_environment(monkeypatch):
    monkeypatch.setenv("NEUTRON_API_PORT", "8123")
    assert release_stop.parse_args(ARGS).port == 8123
