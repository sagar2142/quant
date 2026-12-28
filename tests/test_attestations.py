"""The record of what a human signed off — MASTER_PLAN §40.

The readiness checklist printed a dozen unticked boxes on every run, which is
the same output on the first day and on the day capital goes in. These pin the
properties that make the record worth keeping: it knows who said something and
when, it can tell "never" from "expired", and it never reads a missing or
corrupt file as an attestation that was made.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from core.clock import utc_now
from ops.attestations import AttestationStore, slug_for


class TestSlugs:
    def test_a_title_becomes_a_stable_key(self) -> None:
        assert slug_for("Kill switch tested this month") == "kill-switch-tested-this-month"

    def test_punctuation_does_not_leak_into_the_key(self) -> None:
        assert slug_for("Broker terms & market-data licence reviewed!") == (
            "broker-terms-market-data-licence-reviewed"
        )

    def test_rewording_produces_a_different_item(self) -> None:
        """Deliberate: an attestation to a sentence that has changed is an
        attestation to something else, and should read as unsigned."""
        assert slug_for("Kill switch tested") != slug_for("Kill switch tested this month")


class TestRecording:
    def test_an_attestation_round_trips(self, tmp_path) -> None:
        store = AttestationStore(tmp_path / "a.json")
        store.record("kill-switch-tested-this-month", operator="Operator", note="pulled it")
        found = store.get("kill-switch-tested-this-month")
        assert found is not None
        assert found.operator == "Operator"
        assert found.note == "pulled it"
        assert found.is_current()

    def test_an_unsigned_attestation_is_refused(self, tmp_path) -> None:
        """The point of the record is that someone said it. An unsigned entry
        cannot be disputed later, which makes it a note, not an attestation."""
        store = AttestationStore(tmp_path / "a.json")
        with pytest.raises(ValueError, match="operator"):
            store.record("legal-and-tax-advice-obtained", operator="   ")

    def test_recording_again_replaces_the_earlier_one(self, tmp_path) -> None:
        store = AttestationStore(tmp_path / "a.json")
        store.record("legal-and-tax-advice-obtained", operator="First")
        store.record("legal-and-tax-advice-obtained", operator="Second")
        found = store.get("legal-and-tax-advice-obtained")
        assert found is not None
        assert found.operator == "Second"

    def test_withdrawing_leaves_it_unattested(self, tmp_path) -> None:
        store = AttestationStore(tmp_path / "a.json")
        store.record("legal-and-tax-advice-obtained", operator="Operator")
        assert store.withdraw("legal-and-tax-advice-obtained") is True
        assert store.get("legal-and-tax-advice-obtained") is None

    def test_withdrawing_what_was_never_recorded_says_so(self, tmp_path) -> None:
        store = AttestationStore(tmp_path / "a.json")
        assert store.withdraw("never-recorded") is False


class TestExpiry:
    def test_an_item_with_a_period_goes_stale(self, tmp_path) -> None:
        store = AttestationStore(tmp_path / "a.json")
        store.record("kill-switch-tested-this-month", operator="Operator", valid_days=31)
        found = store.get("kill-switch-tested-this-month")
        assert found is not None
        assert found.is_current()
        assert not found.is_current(utc_now() + timedelta(days=32))

    def test_an_item_without_one_does_not(self, tmp_path) -> None:
        """Inventing an expiry for "legal advice obtained" would manufacture a
        red line nobody agreed to."""
        store = AttestationStore(tmp_path / "a.json")
        store.record("legal-and-tax-advice-obtained", operator="Operator")
        found = store.get("legal-and-tax-advice-obtained")
        assert found is not None
        assert found.is_current(utc_now() + timedelta(days=3650))

    def test_an_expired_item_still_says_who_and_when(self, tmp_path) -> None:
        """Expired reads differently from never: it is a renewal, not a first
        pass, and the checklist should not lose that."""
        store = AttestationStore(tmp_path / "a.json")
        store.record("kill-switch-tested-this-month", operator="Operator", valid_days=1)
        found = store.get("kill-switch-tested-this-month")
        assert found is not None
        described = found.describe(utc_now() + timedelta(days=5))
        assert "Operator" in described
        assert "EXPIRED" in described


class TestAMissingRecordIsNeverAnAttestation:
    def test_no_file_means_nothing_attested(self, tmp_path) -> None:
        assert AttestationStore(tmp_path / "absent.json").records() == {}

    def test_a_corrupt_file_means_nothing_attested(self, tmp_path) -> None:
        """The direction of this failure is the whole reason the file exists.
        Unreadable must never read as signed."""
        path = tmp_path / "a.json"
        path.write_text("{ not json", encoding="utf-8")
        assert AttestationStore(path).records() == {}

    def test_a_row_without_a_date_is_ignored(self, tmp_path) -> None:
        path = tmp_path / "a.json"
        path.write_text('{"legal-and-tax-advice-obtained": {"operator": "X"}}', encoding="utf-8")
        assert AttestationStore(path).records() == {}


class TestTheChecklistReadsIt:
    def test_every_printed_item_has_a_slug_the_cli_accepts(self) -> None:
        """The CLI refuses a free-text slug, so the two lists must agree or an
        item would be printed that nothing can attest to."""
        from apps.cli.attest import _titles
        from apps.cli.readiness import HUMAN_ATTESTATIONS

        accepted = _titles()
        for title, _why in HUMAN_ATTESTATIONS:
            assert slug_for(title) in accepted

    def test_validity_periods_name_real_items(self) -> None:
        """A validity entry for a slug nothing prints would never be applied."""
        from apps.cli.readiness import ATTESTATION_VALIDITY, HUMAN_ATTESTATIONS

        known = {slug_for(title) for title, _why in HUMAN_ATTESTATIONS}
        assert set(ATTESTATION_VALIDITY) <= known
