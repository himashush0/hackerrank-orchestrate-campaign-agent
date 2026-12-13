from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_access import CampaignDataAccess
from evidence import EvidenceEngine


class FakeDataAccess:
    """Small in-memory source used to exercise cutoff edge cases."""

    def __init__(self, evidence: dict[str, object]) -> None:
        self.evidence = evidence

    def get_case_evidence(self, case_id: str, *, sample: bool = False):
        del sample
        if case_id != self.evidence["request"]["case_id"]:  # type: ignore[index]
            return None
        return copy.deepcopy(self.evidence)


@pytest.fixture
def fake_data() -> FakeDataAccess:
    return FakeDataAccess(
        {
            "request": {
                "case_id": "test_case",
                "campaign_id": "campaign_a",
                "as_of": "2026-01-10",
                "success_event": "purchase",
                "secondary_metric": "refund_rate",
            },
            "campaign_brief": {"source_id": "brief_a", "text": "Example brief"},
            "scopes": [
                {"scope_id": "scope_ok", "eligible": 1, "max_spend_usd": 100},
                {"scope_id": "scope_no", "eligible": 0, "max_spend_usd": 100},
            ],
            "ads": [
                {"ad_id": "ad_a", "campaign_id": "campaign_a"},
                {"ad_id": "ad_other", "campaign_id": "campaign_other"},
            ],
            "deliveries": [
                {
                    "delivery_id": "delivery_ok",
                    "scope_id": "scope_ok",
                    "ad_id": "ad_a",
                    "delivery_date": "2026-01-08",
                    "spend_usd": 20,
                },
                {
                    "delivery_id": "delivery_ineligible",
                    "scope_id": "scope_no",
                    "ad_id": "ad_a",
                    "delivery_date": "2026-01-08",
                    "spend_usd": 10,
                },
                {
                    "delivery_id": "delivery_future",
                    "scope_id": "scope_ok",
                    "ad_id": "ad_a",
                    "delivery_date": "2026-01-11",
                    "spend_usd": 99,
                },
            ],
            "outcome_reports": [
                {
                    "report_id": "outcome_old",
                    "delivery_id": "delivery_ok",
                    "event": "purchase",
                    "measurement_definition": "definition_a",
                    "stage": "outcome",
                    "count": 4,
                    "reported_on": "2026-01-09",
                    "settles_on": None,
                },
                {
                    "report_id": "outcome_latest_zero",
                    "delivery_id": "delivery_ok",
                    "event": "purchase",
                    "measurement_definition": "definition_a",
                    "stage": "outcome",
                    "count": 0,
                    "reported_on": "2026-01-10",
                    "settles_on": None,
                },
                {
                    "report_id": "outcome_future",
                    "delivery_id": "delivery_ok",
                    "event": "purchase",
                    "measurement_definition": "definition_a",
                    "stage": "outcome",
                    "count": 99,
                    "reported_on": "2026-01-11",
                    "settles_on": None,
                },
                {
                    "report_id": "outcome_ineligible",
                    "delivery_id": "delivery_ineligible",
                    "event": "purchase",
                    "measurement_definition": "definition_a",
                    "stage": "outcome",
                    "count": 100,
                    "reported_on": "2026-01-09",
                    "settles_on": None,
                },
            ],
            "secondary_reports": [
                {
                    "report_id": "secondary_older",
                    "delivery_id": "delivery_ok",
                    "metric": "refund_rate",
                    "numerator": 1,
                    "denominator": 10,
                    "reported_on": "2026-01-09",
                    "settles_on": None,
                },
                {
                    "report_id": "secondary_pending",
                    "delivery_id": "delivery_ok",
                    "metric": "refund_rate",
                    "numerator": None,
                    "denominator": 10,
                    "reported_on": "2026-01-10",
                    "settles_on": "2026-01-12",
                },
                {
                    "report_id": "secondary_future_settlement",
                    "delivery_id": "delivery_ok",
                    "metric": "refund_rate",
                    "numerator": 0,
                    "denominator": 10,
                    "reported_on": "2026-01-12",
                    "settles_on": None,
                },
                {
                    "report_id": "secondary_measured_zero",
                    "delivery_id": "delivery_ok",
                    "metric": "zero_rate",
                    "numerator": 0,
                    "denominator": 10,
                    "reported_on": "2026-01-10",
                    "settles_on": None,
                },
                {
                    "report_id": "secondary_null_value",
                    "delivery_id": "delivery_ok",
                    "metric": "unknown_rate",
                    "numerator": None,
                    "denominator": 10,
                    "reported_on": "2026-01-09",
                    "settles_on": None,
                },
            ],
            "ad_limits": [
                {
                    "limit_id": "limit_current",
                    "scope_id": "scope_ok",
                    "ad_id": "ad_a",
                    "max_spend_usd": 40,
                    "remaining_capacity": 5,
                    "effective_on": "2026-01-01",
                    "reported_on": "2026-01-01",
                },
                {
                    "limit_id": "limit_future_report",
                    "scope_id": "scope_ok",
                    "ad_id": "ad_a",
                    "max_spend_usd": 1,
                    "remaining_capacity": 1,
                    "effective_on": "2026-01-01",
                    "reported_on": "2026-01-11",
                },
                {
                    "limit_id": "limit_future_effective",
                    "scope_id": "scope_ok",
                    "ad_id": "ad_a",
                    "max_spend_usd": 2,
                    "remaining_capacity": 2,
                    "effective_on": "2026-01-11",
                    "reported_on": "2026-01-10",
                },
            ],
            "ab_tests": [
                {
                    "comparison_id": "comparison_before",
                    "arm_id": "arm_before",
                    "delivery_id": "delivery_ok",
                    "assignment_method": "randomized",
                    "changed_element": "image",
                    "held_fixed": "copy and audience",
                    "reported_on": "2026-01-09",
                },
                {
                    "comparison_id": "comparison_after",
                    "arm_id": "arm_after",
                    "delivery_id": "delivery_ok",
                    "assignment_method": "randomized",
                    "changed_element": "headline",
                    "held_fixed": "image and audience",
                    "reported_on": "2026-01-11",
                },
            ],
            "video_segment_metrics": [
                {
                    "segment_report_id": "segment_before",
                    "delivery_id": "delivery_ok",
                    "segment_start_ms": 0,
                    "segment_end_ms": 3000,
                    "playbacks_at_start": 100,
                    "playbacks_at_end": 60,
                    "reported_on": "2026-01-10",
                }
            ],
        }
    )


def _result(fake_data: FakeDataAccess) -> dict[str, object]:
    return EvidenceEngine(fake_data).get_case_evidence("test_case")  # type: ignore[return-value]


def _by_id(rows: list[dict[str, object]], id_key: str, value: str) -> dict[str, object]:
    return next(row for row in rows if row.get(id_key) == value)


def test_future_reports_limits_and_comparisons_are_excluded(fake_data: FakeDataAccess) -> None:
    evidence = _result(fake_data)
    outcome_ids = {row.get("report_id") for row in evidence["outcome_reports"]}  # type: ignore[index]
    secondary_ids = {row.get("report_id") for row in evidence["secondary_reports"]}  # type: ignore[index]
    limit_ids = {row.get("limit_id") for row in evidence["ad_limits"]}  # type: ignore[index]
    comparison_ids = {row.get("comparison_id") for row in evidence["ab_tests"]}  # type: ignore[index]

    assert "outcome_future" not in outcome_ids
    assert "secondary_future_settlement" not in secondary_ids
    assert limit_ids == {"limit_current"}
    assert comparison_ids == {"comparison_before"}
    reasons = {(row["source_id"], row["reason"]) for row in evidence["audit_exclusions"]}  # type: ignore[index]
    assert ("outcome_future", "reported_after_as_of") in reasons
    assert ("limit_future_report", "reported_after_as_of") in reasons
    assert ("limit_future_effective", "effective_after_as_of") in reasons
    assert ("arm_after", "reported_after_as_of") in reasons


def test_pending_and_confirmed_are_distinguished(fake_data: FakeDataAccess) -> None:
    evidence = _result(fake_data)
    pending = _by_id(evidence["secondary_reports"], "report_id", "secondary_pending")  # type: ignore[arg-type,index]
    outcome = _by_id(evidence["outcome_reports"], "report_id", "outcome_latest_zero")  # type: ignore[arg-type,index]

    assert pending["status"] == "pending"
    assert pending["numerator"] is None
    assert pending["denominator"] is None
    assert "secondary_older" not in evidence["evidence_ids"]["secondary_report_ids"]  # type: ignore[index]
    assert outcome["status"] == "confirmed"
    assert outcome["count"] == 0
    assert outcome["measurement_value"] == 0


def test_latest_snapshot_is_selected_without_summing(fake_data: FakeDataAccess) -> None:
    evidence = _result(fake_data)
    outcomes = evidence["outcome_reports"]  # type: ignore[assignment]
    selected = _by_id(outcomes, "event", "purchase")

    assert selected["report_id"] == "outcome_latest_zero"
    assert selected["count"] == 0
    assert "outcome_old" not in evidence["evidence_ids"]["outcome_report_ids"]  # type: ignore[index]
    assert any(
        entry["source_id"] == "outcome_old" and entry["reason"] == "superseded_snapshot"
        for entry in evidence["audit_exclusions"]  # type: ignore[union-attr]
    )


def test_measured_zero_is_not_converted_to_missing(fake_data: FakeDataAccess) -> None:
    evidence = _result(fake_data)
    reports = evidence["secondary_reports"]  # type: ignore[assignment]
    measured_zero = _by_id(reports, "report_id", "secondary_measured_zero")
    null_value = _by_id(reports, "report_id", "secondary_null_value")

    assert measured_zero["status"] == "confirmed"
    assert measured_zero["numerator"] == 0
    assert measured_zero["denominator"] == 10
    assert null_value["status"] == "unavailable"
    assert null_value["numerator"] is None


def test_future_and_ineligible_deliveries_are_not_usable(fake_data: FakeDataAccess) -> None:
    evidence = _result(fake_data)
    assert [row["delivery_id"] for row in evidence["deliveries"]] == ["delivery_ok"]  # type: ignore[index]
    assert [row["scope_id"] for row in evidence["ineligible_scopes"]] == ["scope_no"]  # type: ignore[index]
    assert {row["delivery_id"] for row in evidence["deliveries"]}.isdisjoint(  # type: ignore[index]
        {"delivery_ineligible", "delivery_future"}
    )
    reasons = {(row["source_id"], row["reason"]) for row in evidence["audit_exclusions"]}  # type: ignore[index]
    assert ("delivery_ineligible", "delivery_in_ineligible_scope") in reasons
    assert ("delivery_future", "delivery_after_as_of") in reasons
    assert ("outcome_ineligible", "delivery_in_ineligible_scope") in reasons


def test_evidence_ids_are_preserved(fake_data: FakeDataAccess) -> None:
    evidence = _result(fake_data)
    ids = evidence["evidence_ids"]  # type: ignore[assignment]
    assert ids["brief_source_ids"] == ["brief_a"]
    assert "scope_ok" in ids["scope_ids"]
    assert "ad_a" in ids["ad_ids"]
    assert "delivery_ok" in ids["delivery_ids"]
    assert "outcome_latest_zero" in ids["outcome_report_ids"]
    assert "secondary_pending" in ids["secondary_report_ids"]
    assert "limit_current" in ids["ad_limit_ids"]
    assert "comparison_before" in ids["comparison_ids"]
    assert "arm_before" in ids["arm_ids"]
    assert "segment_before" in ids["video_segment_report_ids"]
    assert "outcome_future" in ids["excluded_record_ids"]


def test_unknown_case_returns_none(fake_data: FakeDataAccess) -> None:
    assert EvidenceEngine(fake_data).get_case_evidence("missing_case") is None


def test_case_01_matches_worked_pending_evidence() -> None:
    with CampaignDataAccess() as data:
        evidence = EvidenceEngine(data).get_case_evidence("case_01", sample=True)

        assert evidence is not None
        assert evidence["as_of"] == "2026-06-05"
        pending = _by_id(evidence["secondary_reports"], "report_id", "secondary-report_04")
        assert pending["status"] == "pending"
        assert pending["numerator"] is None
        assert pending["denominator"] is None
        assert "secondary-report_04" in evidence["evidence_ids"]["secondary_report_ids"]
        assert "secondary-report_05" not in evidence["evidence_ids"]["secondary_report_ids"]
        assert any(
            entry["source_id"] == "secondary-report_05"
            and entry["reason"] == "reported_after_as_of"
            for entry in evidence["audit_exclusions"]
        )

        output_path = REPO_ROOT / "dataset" / "sample_output.csv"
        with output_path.open("r", encoding="utf-8-sig", newline="") as stream:
            worked = next(row for row in csv.DictReader(stream) if row["case_id"] == "case_01")
        worked_refs = json.loads(worked["evidence_refs_json"])
        assert any(
            ref.get("source_id") == "secondary-report_04"
            and "pending" in ref.get("detail", "").lower()
            for ref in worked_refs
        )

