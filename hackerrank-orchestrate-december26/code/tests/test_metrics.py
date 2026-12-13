from __future__ import annotations

import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_access import CampaignDataAccess
from metrics import MetricsEngine


@pytest.fixture
def evidence() -> dict[str, object]:
    return {
        "case_id": "metric_case",
        "as_of": "2026-01-10",
        "request": {
            "case_id": "metric_case",
            "campaign_id": "campaign_a",
            "as_of": "2026-01-10",
            "objective": "cost_per_outcome",
            "success_event": "purchase",
            "outcome_value_usd": None,
            "incentive_cost_usd": None,
            "secondary_metric": "defect_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10",
            "question": "",
        },
        "campaign_brief": {
            "source_id": "brief_a",
            "text": "- **Primary metric** Cost per confirmed purchase.\n- **Qualifying outcome** One confirmed purchase per customer.",
        },
        "deliveries": [
            {
                "delivery_id": "delivery_a",
                "ad_id": "ad_a",
                "scope_id": "scope_a",
                "spend_usd": 100,
            }
        ],
        "outcome_reports": [
            {
                "report_id": "outcome_a",
                "source_ids": ["outcome_a"],
                "delivery_id": "delivery_a",
                "event": "purchase",
                "measurement_definition": "one_purchase_per_customer",
                "count": 20,
                "measurement_value": 20,
                "status": "confirmed",
            }
        ],
        "secondary_reports": [
            {
                "report_id": "secondary_a",
                "source_ids": ["secondary_a"],
                "delivery_id": "delivery_a",
                "metric": "defect_rate",
                "numerator": 2,
                "denominator": 20,
                "window_days": 7,
                "status": "confirmed",
            }
        ],
        "ab_tests": [],
        "evidence_ids": {
            "delivery_ids": ["delivery_a"],
            "outcome_report_ids": ["outcome_a"],
            "secondary_report_ids": ["secondary_a"],
        },
    }


def _placement(result: dict[str, object], ad_id: str = "ad_a") -> dict[str, object]:
    return next(row for row in result["placements"] if row["ad_id"] == ad_id)  # type: ignore[index]


def test_cost_per_outcome_and_outcomes_per_dollar(evidence: dict[str, object]) -> None:
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    placement = _placement(result)

    assert placement["spend"]["value_usd"] == 100  # type: ignore[index]
    assert placement["qualifying_outcomes"]["value"] == 20  # type: ignore[index]
    assert placement["primary"]["name"] == "cost_per_outcome"  # type: ignore[index]
    assert placement["primary"]["value"] == 5  # type: ignore[index]
    assert placement["primary"]["status"] == "confirmed"  # type: ignore[index]
    assert placement["efficiency_per_spend_dollar"]["value"] == 0.2  # type: ignore[index]


def test_max_confirmed_outcomes_uses_confirmed_count(evidence: dict[str, object]) -> None:
    evidence["request"]["objective"] = "max_confirmed_outcomes"  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    primary = _placement(result)["primary"]  # type: ignore[index]

    assert primary["name"] == "max_confirmed_outcomes"
    assert primary["value"] == 20
    assert primary["unit"] == "outcomes"


def test_net_value_subtracts_incentives_and_ad_spend(evidence: dict[str, object]) -> None:
    evidence["request"]["objective"] = "net_value"  # type: ignore[index]
    evidence["request"]["outcome_value_usd"] = "10"  # type: ignore[index]
    evidence["request"]["incentive_cost_usd"] = "2"  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    placement = _placement(result)

    assert placement["primary"]["value"] == 60  # 20 * ($10 - $2) - $100  # type: ignore[index]
    assert placement["primary"]["formula"] == (  # type: ignore[index]
        "confirmed outcomes × (unit contribution − per-outcome incentive) − eligible spend"
    )
    assert placement["efficiency_per_spend_dollar"]["value"] == 0.6  # type: ignore[index]


def test_secondary_rate_and_maximum_threshold(evidence: dict[str, object]) -> None:
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    secondary = _placement(result)["secondary"]  # type: ignore[index]

    assert secondary["value"] == 10
    assert secondary["unit"] == "percent"
    assert secondary["numerator"] == 2
    assert secondary["denominator"] == 20
    assert secondary["window_days"] == 7
    assert secondary["meets_limit"] is True
    assert secondary["threshold_status"] == "pass"


@pytest.mark.parametrize(
    ("operator", "limit", "expected"),
    [("<=", 9, False), (">=", 10, True), (">=", 11, False), ("<", 10, False)],
)
def test_threshold_operator_pass_and_fail(
    evidence: dict[str, object], operator: str, limit: int, expected: bool
) -> None:
    evidence["request"]["secondary_operator"] = operator  # type: ignore[index]
    evidence["request"]["secondary_limit_pct"] = limit  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    assert _placement(result)["secondary"]["meets_limit"] is expected  # type: ignore[index]


def test_threshold_is_unknown_when_parameter_or_measurement_is_missing(
    evidence: dict[str, object],
) -> None:
    evidence["request"]["secondary_limit_pct"] = None  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    secondary = _placement(result)["secondary"]  # type: ignore[index]
    assert secondary["value"] == 10
    assert secondary["meets_limit"] is None
    assert secondary["threshold_status"] == "unknown"

    evidence["request"]["secondary_limit_pct"] = 10  # type: ignore[index]
    evidence["secondary_reports"][0]["status"] = "pending"  # type: ignore[index]
    evidence["secondary_reports"][0]["numerator"] = None  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    secondary = _placement(result)["secondary"]  # type: ignore[index]
    assert secondary["status"] == "pending"
    assert secondary["value"] is None
    assert secondary["meets_limit"] is None


def test_null_is_not_zero_and_measured_zero_stays_zero(evidence: dict[str, object]) -> None:
    evidence["outcome_reports"][0]["count"] = 0  # type: ignore[index]
    evidence["outcome_reports"][0]["measurement_value"] = 0  # type: ignore[index]
    evidence["secondary_reports"][0]["numerator"] = 0  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    placement = _placement(result)
    assert placement["qualifying_outcomes"]["status"] == "confirmed"  # type: ignore[index]
    assert placement["qualifying_outcomes"]["value"] == 0  # type: ignore[index]
    assert placement["secondary"]["status"] == "confirmed"  # type: ignore[index]
    assert placement["secondary"]["value"] == 0  # type: ignore[index]

    evidence["outcome_reports"][0]["count"] = None  # type: ignore[index]
    evidence["outcome_reports"][0]["measurement_value"] = None  # type: ignore[index]
    evidence["outcome_reports"][0]["status"] = "unavailable"  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    outcomes = _placement(result)["qualifying_outcomes"]  # type: ignore[index]
    assert outcomes["status"] == "unavailable"
    assert outcomes["value"] is None
    assert outcomes["confirmed_outcomes_observed"] is None


def test_pending_outcome_is_never_treated_as_zero(evidence: dict[str, object]) -> None:
    evidence["outcome_reports"][0]["status"] = "pending"  # type: ignore[index]
    evidence["outcome_reports"][0]["count"] = None  # type: ignore[index]
    evidence["outcome_reports"][0]["measurement_value"] = None  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    placement = _placement(result)

    assert placement["qualifying_outcomes"]["status"] == "pending"  # type: ignore[index]
    assert placement["qualifying_outcomes"]["value"] is None  # type: ignore[index]
    assert placement["primary"]["status"] == "pending"  # type: ignore[index]
    assert placement["primary"]["value"] is None  # type: ignore[index]


def test_zero_denominators_and_zero_outcome_cost_are_unavailable(
    evidence: dict[str, object],
) -> None:
    evidence["outcome_reports"][0]["count"] = 0  # type: ignore[index]
    evidence["outcome_reports"][0]["measurement_value"] = 0  # type: ignore[index]
    evidence["secondary_reports"][0]["denominator"] = 0  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    placement = _placement(result)

    assert placement["primary"]["status"] == "unavailable"  # type: ignore[index]
    assert placement["primary"]["value"] is None  # type: ignore[index]
    assert placement["qualifying_outcomes"]["value"] == 0  # type: ignore[index]
    assert placement["secondary"]["status"] == "unavailable"  # type: ignore[index]
    assert placement["secondary"]["value"] is None  # type: ignore[index]


def test_incomplete_measurement_windows_cannot_be_pooled(evidence: dict[str, object]) -> None:
    evidence["deliveries"].append(  # type: ignore[union-attr]
        {"delivery_id": "delivery_b", "ad_id": "ad_a", "scope_id": "scope_a", "spend_usd": 50}
    )
    evidence["outcome_reports"].append(  # type: ignore[union-attr]
        {
            "report_id": "outcome_b",
            "source_ids": ["outcome_b"],
            "delivery_id": "delivery_b",
            "event": "purchase",
            "measurement_definition": "one_purchase_per_customer",
            "count": 10,
            "measurement_value": 10,
            "status": "confirmed",
        }
    )
    secondary = dict(evidence["secondary_reports"][0])  # type: ignore[index]
    secondary.update(
        {
            "report_id": "secondary_b",
            "source_ids": ["secondary_b"],
            "delivery_id": "delivery_b",
            "numerator": 1,
            "denominator": 10,
            "window_days": 14,
        }
    )
    evidence["secondary_reports"].append(secondary)  # type: ignore[union-attr]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    placement = _placement(result)
    assert placement["secondary"]["status"] == "unavailable"  # type: ignore[index]
    assert placement["secondary"]["reason"] == "incompatible_measurement_windows"  # type: ignore[index]
    assert placement["primary"]["value"] == 5  # 150 spend / 30 outcomes  # type: ignore[index]


def test_primary_and_secondary_metrics_keep_source_ids(evidence: dict[str, object]) -> None:
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    placement = _placement(result)
    assert placement["primary"]["source_delivery_ids"] == ["delivery_a"]  # type: ignore[index]
    assert placement["primary"]["source_report_ids"] == ["outcome_a"]  # type: ignore[index]
    assert placement["secondary"]["source_report_ids"] == ["secondary_a"]  # type: ignore[index]
    assert result["evidence_ids"]["delivery_ids"] == ["delivery_a"]  # type: ignore[index]


def test_per_ad_value_uses_request_text_and_respects_effective_date(
    evidence: dict[str, object],
) -> None:
    evidence["request"]["objective"] = "net_value"  # type: ignore[index]
    evidence["request"]["question"] = (  # type: ignore[index]
        "Signed contribution terms effective on 2026-01-15 are $10 per qualifying order for ad_a."
    )
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    primary = _placement(result)["primary"]  # type: ignore[index]
    assert primary["status"] == "unavailable"
    assert primary["reason"] == "unit_value_effective_after_as_of"

    evidence["as_of"] = "2026-01-15"
    evidence["request"]["as_of"] = "2026-01-15"  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    primary = _placement(result)["primary"]  # type: ignore[index]
    assert primary["status"] == "confirmed"
    assert primary["value"] == 100  # 20 * $10 - $100


def test_ab_comparison_requires_random_assignment_and_shared_conditions(
    evidence: dict[str, object],
) -> None:
    second_delivery = {
        "delivery_id": "delivery_b",
        "ad_id": "ad_b",
        "scope_id": "scope_a",
        "spend_usd": 100,
    }
    evidence["deliveries"].append(second_delivery)  # type: ignore[union-attr]
    evidence["outcome_reports"].append(  # type: ignore[union-attr]
        {
            "report_id": "outcome_b",
            "source_ids": ["outcome_b"],
            "delivery_id": "delivery_b",
            "event": "purchase",
            "measurement_definition": "one_purchase_per_customer",
            "count": 10,
            "measurement_value": 10,
            "status": "confirmed",
        }
    )
    evidence["secondary_reports"].append(  # type: ignore[union-attr]
        {
            "report_id": "secondary_b",
            "source_ids": ["secondary_b"],
            "delivery_id": "delivery_b",
            "metric": "defect_rate",
            "numerator": 1,
            "denominator": 10,
            "window_days": 7,
            "status": "confirmed",
        }
    )
    held_a = "Both arms shared audience, placement, offer, and spend. Arm A details."
    held_b = "Both arms shared audience, placement, offer, and spend. Arm B details."
    evidence["ab_tests"] = [  # type: ignore[index]
        {
            "comparison_id": "comparison_a",
            "arm_id": "arm_a",
            "delivery_id": "delivery_a",
            "assignment_method": "Arm A assigned randomly.",
            "changed_element": "Blue versus green image.",
            "held_fixed": held_a,
        },
        {
            "comparison_id": "comparison_a",
            "arm_id": "arm_b",
            "delivery_id": "delivery_b",
            "assignment_method": "Arm B randomized.",
            "changed_element": "Blue versus green image.",
            "held_fixed": held_b,
        },
    ]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    comparison = result["comparisons"][0]
    assert comparison["comparison_supported"] is True
    assert comparison["status"] == "analyzed"
    assert comparison["claim_scope"].startswith("randomized arm bundle")
    assert comparison["arm_results"][0]["source_arm_ids"]

    evidence["ab_tests"][0]["assignment_method"] = "Matched market assignment."  # type: ignore[index]
    result = MetricsEngine().calculate(evidence)  # type: ignore[arg-type]
    comparison = result["comparisons"][0]
    assert comparison["comparison_supported"] is False
    assert comparison["status"] == "insufficient_design_evidence"
    assert comparison["arm_results"] == []


@pytest.mark.parametrize(
    "case_id,ad_id,scope_id,delivery_id,outcome_id,secondary_id,spend,outcomes,objective,value,secondary",
    [
        # Independently checked against the named source delivery/outcome/rate
        # records, not read from sample_output.csv.
        ("case_01", "ad_13", "scope_110", "delivery_01", "outcome-report_02", "secondary-report_01", 72, 12, "cost_per_outcome", 6, 12),
        ("case_03", "ad_08", "scope_115", "delivery_25", "outcome-report_50", "secondary-report_28", 64, 17, "max_confirmed_outcomes", 17, 19.05),
        ("case_11", "ad_47", "scope_17", "delivery_170", "outcome-report_340", "secondary-report_189", 56, 15, "cost_per_outcome", 3.73, 93.75),
        ("case_12", "ad_51", "scope_46", "delivery_185", "outcome-report_370", "secondary-report_206", 58, 19, "net_value", 436, 17.39),
        ("case_14", "ad_62", "scope_14", "delivery_220", "outcome-report_440", "secondary-report_246", 55, 9, "cost_per_outcome", 6.11, 90),
    ],
)
def test_five_worked_samples_match_independent_source_calculations(
    case_id: str,
    ad_id: str,
    scope_id: str,
    delivery_id: str,
    outcome_id: str,
    secondary_id: str,
    spend: int,
    outcomes: int,
    objective: str,
    value: float,
    secondary: float,
) -> None:
    """Expected arithmetic was independently derived from raw source rows.

    The case_12 calculation is 19 × $26 − $58 = $436. Other checks include
    72/12=$6; 17 outcomes and 4/21×100=19.05%; 56/15=$3.73 and 15/16×100=93.75%;
    and 55/9=$6.11 with 9/10×100=90%.
    """
    with CampaignDataAccess() as data:
        result = MetricsEngine(data_access=data).get_case_metrics(case_id, sample=True)

    assert result is not None
    placement = next(
        row for row in result["placements"]
        if row["ad_id"] == ad_id and row["scope_id"] == scope_id
    )
    assert result["objective"]["name"] == objective
    assert placement["spend"]["value_usd"] == spend
    assert placement["qualifying_outcomes"]["value"] == outcomes
    assert placement["primary"]["status"] == "confirmed"
    assert placement["primary"]["value"] == value
    assert placement["secondary"]["value"] == secondary
    assert placement["secondary"]["status"] == "confirmed"
    assert placement["source_delivery_ids"] == [delivery_id]
    assert placement["primary"]["source_report_ids"] == [outcome_id]
    assert placement["secondary"]["source_report_ids"] == [secondary_id]


def test_case_01_worked_ab_comparison_is_analyzed() -> None:
    with CampaignDataAccess() as data:
        result = MetricsEngine(data_access=data).get_case_metrics("case_01", sample=True)
    assert result is not None
    comparison = next(row for row in result["comparisons"] if row["comparison_id"] == "ab-test_01")
    assert comparison["comparison_supported"] is True
    assert comparison["status"] == "analyzed"
    assert comparison["arm_ids"] == ["arm_01", "arm_02"]

