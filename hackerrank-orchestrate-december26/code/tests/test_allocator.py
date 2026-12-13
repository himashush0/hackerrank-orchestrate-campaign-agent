from __future__ import annotations

import csv
import json
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from allocator import BudgetAllocator


def _limit(
    limit_id: str,
    *,
    scope_id: str | None = None,
    ad_id: str | None = None,
    max_spend_usd: Any = 100,
    remaining_capacity: Any = None,
    reported_on: str = "2026-01-10",
    effective_on: str = "2026-01-10",
    current_status: str = "current",
) -> dict[str, Any]:
    return {
        "limit_id": limit_id,
        "scope_id": scope_id,
        "ad_id": ad_id,
        "max_spend_usd": max_spend_usd,
        "remaining_capacity": remaining_capacity,
        "reported_on": reported_on,
        "effective_on": effective_on,
        "current_status": current_status,
    }


def _case(
    *,
    objective: str = "cost_per_outcome",
    budget: Any = 100,
    question: str = "Lower cost per confirmed outcome.",
    secondary_metric: str | None = None,
    scopes: list[dict[str, Any]] | None = None,
    ads: list[dict[str, Any]] | None = None,
    limits: list[dict[str, Any]] | None = None,
    placements: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    scopes = scopes or [{"scope_id": "scope_a", "eligible": True, "max_spend_usd": 100}]
    ads = ads or [{"ad_id": "ad_a", "campaign_id": "campaign_a", "ad_source": "campaign"}]
    if placements is None:
        placements = [
            {
                "ad_id": ad["ad_id"],
                "scope_id": scope["scope_id"],
                "spend": {"value_usd": 20, "status": "confirmed"},
                "qualifying_outcomes": {"value": 10, "status": "confirmed"},
                "primary": {
                    "name": objective,
                    "value": 2,
                    "unit": "USD" if objective != "max_confirmed_outcomes" else "outcomes",
                    "status": "confirmed",
                    "formula": "independently supplied test metric",
                    "source_report_ids": [f"outcome_{ad['ad_id']}_{scope['scope_id']}"],
                },
                "secondary": (
                    {
                        "name": secondary_metric,
                        "value": 5,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10,
                        "meets_limit": True,
                        "source_report_ids": [f"secondary_{ad['ad_id']}_{scope['scope_id']}"],
                    }
                    if secondary_metric
                    else {"name": None, "value": None, "status": "unavailable", "source_report_ids": []}
                ),
                "efficiency_per_spend_dollar": {
                    "value": 0.5,
                    "status": "confirmed",
                    "source_report_ids": [f"outcome_{ad['ad_id']}_{scope['scope_id']}"],
                },
                "source_delivery_ids": [f"delivery_{ad['ad_id']}_{scope['scope_id']}"],
                "source_report_ids": [f"outcome_{ad['ad_id']}_{scope['scope_id']}"],
            }
            for ad in ads
            for scope in scopes
        ]
    evidence = {
        "case_id": "synthetic_case",
        "as_of": "2026-01-10",
        "request": {
            "case_id": "synthetic_case",
            "campaign_id": "campaign_a",
            "as_of": "2026-01-10",
            "budget_usd": budget,
            "objective": objective,
            "question": question,
            "secondary_metric": secondary_metric,
        },
        "scopes": scopes,
        "ads": ads,
        "ad_limits": limits or [],
        "evidence_ids": {"delivery_ids": ["delivery_source"], "outcome_report_ids": ["report_source"]},
    }
    return evidence, {"objective": {"name": objective}, "placements": placements}


def _allocation_pairs(result: dict[str, Any]) -> list[tuple[str, str, Decimal]]:
    return sorted(
        (
            row["ad_variant_id"],
            row["scope"]["scope_id"],
            Decimal(str(row["allocation_usd"])),
        )
        for row in result["allocations"]
    )


def test_budget_reconciliation_and_scope_cap_enforcement() -> None:
    evidence, metrics = _case(budget=80, scopes=[{"scope_id": "scope_a", "eligible": True, "max_spend_usd": 30}])
    result = BudgetAllocator().allocate(evidence, metrics)

    assert _allocation_pairs(result) == [("ad_a", "scope_a", Decimal("30"))]
    assert result["budget_reconciliation"] == {
        "requested_budget_usd": 80,
        "allocated_total_usd": 30,
        "unallocated_budget_usd": 50,
        "reconciles": True,
    }


def test_ad_cap_enforcement() -> None:
    evidence, metrics = _case(
        budget=80,
        scopes=[{"scope_id": "scope_a", "eligible": True, "max_spend_usd": 100}],
        limits=[_limit("limit_ad_a", scope_id="scope_a", ad_id="ad_a", max_spend_usd=25)],
    )
    result = BudgetAllocator().allocate(evidence, metrics)

    assert _allocation_pairs(result) == [("ad_a", "scope_a", Decimal("25"))]
    assert result["allocation_details"][0]["supporting_evidence_ids"]["ad_limit_ids"] == ["limit_ad_a"]


def test_cumulative_scope_cap_applies_across_ads() -> None:
    ads = [
        {"ad_id": "ad_a", "campaign_id": "campaign_a", "ad_source": "campaign"},
        {"ad_id": "ad_b", "campaign_id": "campaign_a", "ad_source": "campaign"},
    ]
    evidence, metrics = _case(
        budget=80,
        ads=ads,
        scopes=[{"scope_id": "scope_a", "eligible": True, "max_spend_usd": 40}],
        limits=[_limit("limit_a", scope_id="scope_a", ad_id="ad_a", max_spend_usd=25)],
    )
    for row in metrics["placements"]:
        row["primary"]["value"] = 1 if row["ad_id"] == "ad_a" else 2
    result = BudgetAllocator().allocate(evidence, metrics)

    assert _allocation_pairs(result) == [
        ("ad_a", "scope_a", Decimal("25")),
        ("ad_b", "scope_a", Decimal("15")),
    ]
    assert sum(row["allocation_usd"] for row in result["allocations"]) == 40


def test_zero_remaining_capacity_blocks_but_positive_capacity_is_not_dollars() -> None:
    evidence, metrics = _case(
        budget=80,
        scopes=[{"scope_id": "scope_a", "eligible": True, "max_spend_usd": 70}],
        limits=[_limit("limit_zero", scope_id="scope_a", ad_id="ad_a", max_spend_usd=55, remaining_capacity=0)],
    )
    blocked = BudgetAllocator().allocate(evidence, metrics)
    assert blocked["allocations"] == []
    assert any(row["reason"] == "remaining_capacity_zero" for row in blocked["rejected_candidates"])

    evidence["ad_limits"] = [
        _limit("limit_positive", scope_id="scope_a", ad_id="ad_a", max_spend_usd=55, remaining_capacity=12)
    ]
    allowed = BudgetAllocator().allocate(evidence, metrics)
    assert _allocation_pairs(allowed) == [("ad_a", "scope_a", Decimal("55"))]


def test_ineligible_scope_is_rejected() -> None:
    evidence, metrics = _case(
        scopes=[{"scope_id": "scope_no", "eligible": False, "max_spend_usd": 50}]
    )
    result = BudgetAllocator().allocate(evidence, metrics)

    assert result["allocations"] == []
    assert any(row["reason"] == "scope_ineligible" for row in result["rejected_candidates"])


def test_peer_ad_is_rejected_even_if_it_has_a_metric_row() -> None:
    ads = [{"ad_id": "ad_peer", "campaign_id": "campaign_a", "ad_source": "peer"}]
    evidence, metrics = _case(ads=ads)
    result = BudgetAllocator().allocate(evidence, metrics)

    assert result["allocations"] == []
    assert any(row["reason"] == "peer_ad_excluded" for row in result["rejected_candidates"])


@pytest.mark.parametrize(
    ("status", "meets_limit", "expected_reason"),
    [
        ("confirmed", False, "secondary_threshold_failed"),
        ("pending", None, "secondary_metric_pending"),
        ("unavailable", None, "secondary_metric_unavailable"),
    ],
)
def test_secondary_metric_must_be_confirmed_and_pass(
    status: str, meets_limit: bool | None, expected_reason: str
) -> None:
    evidence, metrics = _case(secondary_metric="refund_rate")
    metrics["placements"][0]["secondary"].update(status=status, meets_limit=meets_limit)
    result = BudgetAllocator().allocate(evidence, metrics)

    assert result["allocations"] == []
    assert any(row["reason"] == expected_reason for row in result["rejected_candidates"])


@pytest.mark.parametrize(
    ("objective", "values", "question", "efficiencies", "expected_ad"),
    [
        ("cost_per_outcome", {"ad_a": 4, "ad_b": 2}, "Lower cost.", {"ad_a": 0.25, "ad_b": 0.5}, "ad_b"),
        ("max_confirmed_outcomes", {"ad_a": 18, "ad_b": 24}, "Maximize confirmed outcomes.", {"ad_a": 0.3, "ad_b": 0.4}, "ad_b"),
        ("net_value", {"ad_a": 40, "ad_b": 70}, "Maximize net contribution.", {"ad_a": 0.2, "ad_b": 0.1}, "ad_b"),
        (
            "net_value",
            {"ad_a": 40, "ad_b": 70},
            "Maximize net contribution per observed spend dollar.",
            {"ad_a": 0.8, "ad_b": 0.4},
            "ad_a",
        ),
    ],
)
def test_objective_specific_ranking(
    objective: str,
    values: dict[str, int],
    question: str,
    efficiencies: dict[str, float],
    expected_ad: str,
) -> None:
    ads = [
        {"ad_id": ad_id, "campaign_id": "campaign_a", "ad_source": "campaign"}
        for ad_id in ("ad_a", "ad_b")
    ]
    scopes = [
        {"scope_id": "scope_a", "eligible": True, "max_spend_usd": 100},
        {"scope_id": "scope_b", "eligible": True, "max_spend_usd": 100},
    ]
    placements = []
    for ad in ads:
        placements.append(
            {
                "ad_id": ad["ad_id"],
                "scope_id": "scope_a",
                "primary": {"name": objective, "value": values[ad["ad_id"]], "status": "confirmed", "source_report_ids": []},
                "secondary": {"name": None, "status": "unavailable"},
                "efficiency_per_spend_dollar": {"value": efficiencies[ad["ad_id"]], "status": "confirmed"},
                "source_delivery_ids": [],
                "source_report_ids": [],
            }
        )
    evidence, metrics = _case(
        objective=objective,
        budget=10,
        question=question,
        ads=ads,
        scopes=scopes[:1],
        placements=placements,
    )
    result = BudgetAllocator().allocate(evidence, metrics)

    assert result["allocations"][0]["ad_variant_id"] == expected_ad


def test_pending_primary_evidence_is_not_ranked_as_zero() -> None:
    evidence, metrics = _case()
    metrics["placements"][0]["primary"].update(value=None, status="pending")
    result = BudgetAllocator().allocate(evidence, metrics)

    assert result["allocations"] == []
    assert any(row["reason"] == "primary_metric_pending" for row in result["rejected_candidates"])
    assert result["unallocated_budget_usd"] == 100


def test_deterministic_tie_break_and_evidence_ids() -> None:
    ads = [
        {"ad_id": "ad_z", "campaign_id": "campaign_a", "ad_source": "campaign"},
        {"ad_id": "ad_a", "campaign_id": "campaign_a", "ad_source": "campaign"},
    ]
    evidence, metrics = _case(budget=10, ads=ads)
    for row in metrics["placements"]:
        row["primary"]["value"] = 2
    result = BudgetAllocator().allocate(evidence, metrics)

    assert result["allocations"][0]["ad_variant_id"] == "ad_a"
    detail = result["allocation_details"][0]
    assert detail["supporting_evidence_ids"]["delivery_ids"] == ["delivery_ad_a_scope_a"]
    assert detail["supporting_evidence_ids"]["primary_report_ids"] == ["outcome_ad_a_scope_a"]
    assert detail["supporting_evidence_ids"]["ad_limit_ids"] == []


def test_future_ad_limit_is_ignored() -> None:
    evidence, metrics = _case(
        budget=50,
        scopes=[{"scope_id": "scope_a", "eligible": True, "max_spend_usd": 70}],
        limits=[
            _limit(
                "future_limit",
                scope_id="scope_a",
                ad_id="ad_a",
                max_spend_usd=5,
                reported_on="2026-01-11",
                effective_on="2026-01-11",
            )
        ],
    )
    result = BudgetAllocator().allocate(evidence, metrics)

    assert _allocation_pairs(result) == [("ad_a", "scope_a", Decimal("50"))]
    assert any(row["reason"] == "future_ad_limit_ignored" for row in result["rejected_candidates"])


def test_sample_allocations_match_worked_sample_output() -> None:
    sample_output = REPO_ROOT / "dataset" / "sample_output.csv"
    with sample_output.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 8, "The worked sample file should contain at least eight cases."

    def canonical(records: list[dict[str, Any]]) -> list[tuple[str, str, Decimal]]:
        return sorted(
            (
                str(row["ad_variant_id"]),
                str(row["scope"]["scope_id"]),
                Decimal(str(row["allocation_usd"])),
            )
            for row in records
        )

    with BudgetAllocator() as allocator:
        for row in rows:
            expected = json.loads(row["allocations_json"])
            actual = allocator.allocate_case(row["case_id"], sample=True)
            assert actual is not None, f"Sample request {row['case_id']} was not found."
            assert canonical(actual["allocations"]) == canonical(expected), row["case_id"]

