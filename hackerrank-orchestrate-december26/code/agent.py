"""Deterministic orchestration for the campaign planning engines.

The agent connects the existing data, evidence, metric, allocation, and
creative engines. It does not call an LLM or an external service. A scored run
only writes output.csv after every request completed and passed validation.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from allocator import BudgetAllocator
from config import resolve_repo_root
from creative import CreativeEngine
from data_access import CampaignDataAccess
from evidence import EvidenceEngine
from metrics import MetricsEngine


OUTPUT_COLUMNS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)
CENT = Decimal("0.01")
LOGGER = logging.getLogger("campaign_agent")


class AgentError(ValueError):
    """Raised when an engine result cannot safely satisfy the output contract."""


@dataclass
class RunResult:
    """Results and per-case traces from one in-memory pipeline run."""

    rows: list[dict[str, str]]
    traces: list[dict[str, Any]]
    errors: list[dict[str, str]]

    @property
    def complete(self) -> bool:
        return not self.errors


def _decimal(value: Any, *, field: str) -> Decimal:
    if value is None or isinstance(value, bool):
        raise AgentError(f"{field} is missing or is not a monetary number.")
    try:
        amount = Decimal(str(value).replace(",", "").replace("$", "").strip())
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise AgentError(f"{field} is not a valid monetary number.") from exc
    if not amount.is_finite():
        raise AgentError(f"{field} must be finite.")
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def _number_for_json(value: Decimal) -> int | float:
    rounded = value.quantize(CENT, rounding=ROUND_HALF_UP)
    if rounded == rounded.to_integral_value():
        return int(rounded)
    return float(rounded)


def _json_safe(value: Any) -> Any:
    """Convert engine scalars to standard JSON values without hiding nulls."""
    if isinstance(value, Decimal):
        return _number_for_json(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


def _compact_json_array(value: Any, *, field: str) -> str:
    if not isinstance(value, list):
        raise AgentError(f"{field} must be a JSON array.")
    try:
        return json.dumps(
            _json_safe(value),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise AgentError(f"{field} could not be serialized as compact JSON.") from exc


def _date_value(value: Any, *, field: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        raise AgentError(f"{field} is missing; the evidence cutoff cannot be verified.")
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except (TypeError, ValueError) as exc:
        raise AgentError(f"{field} is not a valid ISO date.") from exc


def _records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _same_request_value(name: str, left: Any, right: Any) -> bool:
    if name in {
        "budget_usd",
        "outcome_value_usd",
        "incentive_cost_usd",
        "secondary_limit_pct",
    }:
        if left is None or right is None:
            return left is right
        try:
            return Decimal(str(left).replace("$", "").replace(",", "").strip()) == Decimal(
                str(right).replace("$", "").replace(",", "").strip()
            )
        except (InvalidOperation, TypeError, ValueError):
            return str(left).strip() == str(right).strip()
    if left is None or right is None:
        return left is right
    return str(left).strip() == str(right).strip()


def _validate_request_match(source_request: Mapping[str, Any], evidence: Mapping[str, Any]) -> None:
    request = evidence.get("request")
    if not isinstance(request, Mapping):
        raise AgentError("Evidence did not include its source request.")
    fields = (
        "case_id",
        "campaign_id",
        "as_of",
        "budget_usd",
        "objective",
        "success_event",
        "outcome_value_usd",
        "incentive_cost_usd",
        "secondary_metric",
        "secondary_operator",
        "secondary_limit_pct",
        "question",
        "decision_deadline",
    )
    for field in fields:
        if field in source_request and field in request:
            if not _same_request_value(field, source_request.get(field), request.get(field)):
                raise AgentError(f"Evidence request {field} did not match the selected request row.")


def _validate_cutoff(evidence: Mapping[str, Any]) -> None:
    request = evidence.get("request")
    if not isinstance(request, Mapping):
        raise AgentError("Evidence did not include a request for cutoff validation.")
    cutoff = _date_value(evidence.get("as_of") or request.get("as_of"), field="as_of")
    request_cutoff = _date_value(request.get("as_of"), field="request.as_of")
    if cutoff != request_cutoff:
        raise AgentError("Evidence cutoff did not match the request as_of date.")

    checks = (
        ("deliveries", ("delivery_date", "delivered_on"), "delivery date"),
        ("outcome_reports", ("reported_on",), "outcome report reported_on"),
        ("secondary_reports", ("reported_on",), "secondary report reported_on"),
        ("ad_limits", ("reported_on", "effective_on"), "ad limit date"),
        ("ab_tests", ("reported_on",), "comparison reported_on"),
        ("video_segment_metrics", ("reported_on",), "video segment reported_on"),
    )
    for list_key, date_fields, label in checks:
        for row in _records(evidence.get(list_key)):
            for field in date_fields:
                if row.get(field) in (None, ""):
                    continue
                observed = _date_value(row[field], field=f"{label}.{field}")
                if observed > cutoff:
                    raise AgentError(
                        f"Evidence contains {label} {row.get('report_id') or row.get('limit_id') or row.get('comparison_id') or row.get('delivery_id') or ''!r} after as_of."
                    )


def _metric_output(placement: Mapping[str, Any]) -> dict[str, Any]:
    primary = placement.get("primary")
    secondary = placement.get("secondary")
    spend = placement.get("spend")
    outcomes = placement.get("qualifying_outcomes")
    if not isinstance(primary, Mapping) or not isinstance(secondary, Mapping):
        raise AgentError("A placement is missing its primary or secondary metric object.")
    scope_id = placement.get("scope_id")
    ad_id = placement.get("ad_id")
    if ad_id is None or scope_id is None:
        raise AgentError("A decision metric is missing its ad or scope ID.")
    return {
        "ad_variant_id": str(ad_id),
        "scope": {"scope_id": str(scope_id)},
        "spend_usd": spend.get("value_usd") if isinstance(spend, Mapping) else None,
        "qualifying_outcomes": outcomes.get("value") if isinstance(outcomes, Mapping) else None,
        "primary": {
            "name": primary.get("name"),
            "value": primary.get("value"),
            "unit": primary.get("unit"),
            "status": primary.get("status", "unavailable"),
        },
        "secondary": {
            "name": secondary.get("name"),
            "value": secondary.get("value"),
            "unit": secondary.get("unit"),
            "status": secondary.get("status", "unavailable"),
            "operator": secondary.get("operator"),
            "limit": secondary.get("limit"),
            "meets_limit": secondary.get("meets_limit"),
        },
    }


def _strings(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return sorted({str(item) for item in value if item is not None})


def _display_metric(metric: Mapping[str, Any]) -> str:
    value = metric.get("value")
    status = str(metric.get("status") or "unavailable")
    name = str(metric.get("name") or "metric")
    unit = str(metric.get("unit") or "")
    if value is None:
        return f"{name} {status}"
    return f"{name}={value}{(' ' + unit) if unit else ''} ({status})"


def _comparison_finding(comparison: Mapping[str, Any]) -> str:
    summaries: list[str] = []
    for arm in _records(comparison.get("arm_results")):
        arm_id = str(arm.get("arm_id") or "arm")
        delivery_ids = _strings(arm.get("delivery_ids"))
        metric_parts: list[str] = []
        for placement in _records(arm.get("placement_metrics")):
            primary = placement.get("primary")
            secondary = placement.get("secondary")
            spend = placement.get("spend")
            outcomes = placement.get("qualifying_outcomes")
            pieces = [
                f"ad {placement.get('ad_id')} in scope {placement.get('scope_id')}",
            ]
            if isinstance(spend, Mapping):
                pieces.append(f"spend ${spend.get('value_usd')} ({spend.get('status')})")
            if isinstance(outcomes, Mapping):
                pieces.append(
                    f"qualifying outcomes {outcomes.get('value')} ({outcomes.get('status')})"
                )
            if isinstance(primary, Mapping):
                pieces.append(_display_metric(primary))
            if isinstance(secondary, Mapping):
                secondary_text = _display_metric(secondary)
                secondary_text += f", meets limit={secondary.get('meets_limit')}"
                pieces.append(secondary_text)
            metric_parts.append("; ".join(pieces))
        deliveries_text = f"; deliveries={','.join(delivery_ids)}" if delivery_ids else ""
        summaries.append(f"{arm_id}: " + " | ".join(metric_parts) + deliveries_text)
    claim_scope = comparison.get("claim_scope")
    prefix = "Completed comparison; "
    if claim_scope:
        prefix += f"interpret results within {claim_scope}. "
    else:
        prefix += "the result applies to the recorded arms. "
    return prefix + " ".join(summaries)


def _comparison_output(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    for comparison in _records(metrics.get("comparisons")):
        if comparison.get("status") != "analyzed" or comparison.get("comparison_supported") is not True:
            continue
        comparison_id = comparison.get("comparison_id")
        arms = _strings(comparison.get("arm_ids"))
        if comparison_id is None or not arms:
            continue
        comparisons.append(
            {
                "status": "analyzed",
                "comparison_id": str(comparison_id),
                "arms": arms,
                "varied": _strings(comparison.get("changed_elements")),
                "held_fixed": _strings(comparison.get("held_fixed")),
                "finding": _comparison_finding(comparison),
            }
        )
    return comparisons


def _creative_recommendations(creative: Mapping[str, Any]) -> list[dict[str, Any]]:
    client_ad_ids = {
        str(ad["ad_id"])
        for ad in _records(creative.get("ads"))
        if ad.get("ad_id") is not None
    }
    recommendations: list[dict[str, Any]] = []
    for rec in _records(creative.get("creative_recommendations")):
        ad_id = rec.get("ad_variant_id")
        if ad_id is not None and str(ad_id) not in client_ad_ids:
            continue
        if rec.get("element") is None or rec.get("proposed_change") is None:
            raise AgentError("A creative recommendation is missing a published required field.")
        result = {
            "ad_variant_id": str(ad_id) if ad_id is not None else None,
            "element": str(rec["element"]),
            "proposed_change": str(rec["proposed_change"]),
        }
        if rec.get("reference") is not None:
            result["reference"] = str(rec["reference"])
        recommendations.append(result)
    return recommendations


def _source_id_set(evidence: Mapping[str, Any]) -> set[str]:
    grouped = evidence.get("evidence_ids")
    if not isinstance(grouped, Mapping):
        return set()
    ids: set[str] = set()
    for key, values in grouped.items():
        if key in {"all_source_ids", "excluded_record_ids"}:
            continue
        if isinstance(values, (list, tuple, set)):
            ids.update(str(value) for value in values if value is not None)
    # Some selected pending reports also appear in the audit's excluded IDs
    # because their future settlement is unavailable. Their record remains
    # valid evidence for a pending status, so included category IDs win.
    return ids


def _evidence_refs(
    request: Mapping[str, Any],
    evidence: Mapping[str, Any],
    metrics: Mapping[str, Any],
    allocation: Mapping[str, Any],
    creative: Mapping[str, Any],
    client_ad_ids: set[str],
    comparisons: list[dict[str, Any]],
) -> list[dict[str, str]]:
    valid_ids = _source_id_set(evidence)
    refs: dict[str, str] = {}

    def add(source_id: Any, detail: str) -> None:
        if source_id is None:
            return
        source = str(source_id)
        if source not in valid_ids:
            raise AgentError(f"An engine referenced evidence ID {source!r} outside filtered case evidence.")
        refs.setdefault(source, detail)

    case_id = request.get("case_id")
    add(case_id, "Request record defines the campaign, cutoff, budget, objective, and constraints.")

    brief = evidence.get("campaign_brief")
    if isinstance(brief, Mapping):
        add(brief.get("source_id"), "Campaign brief defines the client campaign context.")

    for scope in _records(evidence.get("scopes")) + _records(evidence.get("eligible_scopes")) + _records(evidence.get("ineligible_scopes")):
        scope_id = scope.get("scope_id")
        if scope_id is not None:
            status = "eligible" if scope.get("eligible") in (True, 1, "1") else "scope eligibility and spend limit evidence"
            add(scope_id, f"Scope record supports {status} review.")

    for recommendation in _records(creative.get("creative_recommendations")):
        if recommendation.get("ad_variant_id") is not None:
            add(recommendation["ad_variant_id"], "Client campaign ad variant is the subject of a creative recommendation.")

    delivery_by_id = {
        str(row["delivery_id"]): row
        for row in _records(evidence.get("deliveries"))
        if row.get("delivery_id") is not None
    }
    outcome_by_id = {
        str(row.get("report_id")): row
        for row in _records(evidence.get("outcome_reports"))
        if row.get("report_id") is not None
    }
    secondary_by_id = {
        str(row.get("report_id")): row
        for row in _records(evidence.get("secondary_reports"))
        if row.get("report_id") is not None
    }
    scopes_by_id = {
        str(row.get("scope_id")): row
        for row in _records(evidence.get("scopes")) + _records(evidence.get("eligible_scopes"))
        if row.get("scope_id") is not None
    }

    for placement in _records(metrics.get("placements")):
        ad_id = placement.get("ad_id")
        if ad_id is None or str(ad_id) not in client_ad_ids:
            continue
        add(ad_id, "Client campaign ad variant is included in the placement metric review.")
        scope_id = placement.get("scope_id")
        if scope_id is not None:
            scope = scopes_by_id.get(str(scope_id), {})
            geo = ", ".join(str(scope[key]) for key in ("country", "region") if scope.get(key))
            detail = "Eligible scope supports this placement's metric calculation."
            if geo:
                detail = f"Eligible {geo} scope supports this placement's metric calculation."
            add(scope_id, detail)
        for delivery_id in _strings(placement.get("source_delivery_ids")):
            row = delivery_by_id.get(delivery_id, {})
            ad_text = str(row.get("ad_id") or ad_id)
            date_text = str(row.get("delivery_date") or "")
            spend = row.get("spend_usd")
            detail = f"Delivery supports observed spend and metrics for {ad_text}."
            if date_text:
                detail = f"Delivery for {ad_text} on {date_text} supports the placement metrics."
            if spend is not None:
                detail += f" Reported spend: ${spend}."
            add(delivery_id, detail)
        primary = placement.get("primary") if isinstance(placement.get("primary"), Mapping) else {}
        secondary = placement.get("secondary") if isinstance(placement.get("secondary"), Mapping) else {}
        for report_id in _strings(primary.get("source_report_ids")):
            report = outcome_by_id.get(report_id, {})
            value = report.get("measurement_value", report.get("count"))
            add(report_id, f"Outcome report supports {primary.get('name')}={primary.get('value')} ({primary.get('status')}); source measurement={value}.")
        for report_id in _strings(secondary.get("source_report_ids")):
            report = secondary_by_id.get(report_id, {})
            numerator, denominator = report.get("numerator"), report.get("denominator")
            detail = f"Secondary report supports {secondary.get('name')}={secondary.get('value')} ({secondary.get('status')})."
            if numerator is not None and denominator is not None:
                detail += f" Recorded numerator/denominator: {numerator}/{denominator}."
            add(report_id, detail)

    for limit in _records(evidence.get("ad_limits")):
        limit_id = limit.get("limit_id")
        if limit_id is not None:
            add(limit_id, f"Applicable spend limit; effective {limit.get('effective_on')} and reported {limit.get('reported_on')}.")

    for detail in _records(allocation.get("allocation_details")):
        support = detail.get("supporting_evidence_ids")
        if not isinstance(support, Mapping):
            continue
        for key, label in (
            ("scope_id", "Selected allocation uses this eligible scope."),
            ("ad_id", "Selected allocation uses this client ad variant."),
            ("delivery_ids", "Delivery supports the selected placement."),
            ("primary_report_ids", "Outcome report supports the selected objective metric."),
            ("secondary_report_ids", "Secondary report supports the selected threshold review."),
            ("ad_limit_ids", "Limit record constrains the selected allocation."),
        ):
            values = support.get(key)
            for value in values if isinstance(values, (list, tuple, set)) else [values]:
                add(value, label)

    comparison_ids = {str(row["comparison_id"]) for row in comparisons if row.get("comparison_id") is not None}
    arm_rows = _records(evidence.get("ab_tests"))
    for row in arm_rows:
        comparison_id = row.get("comparison_id")
        if comparison_id is None or str(comparison_id) not in comparison_ids:
            continue
        add(comparison_id, "Supported completed A/B comparison design and assignment record.")
        add(row.get("arm_id"), "Recorded comparison arm used in the finding.")
        add(row.get("delivery_id"), "Delivery belongs to a recorded comparison arm.")
    for source in _records(creative.get("evidence_refs")):
        add(source.get("source_id"), str(source.get("detail") or "Creative recommendation source."))

    return [{"source_id": source_id, "detail": refs[source_id]} for source_id in sorted(refs)]


def _validate_allocation(
    request: Mapping[str, Any],
    evidence: Mapping[str, Any],
    allocation: Mapping[str, Any],
    client_ad_ids: set[str],
) -> tuple[list[dict[str, Any]], Decimal]:
    budget = _decimal(request.get("budget_usd"), field="request.budget_usd")
    raw_allocations = allocation.get("allocations")
    if not isinstance(raw_allocations, list):
        raise AgentError("Allocator result did not contain an allocations array.")
    eligible_scope_ids = {
        str(row["scope_id"])
        for row in _records(evidence.get("eligible_scopes"))
        if row.get("scope_id") is not None
    }
    allocations: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    total = Decimal("0.00")
    for item in raw_allocations:
        if not isinstance(item, Mapping):
            raise AgentError("Allocator returned a malformed allocation record.")
        ad_id = item.get("ad_variant_id")
        scope = item.get("scope")
        scope_id = scope.get("scope_id") if isinstance(scope, Mapping) else None
        if ad_id is None or scope_id is None:
            raise AgentError("An allocation is missing ad_variant_id or scope.scope_id.")
        ad_id, scope_id = str(ad_id), str(scope_id)
        if ad_id not in client_ad_ids:
            raise AgentError(f"Allocator selected non-client or peer ad {ad_id!r}.")
        if scope_id not in eligible_scope_ids:
            raise AgentError(f"Allocator selected ineligible or unknown scope {scope_id!r}.")
        pair = (ad_id, scope_id)
        if pair in seen_pairs:
            raise AgentError(f"Allocator returned duplicate ad/scope allocation {pair!r}.")
        seen_pairs.add(pair)
        amount = _decimal(item.get("allocation_usd"), field="allocation_usd")
        if amount < 0:
            raise AgentError("Allocation amount cannot be negative.")
        total += amount
        allocations.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "allocation_usd": _number_for_json(amount),
            }
        )

    unallocated = _decimal(allocation.get("unallocated_budget_usd"), field="unallocated_budget_usd")
    if unallocated < 0 or total > budget or total + unallocated != budget:
        raise AgentError("Allocation and unallocated amount do not reconcile to the request budget.")
    reconciliation = allocation.get("budget_reconciliation")
    if isinstance(reconciliation, Mapping) and reconciliation.get("reconciles") is not True:
        raise AgentError("Allocator reported a failed budget reconciliation.")
    return allocations, unallocated


def _rationale(
    request: Mapping[str, Any],
    allocation: Mapping[str, Any],
    allocations: list[dict[str, Any]],
    unallocated: Decimal,
) -> str:
    budget = _decimal(request.get("budget_usd"), field="request.budget_usd")
    spent = budget - unallocated
    objective = str(request.get("objective") or "stated objective")
    cutoff = str(request.get("as_of") or "the request cutoff")
    parts = [
        f"Used {objective} evidence available by {cutoff}.",
        f"Assigned ${spent:.2f} of the ${budget:.2f} request budget across {len(allocations)} placement(s); ${unallocated:.2f} remains unallocated.",
    ]
    details = [
        str(row.get("explanation"))
        for row in _records(allocation.get("allocation_details"))
        if row.get("explanation")
    ]
    if details:
        parts.append("Selection: " + " ".join(details))
    else:
        rejected = _records(allocation.get("rejected_candidates"))
        if rejected:
            reasons = sorted({str(row.get("reason")) for row in rejected if row.get("reason")})
            if reasons:
                parts.append("Unfunded candidates were limited by: " + ", ".join(reasons) + ".")
    secondary_name = request.get("secondary_metric")
    if secondary_name:
        parts.append(
            f"Secondary constraint checked: {secondary_name} {request.get('secondary_operator')} {request.get('secondary_limit_pct')}."
        )
    return " ".join(parts)


class CampaignAgent:
    """Run each request through the existing deterministic engines once."""

    def __init__(
        self,
        data_access: CampaignDataAccess | None = None,
        *,
        repo_root: str | os.PathLike[str] | None = None,
        evidence_engine: Any | None = None,
        metrics_engine: Any | None = None,
        allocator: Any | None = None,
        creative_engine: Any | None = None,
    ) -> None:
        self.repo_root = resolve_repo_root(repo_root or getattr(data_access, "repo_root", None))
        self._owns_data_access = data_access is None
        self.data_access = data_access or CampaignDataAccess(repo_root=self.repo_root)
        self.evidence_engine = evidence_engine or EvidenceEngine(data_access=self.data_access)
        self.metrics_engine = metrics_engine or MetricsEngine(evidence_engine=self.evidence_engine)
        self.allocator = allocator or BudgetAllocator(
            evidence_engine=self.evidence_engine,
            metrics_engine=self.metrics_engine,
        )
        self.creative_engine = creative_engine or CreativeEngine(
            evidence_engine=self.evidence_engine,
            metrics_engine=self.metrics_engine,
            repo_root=self.repo_root,
        )

    def __enter__(self) -> "CampaignAgent":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_data_access:
            self.data_access.close()

    def get_requests(self, *, sample: bool = False) -> list[dict[str, Any]]:
        """Load a copy of either the scored requests or the separate samples."""
        return list(self.data_access.iter_requests(sample=sample))

    def _process_case(self, source_request: Mapping[str, Any], *, sample: bool) -> tuple[dict[str, str], dict[str, Any]]:
        case_id = source_request.get("case_id")
        if case_id is None or not str(case_id).strip():
            raise AgentError("Request row has no case_id.")
        case_id = str(case_id)
        trace: dict[str, Any] = {
            "trace_version": "1.0",
            "case_id": case_id,
            "campaign_id": source_request.get("campaign_id"),
            "as_of": source_request.get("as_of"),
            "request_source": "sample" if sample else "scored",
            "status": "running",
            "stages": [],
            "evidence_ids": {},
            "model_usage": {
                "providers": [],
                "models": [],
                "model_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0,
                "external_tool_calls": 0,
                "tools_used": [],
            },
        }
        current_stage = "data_access"
        try:
            request = dict(source_request)
            trace["stages"].append({"name": current_stage, "status": "completed"})

            current_stage = "evidence"
            evidence = self.evidence_engine.get_case_evidence(case_id, sample=sample)
            if evidence is None:
                raise AgentError(f"No {'sample' if sample else 'scored'} evidence found for case {case_id!r}.")
            _validate_request_match(request, evidence)
            _validate_cutoff(evidence)
            trace["evidence_ids"] = dict(evidence.get("evidence_ids") or {})
            trace["stages"].append({"name": current_stage, "status": "completed"})

            current_stage = "metrics"
            metrics = self.metrics_engine.calculate(evidence)
            trace["stages"].append({"name": current_stage, "status": "completed"})

            current_stage = "allocation"
            allocation = self.allocator.allocate(evidence, metrics)
            trace["stages"].append({"name": current_stage, "status": "completed"})

            current_stage = "creative"
            creative = self.creative_engine.analyze(evidence, metrics)
            trace["stages"].append({"name": current_stage, "status": "completed"})

            current_stage = "output_construction"
            client_ad_ids = {
                str(ad["ad_id"])
                for ad in _records(creative.get("ads"))
                if ad.get("ad_id") is not None
            }
            placements = [
                row
                for row in _records(metrics.get("placements"))
                if row.get("ad_id") is not None and str(row.get("ad_id")) in client_ad_ids
            ]
            decision_metrics = [_metric_output(placement) for placement in placements]
            comparisons = _comparison_output(metrics)
            recommendations = _creative_recommendations(creative)
            output_allocations, unallocated = _validate_allocation(
                request, evidence, allocation, client_ad_ids
            )
            refs = _evidence_refs(
                request,
                evidence,
                metrics,
                allocation,
                creative,
                client_ad_ids,
                comparisons,
            )
            row = {
                "case_id": case_id,
                "allocations_json": _compact_json_array(output_allocations, field="allocations_json"),
                "unallocated_budget_usd": f"{unallocated:.2f}",
                "decision_metrics_json": _compact_json_array(decision_metrics, field="decision_metrics_json"),
                "creative_recommendations_json": _compact_json_array(recommendations, field="creative_recommendations_json"),
                "comparisons_json": _compact_json_array(comparisons, field="comparisons_json"),
                "evidence_refs_json": _compact_json_array(refs, field="evidence_refs_json"),
                "rationale": _rationale(request, allocation, output_allocations, unallocated),
            }
            if tuple(row) != OUTPUT_COLUMNS:
                raise AgentError("Constructed output fields do not match the published CSV column order.")
            trace["stages"].append({"name": current_stage, "status": "completed"})
            trace["status"] = "completed"
            trace["output_summary"] = {
                "allocation_count": len(output_allocations),
                "decision_metric_count": len(decision_metrics),
                "creative_recommendation_count": len(recommendations),
                "comparison_count": len(comparisons),
                "evidence_reference_count": len(refs),
                "unallocated_budget_usd": f"{unallocated:.2f}",
            }
            return row, trace
        except Exception as exc:
            trace["status"] = "error"
            trace["stages"].append({"name": current_stage, "status": "failed"})
            trace["error"] = {"type": type(exc).__name__, "message": str(exc)}
            try:
                setattr(exc, "case_trace", trace)
            except (AttributeError, TypeError):
                pass
            LOGGER.error("Case %s failed at %s: %s", case_id, current_stage, exc)
            raise

    def run(
        self,
        requests: Iterable[Mapping[str, Any]] | None = None,
        *,
        sample: bool = False,
        output_path: str | os.PathLike[str] | None = None,
        trace_path: str | os.PathLike[str] | None = None,
    ) -> RunResult:
        """Process requests independently; write CSV only for a complete run."""
        source_rows = [dict(row) for row in (requests if requests is not None else self.get_requests(sample=sample))]
        ids = [str(row.get("case_id") or "") for row in source_rows]
        duplicates = sorted(case_id for case_id, count in Counter(ids).items() if case_id and count > 1)
        if duplicates:
            raise AgentError(f"Duplicate case IDs in request source: {', '.join(duplicates)}")

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        rows: list[dict[str, str]] = []
        traces: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for request in source_rows:
            try:
                row, trace = self._process_case(request, sample=sample)
                trace["run_id"] = run_id
                rows.append(row)
            except Exception as exc:
                case_id = str(request.get("case_id") or "")
                trace = getattr(exc, "case_trace", None)
                if not isinstance(trace, dict):
                    trace = {
                        "trace_version": "1.0",
                        "case_id": case_id or None,
                        "campaign_id": request.get("campaign_id"),
                        "as_of": request.get("as_of"),
                        "request_source": "sample" if sample else "scored",
                        "status": "error",
                        "stages": [{"name": "case_processing", "status": "failed"}],
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                        "model_usage": {
                            "providers": [], "models": [], "model_calls": 0,
                            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                            "estimated_cost_usd": 0, "external_tool_calls": 0, "tools_used": [],
                        },
                    }
                trace["run_id"] = run_id
                errors.append({"case_id": case_id, "error": f"{type(exc).__name__}: {exc}"})
            traces.append(trace)

        result = RunResult(rows=rows, traces=traces, errors=errors)
        if trace_path is not None:
            self.write_traces(trace_path, traces)
        if result.complete:
            self._validate_run_coverage(source_rows, rows)
            if output_path is not None:
                self.write_csv(output_path, rows)
        return result

    @staticmethod
    def _validate_run_coverage(source_rows: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> None:
        expected = [str(row.get("case_id")) for row in source_rows]
        actual = [str(row.get("case_id")) for row in rows]
        if expected != actual:
            raise AgentError("Successful output rows do not cover source case IDs once and in source order.")
        if any(tuple(row) != OUTPUT_COLUMNS for row in rows):
            raise AgentError("A successful output row does not match the published schema.")

    def _assert_not_dataset(self, path: Path) -> None:
        dataset = (self.repo_root / "dataset").resolve()
        resolved = path.resolve()
        try:
            resolved.relative_to(dataset)
        except ValueError:
            return
        raise AgentError("The orchestrator will not write generated files inside dataset/.")

    def write_csv(self, output_path: str | os.PathLike[str], rows: Sequence[Mapping[str, Any]]) -> None:
        path = Path(output_path).expanduser().resolve()
        self._assert_not_dataset(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False,
            ) as handle:
                temp_path = Path(handle.name)
                writer = csv.DictWriter(
                    handle,
                    fieldnames=OUTPUT_COLUMNS,
                    extrasaction="raise",
                    lineterminator="\n",
                )
                writer.writeheader()
                for row in rows:
                    if tuple(row) != OUTPUT_COLUMNS:
                        raise AgentError("Refusing to write a row with non-contract output columns.")
                    writer.writerow(dict(row))
            os.replace(temp_path, path)
        except Exception:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    def write_traces(self, trace_path: str | os.PathLike[str], traces: Sequence[Mapping[str, Any]]) -> None:
        path = Path(trace_path).expanduser().resolve()
        self._assert_not_dataset(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for trace in traces:
                handle.write(
                    json.dumps(_json_safe(dict(trace)), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                )
                handle.write("\n")


def _default_trace_path(repo_root: Path, source: str) -> Path:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return repo_root / "code" / "evaluation" / "agent_traces" / f"{source}-{run_id}.jsonl"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build campaign plans from the selected request CSV.")
    parser.add_argument("--source", choices=("scored", "sample"), default="scored")
    parser.add_argument("--output", help="CSV destination; defaults to repository-root output.csv for scored runs.")
    parser.add_argument("--trace", help="JSONL per-case trace path; defaults under code/evaluation/agent_traces/.")
    args = parser.parse_args(argv)
    repo_root = resolve_repo_root()
    output_path: Path | None = None
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = repo_root / output_path
    elif args.source == "scored":
        output_path = repo_root / "output.csv"
    trace_path = Path(args.trace) if args.trace else _default_trace_path(repo_root, args.source)
    if not trace_path.is_absolute():
        trace_path = repo_root / trace_path

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    try:
        with CampaignDataAccess(repo_root=repo_root) as data:
            with CampaignAgent(data, repo_root=repo_root) as agent:
                requests = agent.get_requests(sample=args.source == "sample")
                result = agent.run(
                    requests,
                    sample=args.source == "sample",
                    output_path=output_path,
                    trace_path=trace_path,
                )
        print(f"Source: {args.source}; cases: {len(requests)}; successful: {len(result.rows)}; failed: {len(result.errors)}")
        if output_path is not None and result.complete:
            print(f"Output CSV: {output_path}")
        elif output_path is not None:
            print("CSV not written because one or more cases failed.")
        print(f"Per-case traces: {trace_path}")
        if result.errors:
            for error in result.errors:
                print(f"  {error['case_id']}: {error['error']}", file=sys.stderr)
            return 1
        print("Model calls: 0; tokens: 0; estimated model cost: $0.00; external tools: 0")
        return 0
    except Exception as exc:
        print(f"Agent run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
