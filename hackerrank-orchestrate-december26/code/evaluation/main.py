"""Transparent participant-run audit of the scored campaign decisions.

This is not HackerRank's evaluator and produces no numeric score. It checks
published output/data rules, cross-checks serialized metrics with the local
cutoff-aware evidence and metrics engines, and labels qualitative claims that
still need a human reviewer.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import OUTPUT_COLUMNS  # noqa: E402
from data_access import CampaignDataAccess  # noqa: E402
from evidence import EvidenceEngine  # noqa: E402
from metrics import MetricsEngine  # noqa: E402


VERDICT_LABELS = (
    "SUPPORTED",
    "PARTIALLY_SUPPORTED",
    "INSUFFICIENT_EVIDENCE",
    "ISSUE_FOUND",
)
CHECK_STATES = ("VERIFIED", "ISSUE", "UNKNOWN", "NOT_APPLICABLE")
JSON_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)
METRIC_FIELDS = (
    "spend_usd",
    "qualifying_outcomes",
    "primary.name",
    "primary.value",
    "primary.unit",
    "primary.status",
    "secondary.name",
    "secondary.value",
    "secondary.unit",
    "secondary.status",
    "secondary.operator",
    "secondary.limit",
    "secondary.meets_limit",
)
STAGE_NAMES = (
    "data_access",
    "evidence",
    "metrics",
    "allocation",
    "creative",
    "output_construction",
)
_CENT = Decimal("0.01")


class EvaluationInputError(RuntimeError):
    """Raised when the scored inputs cannot be read safely."""


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip().replace(",", "").replace("$", "")
        if not value:
            return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def _number_equal(actual: Any, expected: Any) -> bool:
    left, right = _decimal(actual), _decimal(expected)
    if left is None or right is None:
        return left is None and right is None
    return left.quantize(_CENT, rounding=ROUND_HALF_UP) == right.quantize(
        _CENT, rounding=ROUND_HALF_UP
    )


def _money(value: Any) -> str:
    number = _decimal(value)
    return "unknown" if number is None else f"${number.quantize(_CENT, rounding=ROUND_HALF_UP):,.2f}"


def _json_array(row: Mapping[str, Any], field: str) -> tuple[list[Any], str | None]:
    raw = row.get(field)
    if raw is None or not str(raw).strip():
        return [], f"{field} is empty; expected a JSON array."
    try:
        parsed = json.loads(str(raw))
    except (json.JSONDecodeError, TypeError) as exc:
        return [], f"{field} is invalid JSON: {exc}"
    if not isinstance(parsed, list):
        return [], f"{field} is JSON {type(parsed).__name__}, not an array."
    if not all(isinstance(item, dict) for item in parsed):
        return [], f"{field} contains a non-object array item."
    return parsed, None


def _ids(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set)):
        return []
    return sorted({str(value) for value in values if value is not None})


def _all_evidence_ids(grouped: Any, *, include_excluded: bool = False) -> set[str]:
    if not isinstance(grouped, Mapping):
        return set()
    result: set[str] = set()
    for key, values in grouped.items():
        if key == "all_source_ids" or (key == "excluded_record_ids" and not include_excluded):
            continue
        result.update(_ids(values))
    return result


def _date(value: Any) -> date | None:
    try:
        return date.fromisoformat(_text(value))
    except (TypeError, ValueError):
        return None


def _metric_projection(placement: Mapping[str, Any]) -> dict[str, Any]:
    primary = placement.get("primary") if isinstance(placement.get("primary"), Mapping) else {}
    secondary = placement.get("secondary") if isinstance(placement.get("secondary"), Mapping) else {}
    spend = placement.get("spend") if isinstance(placement.get("spend"), Mapping) else {}
    outcomes = placement.get("qualifying_outcomes") if isinstance(placement.get("qualifying_outcomes"), Mapping) else {}
    return {
        "ad_variant_id": _text(placement.get("ad_id")),
        "scope": {"scope_id": _text(placement.get("scope_id"))},
        "spend_usd": spend.get("value_usd"),
        "qualifying_outcomes": outcomes.get("value"),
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


def _field(item: Mapping[str, Any], dotted_name: str) -> Any:
    current: Any = item
    for part in dotted_name.split("."):
        current = current.get(part) if isinstance(current, Mapping) else None
    return current


def _same_field(name: str, left: Any, right: Any) -> bool:
    if name in {"spend_usd", "qualifying_outcomes", "primary.value", "secondary.value", "secondary.limit"}:
        return _number_equal(left, right)
    return left == right


def _brief_definition(brief: Any, label: str) -> str | None:
    if not isinstance(brief, Mapping):
        return None
    text = _text(brief.get("text"))
    match = re.search(rf"(?im)^\s*{re.escape(label)}\s*:\s*(.+?)\s*$", text)
    return match.group(1).strip() if match else None


def _check(
    checks: list[dict[str, Any]],
    area: str,
    name: str,
    state: str,
    detail: str,
    source_ids: Iterable[Any] = (),
) -> None:
    if state not in CHECK_STATES:
        raise ValueError(f"Unknown check state: {state}")
    checks.append(
        {
            "area": area,
            "name": name,
            "state": state,
            "detail": detail,
            "source_ids": _ids(list(source_ids)),
        }
    )


def _primary_formula_check(
    objective: str, placement: Mapping[str, Any]
) -> tuple[str, str]:
    primary = placement.get("primary") if isinstance(placement.get("primary"), Mapping) else {}
    outcomes = placement.get("qualifying_outcomes") if isinstance(placement.get("qualifying_outcomes"), Mapping) else {}
    spend = placement.get("spend") if isinstance(placement.get("spend"), Mapping) else {}
    if primary.get("status") != "confirmed":
        if primary.get("value") is not None:
            return "ISSUE", "A non-confirmed primary metric carries a numeric value."
        return "UNKNOWN", f"Primary value is {primary.get('status', 'unavailable')}; no zero was inferred."
    count = _decimal(outcomes.get("value"))
    spend_value = _decimal(spend.get("value_usd"))
    primary_value = _decimal(primary.get("value"))
    if count is None or spend_value is None or primary_value is None:
        return "UNKNOWN", "Confirmed primary metric lacks a numeric source component."
    if objective == "max_confirmed_outcomes":
        expected = count
        formula = "confirmed qualifying outcomes"
    elif objective == "cost_per_outcome":
        if count <= 0:
            return "UNKNOWN", "Cost per outcome is undefined when confirmed outcomes are zero."
        expected = spend_value / count
        formula = "observed spend / confirmed qualifying outcomes"
    elif objective == "net_value":
        unit_value = _decimal(primary.get("unit_value_usd"))
        incentive = _decimal(primary.get("incentive_cost_usd_used"))
        if unit_value is None or incentive is None:
            return "UNKNOWN", "Net value cannot be independently recomputed without the supported unit value and incentive cost."
        expected = count * (unit_value - incentive) - spend_value
        formula = "outcomes × (unit contribution − per-outcome incentive) − observed spend"
    else:
        return "UNKNOWN", f"Unsupported objective {objective!r}; no alternate formula was assumed."
    if expected.quantize(_CENT, rounding=ROUND_HALF_UP) != primary_value.quantize(_CENT, rounding=ROUND_HALF_UP):
        return "ISSUE", f"Formula mismatch: {formula} gives {_money(expected)}, while the engine metric is {_money(primary_value)}."
    return "VERIFIED", f"Formula verified: {formula} = {_money(primary_value)}."


def _secondary_formula_check(placement: Mapping[str, Any]) -> tuple[str, str]:
    secondary = placement.get("secondary") if isinstance(placement.get("secondary"), Mapping) else {}
    if secondary.get("status") != "confirmed":
        if secondary.get("value") is not None or secondary.get("meets_limit") is not None:
            return "ISSUE", "A non-confirmed secondary metric carries a rate or threshold decision."
        return "UNKNOWN", f"Secondary metric is {secondary.get('status', 'unavailable')}; no rate or pass was inferred."
    numerator = _decimal(secondary.get("numerator"))
    denominator = _decimal(secondary.get("denominator"))
    reported_value = _decimal(secondary.get("value"))
    if numerator is None or denominator is None or denominator <= 0 or reported_value is None:
        return "UNKNOWN", "A confirmed rate is missing valid numerator, positive denominator, or value."
    calculated = numerator * Decimal(100) / denominator
    if calculated.quantize(_CENT, rounding=ROUND_HALF_UP) != reported_value.quantize(_CENT, rounding=ROUND_HALF_UP):
        return "ISSUE", f"Rate mismatch: 100 × {numerator} / {denominator} is {_money(calculated)}, recorded rate is {reported_value}% ."
    operator = _text(secondary.get("operator"))
    limit = _decimal(secondary.get("limit"))
    if limit is None or operator not in {"<", "<=", ">", ">=", "=", "=="}:
        return "UNKNOWN", "The request does not provide a usable secondary operator and limit."
    passes = {
        "<": calculated < limit,
        "<=": calculated <= limit,
        ">": calculated > limit,
        ">=": calculated >= limit,
        "=": calculated == limit,
        "==": calculated == limit,
    }[operator]
    if secondary.get("meets_limit") is not passes:
        return "ISSUE", f"Threshold mismatch: {calculated}% {operator} {limit}% evaluates to {passes}, but meets_limit is {secondary.get('meets_limit')!r}."
    return "VERIFIED", f"Rate and request threshold verified: {numerator}/{denominator} = {calculated.quantize(_CENT, rounding=ROUND_HALF_UP)}%; {operator} {limit}% is {('met' if passes else 'not met')}."


def _metric_details(metrics: Sequence[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for metric in metrics:
        pair = f"{_text(metric.get('ad_variant_id'))}@{_text((metric.get('scope') or {}).get('scope_id') if isinstance(metric.get('scope'), Mapping) else '')}"
        primary = metric.get("primary") if isinstance(metric.get("primary"), Mapping) else {}
        secondary = metric.get("secondary") if isinstance(metric.get("secondary"), Mapping) else {}
        pvalue = "null" if primary.get("value") is None else str(primary.get("value"))
        svalue = "null" if secondary.get("value") is None else str(secondary.get("value"))
        detail = (
            f"{pair}: {primary.get('name')}={pvalue} ({primary.get('status')}); "
            f"{secondary.get('name')}={svalue} ({secondary.get('status')}, "
            f"meets_limit={secondary.get('meets_limit')})."
        )
        lines.append(detail)
    return lines


def evaluate_case(
    request: Mapping[str, Any],
    output_rows: Sequence[Mapping[str, Any]],
    traces: Sequence[Mapping[str, Any]],
    evidence: Mapping[str, Any] | None,
    metrics: Mapping[str, Any] | None,
    *,
    global_input_issues: Sequence[str] = (),
) -> dict[str, Any]:
    """Assess one scored case using explicit checks and preserve unknowns."""
    case_id = _text(request.get("case_id"))
    campaign_id = _text(request.get("campaign_id"))
    as_of = _text(request.get("as_of"))
    checks: list[dict[str, Any]] = []
    missing_evidence: list[str] = []
    qualitative: list[str] = []
    unverifiable: list[str] = []
    reasons: list[str] = []
    core_unknown = False

    def issue(area: str, name: str, detail: str, ids: Iterable[Any] = ()) -> None:
        _check(checks, area, name, "ISSUE", detail, ids)
        reasons.append(detail)

    def unknown(area: str, name: str, detail: str, *, core: bool = False, ids: Iterable[Any] = ()) -> None:
        nonlocal core_unknown
        _check(checks, area, name, "UNKNOWN", detail, ids)
        if core:
            core_unknown = True
            missing_evidence.append(detail)

    def verified(area: str, name: str, detail: str, ids: Iterable[Any] = ()) -> None:
        _check(checks, area, name, "VERIFIED", detail, ids)

    for detail in global_input_issues:
        issue("output", "global_input_integrity", detail)

    if len(output_rows) == 0:
        issue("output", "scored_row_present", "No output.csv row exists for this scored case.")
        output: Mapping[str, Any] = {}
    else:
        output = output_rows[0]
        if len(output_rows) > 1:
            issue("output", "unique_case_row", f"Found {len(output_rows)} output rows for one scored case_id.")
        else:
            verified("output", "unique_case_row", "Exactly one output row is present for this scored case.")
        if _text(output.get("case_id")) != case_id:
            issue("output", "case_id_matches_request", f"Output case_id {_text(output.get('case_id'))!r} does not match request {case_id!r}.")

    if not traces:
        unknown("evidence", "agent_trace_present", "No per-case scored trace is available to inspect.", core=True)
        trace: Mapping[str, Any] = {}
    else:
        trace = traces[0]
        if len(traces) > 1:
            issue("evidence", "unique_case_trace", f"Found {len(traces)} traces for one scored case_id.")
        if _text(trace.get("request_source")) != "scored":
            issue("evidence", "trace_request_source", "Trace is not marked as a scored-request trace.")
        if _text(trace.get("case_id")) != case_id or _text(trace.get("campaign_id")) != campaign_id:
            issue("evidence", "trace_request_identity", "Trace case_id or campaign_id does not match the scored request.")
        if _text(trace.get("as_of")) != as_of:
            issue("evidence", "trace_cutoff", f"Trace as_of {_text(trace.get('as_of'))!r} differs from request cutoff {as_of!r}.")
        if trace.get("status") != "completed":
            unknown("evidence", "trace_completion", f"Trace status is {trace.get('status')!r}, not completed.", core=True)
        stage_rows = trace.get("stages") if isinstance(trace.get("stages"), list) else []
        stage_map = {str(item.get("name")): item.get("status") for item in stage_rows if isinstance(item, Mapping)}
        failed_stages = [name for name in STAGE_NAMES if stage_map.get(name) != "completed"]
        if failed_stages:
            unknown("evidence", "pipeline_stages", "Trace does not show completed stages: " + ", ".join(failed_stages) + ".", core=True)
        else:
            verified("evidence", "pipeline_stages", "All six recorded pipeline stages completed.")

    if evidence is None:
        unknown("evidence", "source_evidence_available", "Cutoff-filtered source evidence could not be retrieved.", core=True)
        evidence = {}
    else:
        request_from_evidence = evidence.get("request") if isinstance(evidence.get("request"), Mapping) else {}
        if _text(request_from_evidence.get("case_id")) != case_id or _text(request_from_evidence.get("campaign_id")) != campaign_id:
            issue("evidence", "source_request_identity", "Retrieved source evidence does not match the scored case and campaign.")
        if _text(evidence.get("as_of")) != as_of:
            issue("evidence", "source_cutoff", f"Evidence engine cutoff {_text(evidence.get('as_of'))!r} differs from request cutoff {as_of!r}.")
        else:
            verified("evidence", "source_cutoff", f"Source evidence is filtered to request as_of={as_of}.")

    request_objective = _text(request.get("objective")).casefold()
    brief = evidence.get("campaign_brief") if isinstance(evidence.get("campaign_brief"), Mapping) else None
    brief_id = brief.get("source_id") if brief else None
    brief_primary = _brief_definition(brief, "Primary metric")
    brief_outcome = _brief_definition(brief, "Qualifying outcome")
    if brief is None:
        unknown("evidence", "campaign_brief", "No campaign brief is linked to this case.", core=True)
    else:
        verified("evidence", "campaign_brief", f"Retrieved {brief_id}; brief primary definition: {brief_primary or 'not explicitly labeled'}; qualifying outcome: {brief_outcome or 'not explicitly labeled'}.", [brief_id])
    if request_objective in {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}:
        verified("decision", "objective_defined", f"Request objective is {request_objective}; success event is {_text(request.get('success_event')) or 'unspecified'}.", [case_id])
    else:
        unknown("decision", "objective_defined", f"Request objective {request_objective!r} is unsupported by the published metric engine; no replacement objective was assumed.", core=True)

    scopes = [x for x in evidence.get("scopes", []) if isinstance(x, Mapping)]
    eligible = [x for x in evidence.get("eligible_scopes", []) if isinstance(x, Mapping)]
    ineligible = [x for x in evidence.get("ineligible_scopes", []) if isinstance(x, Mapping)]
    unknown_scopes = [x for x in evidence.get("unknown_eligibility_scopes", []) if isinstance(x, Mapping)]
    scope_ids = { _text(x.get("scope_id")): x for x in scopes if _text(x.get("scope_id")) }
    eligible_scope_ids = { _text(x.get("scope_id")) for x in eligible if _text(x.get("scope_id")) }
    ineligible_scope_ids = { _text(x.get("scope_id")) for x in ineligible if _text(x.get("scope_id")) }
    verified("evidence", "scope_eligibility", f"Scopes retrieved: {len(scopes)}; explicitly eligible: {len(eligible)}; ineligible: {len(ineligible)}; unknown eligibility: {len(unknown_scopes)}.", [x.get("scope_id") for x in scopes])
    if unknown_scopes:
        unknown("evidence", "unknown_scope_eligibility", f"{len(unknown_scopes)} scope(s) have unknown eligibility and cannot support a funded placement.", core=False, ids=[x.get("scope_id") for x in unknown_scopes])

    ads = [x for x in evidence.get("ads", []) if isinstance(x, Mapping)]
    ad_by_id = {_text(x.get("ad_id")): x for x in ads if _text(x.get("ad_id"))}
    client_ad_ids = {
        ad_id for ad_id, ad in ad_by_id.items()
        if _text(ad.get("campaign_id")) == campaign_id and _text(ad.get("ad_source")).casefold() == "campaign"
    }

    collections = (
        ("deliveries", "delivery_date"),
        ("outcome_reports", "reported_on"),
        ("secondary_reports", "reported_on"),
        ("ad_limits", "reported_on"),
        ("ab_tests", "reported_on"),
        ("video_segment_metrics", "reported_on"),
    )
    future_records: list[str] = []
    malformed_dates: list[str] = []
    for collection, date_field in collections:
        for record in evidence.get(collection, []) if isinstance(evidence.get(collection), list) else []:
            if not isinstance(record, Mapping):
                continue
            rec_id = _text(record.get("delivery_id") or record.get("report_id") or record.get("limit_id") or record.get("comparison_id") or record.get("segment_report_id"))
            observed = _date(record.get(date_field))
            if observed is None:
                # Synthetic unavailable report rows intentionally have no report date.
                if record.get("status") != "unavailable":
                    malformed_dates.append(rec_id or collection)
            elif _date(as_of) is not None and observed > _date(as_of):
                future_records.append(rec_id or collection)
            if collection == "ad_limits":
                effective = _date(record.get("effective_on"))
                if effective is None or (_date(as_of) is not None and effective > _date(as_of)):
                    if record.get("current_status") != "superseded":
                        future_records.append(rec_id or "ad-limit-effective-date")
    if future_records:
        issue("evidence", "no_future_evidence", "Evidence object contains records dated after as_of: " + ", ".join(sorted(set(future_records))) + ".", future_records)
    else:
        verified("evidence", "no_future_evidence", "Retrieved delivery/report/limit/comparison/video records are not dated after as_of.")
    if malformed_dates:
        unknown("evidence", "source_record_dates", "Some source records have missing/invalid availability dates: " + ", ".join(sorted(set(malformed_dates))) + ".", core=False, ids=malformed_dates)

    outcome_rows = [x for x in evidence.get("outcome_reports", []) if isinstance(x, Mapping)]
    secondary_rows = [x for x in evidence.get("secondary_reports", []) if isinstance(x, Mapping)]
    pending_ids = [x.get("report_id") for x in outcome_rows + secondary_rows if _text(x.get("status")).casefold() == "pending"]
    unavailable_outcomes = [x.get("report_id") or x.get("delivery_id") for x in outcome_rows if _text(x.get("status")).casefold() == "unavailable"]
    unavailable_secondary = [x.get("report_id") or x.get("delivery_id") for x in secondary_rows if _text(x.get("status")).casefold() == "unavailable"]
    audit = [x for x in evidence.get("audit_exclusions", []) if isinstance(x, Mapping)]
    exclusion_counts = Counter(_text(x.get("reason")) or "unspecified" for x in audit)
    if pending_ids or unavailable_outcomes or unavailable_secondary:
        missing_evidence.extend(
            [f"Pending source report {value}." for value in _ids(pending_ids)]
            + [f"Unavailable outcome evidence for {value}." for value in _ids(unavailable_outcomes)]
            + [f"Unavailable secondary evidence for {value}." for value in _ids(unavailable_secondary)]
        )
        unknown(
            "evidence",
            "pending_or_unavailable_measurements",
            f"Cutoff-filtered reports include {len(_ids(pending_ids))} pending, {len(_ids(unavailable_outcomes))} unavailable outcome, and {len(_ids(unavailable_secondary))} unavailable secondary record(s); these values were not converted to zero.",
            core=False,
            ids=[*pending_ids, *unavailable_outcomes, *unavailable_secondary],
        )
    ambiguous_audit = [
        x for x in audit
        if "ambig" in _text(x.get("reason")).casefold()
        or "ambig" in _text(x.get("detail")).casefold()
    ]
    if ambiguous_audit:
        ambiguous_ids = [x.get("source_id") for x in ambiguous_audit]
        missing_evidence.extend(
            f"Ambiguous evidence {x.get('source_id') or 'without ID'}: {_text(x.get('reason')) or _text(x.get('detail'))}."
            for x in ambiguous_audit
        )
        unknown(
            "evidence",
            "ambiguous_source_records",
            f"{len(ambiguous_audit)} ambiguous source record(s) were logged; they are not treated as confirmed evidence.",
            core=False,
            ids=ambiguous_ids,
        )

    parsed: dict[str, list[Any]] = {}
    output_parse_errors: list[str] = []
    for column in JSON_COLUMNS:
        values, error = _json_array(output, column)
        parsed[column] = values
        if error:
            output_parse_errors.append(error)
    if output_parse_errors:
        for error in output_parse_errors:
            issue("output", "json_array_schema", error)
    else:
        verified("output", "json_array_schema", "All five JSON columns parse as arrays of objects.")

    allocations = parsed["allocations_json"]
    metric_rows = parsed["decision_metrics_json"]
    recommendations = parsed["creative_recommendations_json"]
    comparisons = parsed["comparisons_json"]
    refs = parsed["evidence_refs_json"]

    ref_ids: set[str] = set()
    malformed_refs = []
    for ref in refs:
        source_id = _text(ref.get("source_id"))
        detail = _text(ref.get("detail"))
        if not source_id or not detail:
            malformed_refs.append(source_id or "<missing source_id>")
        else:
            ref_ids.add(source_id)
    if malformed_refs:
        issue("evidence", "reference_schema", "Evidence references must provide source_id and detail: " + ", ".join(malformed_refs) + ".")
    else:
        verified("evidence", "reference_schema", f"{len(refs)} evidence references have source IDs and details.", ref_ids)

    grouped_ids = evidence.get("evidence_ids") if isinstance(evidence.get("evidence_ids"), Mapping) else {}
    permitted_ids = _all_evidence_ids(grouped_ids)
    unsupported_refs = sorted(ref_ids - permitted_ids)
    if unsupported_refs:
        issue("evidence", "references_are_case_evidence", "Output cites IDs outside the case's cutoff-filtered evidence: " + ", ".join(unsupported_refs) + ".", unsupported_refs)
    elif refs:
        verified("evidence", "references_are_case_evidence", "Every cited source ID belongs to the case's non-excluded evidence set.", ref_ids)
    else:
        unknown("evidence", "references_are_case_evidence", "No evidence references were provided in the output.", core=True)

    trace_grouped = trace.get("evidence_ids") if isinstance(trace.get("evidence_ids"), Mapping) else {}
    trace_all = set(_ids(trace_grouped.get("all_source_ids")))
    current_all = set(_ids(grouped_ids.get("all_source_ids"))) if isinstance(grouped_ids, Mapping) else set()
    if trace and trace_all != current_all:
        issue("evidence", "trace_evidence_ids_match_sources", "Trace source IDs differ from the evidence engine's current filtered source IDs.", trace_all.symmetric_difference(current_all))
    elif trace:
        verified("evidence", "trace_evidence_ids_match_sources", f"Trace preserves all {len(current_all)} source IDs returned for this case.", current_all)

    required_refs = {case_id}
    if brief_id:
        required_refs.add(str(brief_id))
    missing_required_refs = sorted(required_refs - ref_ids)
    if missing_required_refs:
        issue("evidence", "request_and_brief_cited", "Output omits request/brief evidence references: " + ", ".join(missing_required_refs) + ".", missing_required_refs)
    elif required_refs:
        verified("evidence", "request_and_brief_cited", "Request and available campaign brief are cited.", required_refs)

    metric_calc_failed = False
    recalculated = [
        _metric_projection(p)
        for p in (metrics.get("placements", []) if isinstance(metrics, Mapping) else [])
        if isinstance(p, Mapping) and _text(p.get("ad_id")) in client_ad_ids
    ]
    expected_by_pair = {
        (_text(row.get("ad_variant_id")), _text((row.get("scope") or {}).get("scope_id") if isinstance(row.get("scope"), Mapping) else "")): row
        for row in recalculated
    }
    actual_by_pair: dict[tuple[str, str], Mapping[str, Any]] = {}
    duplicate_metric_pairs = []
    for row in metric_rows:
        scope = row.get("scope") if isinstance(row.get("scope"), Mapping) else {}
        pair = (_text(row.get("ad_variant_id")), _text(scope.get("scope_id")))
        if pair in actual_by_pair:
            duplicate_metric_pairs.append(pair)
        actual_by_pair[pair] = row
    if metrics is None:
        metric_calc_failed = True
        unknown("reasoning", "metric_recalculation", "Metrics could not be recalculated from the retrieved evidence.", core=True)
    elif duplicate_metric_pairs:
        issue("reasoning", "unique_decision_metric_pairs", "Duplicate ad/scope decision metric rows: " + ", ".join(f"{a}@{s}" for a,s in sorted(set(duplicate_metric_pairs))) + ".")
    expected_pairs, actual_pairs = set(expected_by_pair), set(actual_by_pair)
    missing_pairs = sorted(expected_pairs - actual_pairs)
    extra_pairs = sorted(actual_pairs - expected_pairs)
    if missing_pairs:
        issue("reasoning", "decision_metric_coverage", "Output omits evidence-backed client placement metrics: " + ", ".join(f"{a}@{s}" for a,s in missing_pairs) + ".")
    if extra_pairs:
        issue("reasoning", "decision_metric_coverage", "Output includes placement metrics without matching cutoff-filtered client evidence: " + ", ".join(f"{a}@{s}" for a,s in extra_pairs) + ".")
    if not missing_pairs and not extra_pairs and not metric_calc_failed:
        verified("reasoning", "decision_metric_coverage", f"Output contains all {len(expected_pairs)} and only evidence-backed client placement metric rows.")

    metric_mismatches: list[str] = []
    formulas: list[str] = []
    for pair in sorted(expected_pairs & actual_pairs):
        expected, actual = expected_by_pair[pair], actual_by_pair[pair]
        for field_name in METRIC_FIELDS:
            left, right = _field(actual, field_name), _field(expected, field_name)
            if not _same_field(field_name, left, right):
                metric_mismatches.append(f"{pair[0]}@{pair[1]} {field_name}: output={left!r}, recomputed={right!r}")
        expected_placement = next(
            p for p in metrics.get("placements", [])
            if isinstance(p, Mapping) and _text(p.get("ad_id")) == pair[0] and _text(p.get("scope_id")) == pair[1]
        )
        formula_state, formula_detail = _primary_formula_check(request_objective, expected_placement)
        formulas.append(f"{pair[0]}@{pair[1]} primary {formula_state.lower()}: {formula_detail}")
        if formula_state == "ISSUE":
            issue("reasoning", "primary_formula", f"{pair[0]}@{pair[1]}: {formula_detail}", expected_placement.get("source_report_ids", []))
        elif formula_state == "UNKNOWN":
            unknown("reasoning", "primary_formula", f"{pair[0]}@{pair[1]}: {formula_detail}", core=False, ids=expected_placement.get("source_report_ids", []))
        else:
            verified("reasoning", f"primary_formula_{pair[0]}_{pair[1]}", formula_detail, expected_placement.get("source_report_ids", []))
        secondary_state, secondary_detail = _secondary_formula_check(expected_placement)
        formulas.append(f"{pair[0]}@{pair[1]} secondary {secondary_state.lower()}: {secondary_detail}")
        if secondary_state == "ISSUE":
            issue("reasoning", "secondary_formula", f"{pair[0]}@{pair[1]}: {secondary_detail}", expected_placement.get("source_report_ids", []))
        elif secondary_state == "UNKNOWN":
            unknown("reasoning", "secondary_formula", f"{pair[0]}@{pair[1]}: {secondary_detail}", core=False, ids=expected_placement.get("source_report_ids", []))
        else:
            verified("reasoning", f"secondary_formula_{pair[0]}_{pair[1]}", secondary_detail, expected_placement.get("source_report_ids", []))
        # Recheck observed spend and confirmed outcome sums from source components.
        spend = expected_placement.get("spend") if isinstance(expected_placement.get("spend"), Mapping) else {}
        source_deliveries = [
            x for x in evidence.get("deliveries", []) if isinstance(x, Mapping)
            and _text(x.get("ad_id")) == pair[0] and _text(x.get("scope_id")) == pair[1]
        ]
        spend_parts = [_decimal(x.get("spend_usd")) for x in source_deliveries]
        if source_deliveries and all(x is not None for x in spend_parts):
            raw_spend = sum((x for x in spend_parts if x is not None), Decimal(0))
            if not _number_equal(raw_spend, spend.get("value_usd")):
                issue("reasoning", "delivery_spend_sum", f"{pair[0]}@{pair[1]} delivery spend sums to {_money(raw_spend)}, but recomputed spend is {_money(spend.get('value_usd'))}.", [x.get("delivery_id") for x in source_deliveries])
        outcomes = expected_placement.get("qualifying_outcomes") if isinstance(expected_placement.get("qualifying_outcomes"), Mapping) else {}
        components = outcomes.get("component_statuses") if isinstance(outcomes.get("component_statuses"), list) else []
        if outcomes.get("status") == "confirmed" and components and all(x.get("status") == "confirmed" and _decimal(x.get("confirmed_count")) is not None for x in components if isinstance(x, Mapping)):
            count_sum = sum((_decimal(x.get("confirmed_count")) or Decimal(0) for x in components if isinstance(x, Mapping)), Decimal(0))
            if not _number_equal(count_sum, outcomes.get("value")):
                issue("reasoning", "confirmed_outcome_sum", f"{pair[0]}@{pair[1]} confirmed component counts sum to {count_sum}, but the aggregate is {outcomes.get('value')!r}.", [rid for x in components if isinstance(x, Mapping) for rid in _ids(x.get("report_ids"))])
    if metric_mismatches:
        issue("reasoning", "output_metrics_match_recalculation", "Serialized metrics differ from recalculated metrics: " + "; ".join(metric_mismatches[:8]) + (" (additional mismatches omitted)" if len(metric_mismatches) > 8 else "."))
    elif expected_pairs and not metric_calc_failed:
        verified("reasoning", "output_metrics_match_recalculation", "All serialized spend, outcome, primary, and secondary metric fields match the recalculated output at the published two-decimal precision.")
    if not expected_pairs and not allocations:
        if eligible_scope_ids and client_ad_ids:
            unknown("reasoning", "historical_candidate_metrics", "No evidence-backed client placement metrics were available for otherwise eligible scopes and client ads; the suitability of future spend cannot be assessed.", core=True)
        elif scopes and not eligible_scope_ids:
            verified("decision", "no_eligible_scope", "No scope is explicitly eligible; leaving the request budget unallocated is consistent with the supplied eligibility records.", [x.get("scope_id") for x in scopes])

    # Verify that every source component behind displayed metrics is cited.
    needed_metric_refs: set[str] = set()
    for placement in metrics.get("placements", []) if isinstance(metrics, Mapping) else []:
        if not isinstance(placement, Mapping) or _text(placement.get("ad_id")) not in client_ad_ids:
            continue
        needed_metric_refs.update(_ids(placement.get("source_delivery_ids")))
        for part in (placement.get("primary"), placement.get("secondary")):
            if isinstance(part, Mapping):
                needed_metric_refs.update(_ids(part.get("source_report_ids")))
    missing_metric_refs = sorted(needed_metric_refs - ref_ids)
    if missing_metric_refs:
        issue("evidence", "metric_sources_cited", "Metric source delivery/report IDs are not cited: " + ", ".join(missing_metric_refs) + ".", missing_metric_refs)
    elif needed_metric_refs:
        verified("evidence", "metric_sources_cited", f"All {len(needed_metric_refs)} delivery/report IDs behind decision metrics are cited.", needed_metric_refs)
    else:
        unknown("evidence", "metric_sources_cited", "No source delivery/report IDs support the reported metrics.", core=False)

    # Budget, eligibility, ad identity, secondary constraint, and spend caps.
    budget = _decimal(request.get("budget_usd"))
    unallocated = _decimal(output.get("unallocated_budget_usd"))
    allocated_total = Decimal(0)
    allocated_by_scope: dict[str, Decimal] = defaultdict(Decimal)
    allocated_by_ad: dict[str, Decimal] = defaultdict(Decimal)
    allocated_by_pair: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
    allocation_pairs: set[tuple[str, str]] = set()
    allocation_errors = []
    for allocation in allocations:
        ad_id = _text(allocation.get("ad_variant_id"))
        scope = allocation.get("scope") if isinstance(allocation.get("scope"), Mapping) else {}
        scope_id = _text(scope.get("scope_id"))
        amount = _decimal(allocation.get("allocation_usd"))
        pair = (ad_id, scope_id)
        if not ad_id or not scope_id or amount is None:
            allocation_errors.append(f"Malformed allocation {allocation!r}.")
            continue
        if amount <= 0:
            issue("decision", "positive_allocation", f"Allocation {ad_id}@{scope_id} has non-positive amount {_money(amount)}.")
        if pair in allocation_pairs:
            issue("decision", "no_duplicate_allocation_pairs", f"Duplicate allocation for {ad_id}@{scope_id}.")
        allocation_pairs.add(pair)
        allocated_total += amount
        allocated_by_scope[scope_id] += amount
        allocated_by_ad[ad_id] += amount
        allocated_by_pair[pair] += amount
        ad = ad_by_id.get(ad_id)
        if ad is None or ad_id not in client_ad_ids:
            issue("decision", "client_campaign_ad", f"Allocated ad {ad_id!r} is missing from the client campaign catalog or belongs to another source/campaign.", [ad_id])
        else:
            verified("decision", f"client_ad_{ad_id}", f"Allocated ad {ad_id} belongs to the requested campaign and is marked ad_source='campaign'.", [ad_id])
        scope_record = scope_ids.get(scope_id)
        if scope_record is None:
            issue("decision", "scope_belongs_to_case", f"Allocated scope {scope_id!r} is not in the case's scope records.", [scope_id])
        elif scope_id not in eligible_scope_ids:
            issue("decision", "scope_eligible", f"Allocated scope {scope_id} is not explicitly eligible.", [scope_id])
        else:
            verified("decision", f"scope_eligible_{scope_id}", f"Allocated scope {scope_id} is explicitly eligible.", [scope_id])
        metric = actual_by_pair.get(pair)
        if metric is None:
            issue("decision", "allocation_has_decision_metric", f"Allocation {ad_id}@{scope_id} has no matching decision metric.", [ad_id, scope_id])
        else:
            primary = metric.get("primary") if isinstance(metric.get("primary"), Mapping) else {}
            secondary = metric.get("secondary") if isinstance(metric.get("secondary"), Mapping) else {}
            if _text(primary.get("name")) != request_objective:
                issue("decision", "objective_alignment", f"Funded {ad_id}@{scope_id} reports primary metric {primary.get('name')!r}, not request objective {request_objective!r}.")
            elif primary.get("status") != "confirmed" or primary.get("value") is None:
                issue("decision", "funded_primary_supported", f"Funded {ad_id}@{scope_id} has primary status {primary.get('status')!r} and value {primary.get('value')!r}; pending/unavailable is not treated as zero.")
            else:
                verified("decision", f"funded_primary_{ad_id}_{scope_id}", f"Funded placement has confirmed {request_objective}={primary.get('value')}.", [ad_id, scope_id])
            if request.get("secondary_metric"):
                if secondary.get("meets_limit") is False:
                    issue("decision", "funded_secondary_limit", f"Funded {ad_id}@{scope_id} definitively fails the secondary limit.")
                elif secondary.get("meets_limit") is None:
                    unknown("decision", "funded_secondary_limit", f"Funded {ad_id}@{scope_id} has unknown secondary status; unknown is not counted as a pass.", core=True)
                else:
                    verified("decision", f"funded_secondary_{ad_id}_{scope_id}", f"Funded placement meets the request secondary constraint ({secondary.get('name')} {secondary.get('operator')} {secondary.get('limit')}).")

    if allocation_errors:
        for detail in allocation_errors:
            issue("decision", "allocation_schema", detail)
    if budget is None or unallocated is None:
        unknown("decision", "budget_reconciliation", "Request budget or output unallocated amount is missing/invalid.", core=True)
    elif budget < 0 or unallocated < 0 or allocated_total + unallocated != budget:
        issue("decision", "budget_reconciliation", f"Allocated {_money(allocated_total)} plus unallocated {_money(unallocated)} does not reconcile to requested {_money(budget)}.")
    else:
        verified("decision", "budget_reconciliation", f"Allocated {_money(allocated_total)} + unallocated {_money(unallocated)} = requested {_money(budget)}.")
    if budget is not None and allocated_total > budget:
        issue("decision", "budget_not_exceeded", f"Allocated {_money(allocated_total)} exceeds request budget {_money(budget)}.")

    for scope_id, amount in sorted(allocated_by_scope.items()):
        scope_record = scope_ids.get(scope_id, {})
        cap = _decimal(scope_record.get("max_spend_usd"))
        if cap is not None and amount > cap:
            issue("decision", "scope_spend_cap", f"New allocations in {scope_id} total {_money(amount)}, above max_spend_usd {_money(cap)}.", [scope_id])
        elif cap is not None:
            verified("decision", f"scope_cap_{scope_id}", f"New allocations in {scope_id} total {_money(amount)} within scope max_spend_usd {_money(cap)}.", [scope_id])
        else:
            unknown("decision", f"scope_cap_{scope_id}", f"Scope {scope_id} has no usable max_spend_usd value; no dollar cap was invented.", core=False, ids=[scope_id])

    limit_rows = [x for x in evidence.get("ad_limits", []) if isinstance(x, Mapping)]
    as_of_date = _date(as_of)
    for limit in limit_rows:
        if _text(limit.get("current_status")).casefold() == "superseded":
            continue
        limit_id = _text(limit.get("limit_id"))
        limit_scope = _text(limit.get("scope_id")) or None
        limit_ad = _text(limit.get("ad_id")) or None
        matching = [
            item for item in allocations
            if (limit_scope is None or _text((item.get("scope") or {}).get("scope_id") if isinstance(item.get("scope"), Mapping) else None) == limit_scope)
            and (limit_ad is None or _text(item.get("ad_variant_id")) == limit_ad)
        ]
        if not matching:
            continue
        reported, effective = _date(limit.get("reported_on")), _date(limit.get("effective_on"))
        if reported is None or effective is None or as_of_date is None:
            unknown("decision", f"ad_limit_dates_{limit_id}", f"Applicable ad limit {limit_id} has an invalid date; cutoff applicability cannot be independently confirmed.", core=True, ids=[limit_id])
        elif reported > as_of_date or effective > as_of_date:
            issue("decision", "ad_limit_cutoff", f"Allocation uses ad limit {limit_id} reported/effective after as_of.", [limit_id])
        elif _text(limit.get("current_status")).casefold() == "ambiguous":
            issue("decision", "ad_limit_unambiguous", f"Allocation uses ambiguous ad limit {limit_id}.", [limit_id])
        else:
            verified("decision", f"ad_limit_cutoff_{limit_id}", f"Applicable ad limit {limit_id} is reported and effective by as_of.", [limit_id])
        cap = _decimal(limit.get("max_spend_usd"))
        matching_total = sum((_decimal(item.get("allocation_usd")) or Decimal(0) for item in matching), Decimal(0))
        if cap is not None and matching_total > cap:
            issue("decision", "ad_limit_spend_cap", f"Allocations covered by {limit_id} total {_money(matching_total)}, above max_spend_usd {_money(cap)}.", [limit_id])
        elif cap is not None:
            verified("decision", f"ad_limit_cap_{limit_id}", f"Allocations covered by {limit_id} total {_money(matching_total)} within max_spend_usd {_money(cap)}.", [limit_id])
        capacity = _decimal(limit.get("remaining_capacity"))
        if capacity is not None and capacity <= 0:
            issue("decision", "remaining_capacity", f"Allocation uses limit {limit_id} with remaining_capacity={capacity}; zero/negative capacity cannot support spend.", [limit_id])
        elif capacity is not None:
            qualitative.append(f"Limit {limit_id} reports positive remaining_capacity={capacity}. It is retained as capacity evidence but not converted to USD because no price-per-unit conversion is specified.")

    # Compare citations for creative and completed/proposed comparisons.
    for recommendation in recommendations:
        ad_id = recommendation.get("ad_variant_id")
        if ad_id is not None and _text(ad_id) not in client_ad_ids:
            issue("creative", "creative_client_ad", f"Creative recommendation references non-client or unknown ad {ad_id!r}.", [ad_id])
        elif ad_id is not None and _text(ad_id) not in ref_ids:
            issue("creative", "creative_ad_citation", f"Creative recommendation for {ad_id} has no citation to its ad record.", [ad_id])
        if not _text(recommendation.get("element")) or not _text(recommendation.get("proposed_change")):
            issue("creative", "creative_recommendation_schema", "Creative recommendation lacks element or proposed_change.")
        ad = ad_by_id.get(_text(ad_id), {}) if ad_id is not None else {}
        media_paths = [x.strip() for x in _text(ad.get("media_path")).splitlines() if x.strip()]
        copy = _text(ad.get("ad_copy"))
        cta = _text(ad.get("cta"))
        qualitative.append(
            f"Creative recommendation for {ad_id or 'new idea'} ({_text(recommendation.get('element'))}): source ad copy={copy[:180]!r}; CTA={cta or 'unavailable'!r}; linked media paths={media_paths or ['none']}. Relevance of the proposed change and visual meaning are qualitative and not asserted by this evaluator."
        )
        unverifiable.append(f"Creative recommendation semantics for {ad_id or 'new idea'} require human review; only ad identity, catalog text/CTA, and citations are checked.")

    ab_rows = [x for x in evidence.get("ab_tests", []) if isinstance(x, Mapping)]
    ab_by_comparison: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in ab_rows:
        if row.get("comparison_id") is not None:
            ab_by_comparison[str(row["comparison_id"])].append(row)
    for comparison in comparisons:
        status = _text(comparison.get("status")).casefold()
        comparison_id = _text(comparison.get("comparison_id")) or None
        arms = _ids(comparison.get("arms"))
        if status == "analyzed":
            source_arms = ab_by_comparison.get(str(comparison_id), [])
            source_arm_ids = {_text(x.get("arm_id")) for x in source_arms}
            if comparison_id is None or not source_arms:
                issue("comparisons", "comparison_source_exists", f"Analyzed comparison {comparison_id!r} has no matching available source record.")
            elif not set(arms).issubset(source_arm_ids):
                issue("comparisons", "comparison_arms_exist", f"Analyzed comparison {comparison_id} names arms outside the source record set.", [comparison_id, *arms])
            else:
                verified("comparisons", f"comparison_source_{comparison_id}", f"Analyzed comparison {comparison_id} and its arms are present in cutoff-filtered A/B evidence.", [comparison_id, *arms])
            for source in [comparison_id, *arms]:
                if source and source not in ref_ids:
                    issue("comparisons", "comparison_citations", f"Comparison source {source} is missing from evidence_refs_json.", [source])
            methods = sorted({_text(x.get("assignment_method")) for x in source_arms if _text(x.get("assignment_method"))})
            fixed = sorted({_text(x.get("held_fixed")) for x in source_arms if _text(x.get("held_fixed"))})
            changed = sorted({_text(x.get("changed_element")) for x in source_arms if _text(x.get("changed_element"))})
            qualitative.append(f"Comparison {comparison_id}: recorded assignment method(s)={methods or ['not recorded']}; changed element(s)={changed or ['not recorded']}; held-fixed condition(s)={fixed or ['not recorded']}. The evaluator checks record links and does not infer causation or statistical significance.")
            finding = _text(comparison.get("finding"))
            if re.search(r"\b(caus(?:e|es|ed|ing)|proved?|led to|resulted in)\b", finding, re.IGNORECASE):
                if not methods or any(not re.search(r"random", method, re.IGNORECASE) or re.search(r"non.?random|not random|not randomized", method, re.IGNORECASE) for method in methods):
                    issue("comparisons", "causal_claim_support", f"Comparison {comparison_id} uses causal wording without source records establishing randomized assignment.", [comparison_id])
                else:
                    unverifiable.append(f"Causal wording in comparison {comparison_id} still requires a human check of assignment quality, sample size, and measurement completeness.")
        elif status == "proposed":
            varied = comparison.get("varied") if isinstance(comparison.get("varied"), list) else []
            held = comparison.get("held_fixed") if isinstance(comparison.get("held_fixed"), list) else []
            if comparison_id is not None or len(arms) < 2 or not varied or not held or not _text(comparison.get("decision_rule")):
                issue("comparisons", "proposed_test_schema", "Proposed test must have null comparison_id, at least two arms, varied and held_fixed lists, and a decision_rule.")
            else:
                verified("comparisons", "proposed_test_schema", "Proposed test has both arms, a changed element, held-fixed conditions, and a decision rule.")
            cost_fields = {
                "estimated_cost_usd": comparison.get("estimated_cost_usd"),
                "available_for_test_usd": comparison.get("available_for_test_usd"),
                "fits_budget": comparison.get("fits_budget"),
            }
            deadline_field = comparison.get("fits_deadline")
            cost_status = "provided" if all(value is not None for value in cost_fields.values()) else "unavailable/not reported"
            deadline_status = "provided" if deadline_field is not None else "unavailable/not reported"
            qualitative.append(f"Proposed test design is checked for required fields only; feasibility and learning value require human review. Test cost/budget fit: {cost_status}; result-deadline fit: {deadline_status}.")
            unverifiable.append("Proposed test feasibility/learning value was not machine-scored.")
        else:
            issue("comparisons", "comparison_status", f"Unknown comparison status {status!r}.")
    if not comparisons:
        qualitative.append("No completed comparison or proposed test is present in this row; no test finding was inferred.")

    for recommendation in recommendations:
        reference = _text(recommendation.get("reference"))
        if reference:
            ad_id = _text(recommendation.get("ad_variant_id"))
            ad = ad_by_id.get(ad_id, {})
            if not _text(ad.get("media_path")) and reference:
                unverifiable.append(f"Creative reference {reference!r} for {ad_id or 'new idea'} has no linked catalog media path; the reference was not interpreted as observed media content.")

    # Missing/pending reports may inform an undelivered candidate, but never a funded result.
    if not outcome_rows:
        missing_evidence.append("No outcome reports are available in the cutoff-filtered evidence object.")
    if request.get("secondary_metric") and not secondary_rows:
        missing_evidence.append("No secondary reports are available in the cutoff-filtered evidence object.")
    if missing_evidence:
        # Keep stable output while limiting duplicate sentences.
        missing_evidence = list(dict.fromkeys(missing_evidence))

    hard_issues = any(item["state"] == "ISSUE" for item in checks)
    if hard_issues:
        verdict = "ISSUE_FOUND"
    elif core_unknown:
        verdict = "INSUFFICIENT_EVIDENCE"
    elif unverifiable or any(item["state"] == "UNKNOWN" for item in checks):
        verdict = "PARTIALLY_SUPPORTED"
    else:
        verdict = "SUPPORTED"

    # Compact source inventory retains record IDs for review and citation.
    evidence_ids = evidence.get("evidence_ids") if isinstance(evidence.get("evidence_ids"), Mapping) else {}
    record_inventory = {
        key: _ids(evidence_ids.get(key))
        for key in (
            "scope_ids", "ad_ids", "delivery_ids", "outcome_report_ids",
            "secondary_report_ids", "ad_limit_ids", "comparison_ids", "arm_ids",
            "video_segment_report_ids", "excluded_record_ids",
        )
    }
    audit_reasons = dict(sorted(exclusion_counts.items()))
    scope_details = []
    for scope in sorted(scopes, key=lambda row: _text(row.get("scope_id"))):
        scope_id = _text(scope.get("scope_id"))
        eligibility = "eligible" if scope_id in eligible_scope_ids else "ineligible" if scope_id in ineligible_scope_ids else "unknown"
        scope_details.append({
            "scope_id": scope_id,
            "eligibility": eligibility,
            "country": scope.get("country"),
            "region": scope.get("region"),
            "audience": scope.get("audience"),
            "platform": scope.get("platform"),
            "channel": scope.get("channel"),
            "max_spend_usd": scope.get("max_spend_usd"),
        })
    limit_details = [
        {
            "limit_id": row.get("limit_id"),
            "ad_id": row.get("ad_id"),
            "scope_id": row.get("scope_id"),
            "max_spend_usd": row.get("max_spend_usd"),
            "remaining_capacity": row.get("remaining_capacity"),
            "reported_on": row.get("reported_on"),
            "effective_on": row.get("effective_on"),
            "current_status": row.get("current_status"),
        }
        for row in limit_rows
    ]
    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "as_of": as_of,
        "objective": request_objective,
        "verdict": verdict,
        "checks": checks,
        "reasons": list(dict.fromkeys(reasons)),
        "missing_evidence": missing_evidence,
        "qualitative_observations": list(dict.fromkeys(qualitative)),
        "unverifiable_claims": list(dict.fromkeys(unverifiable)),
        "record_inventory": record_inventory,
        "scope_details": scope_details,
        "limit_details": limit_details,
        "client_ad_ids": sorted(client_ad_ids),
        "other_catalog_ad_ids": sorted(set(ad_by_id) - client_ad_ids),
        "outcome_status_counts": dict(sorted(Counter(_text(row.get("status")) or "unknown" for row in outcome_rows).items())),
        "secondary_status_counts": dict(sorted(Counter(_text(row.get("status")) or "unknown" for row in secondary_rows).items())),
        "campaign_brief_source_id": brief_id,
        "brief_primary_definition": brief_primary,
        "brief_qualifying_outcome": brief_outcome,
        "eligible_scope_ids": sorted(eligible_scope_ids),
        "ineligible_scope_ids": sorted(ineligible_scope_ids),
        "unknown_scope_ids": sorted(_text(x.get("scope_id")) for x in unknown_scopes if _text(x.get("scope_id"))),
        "audit_exclusion_counts": audit_reasons,
        "evidence_references": refs,
        "metrics": metric_rows,
        "allocations": allocations,
        "recommendations": recommendations,
        "comparisons": comparisons,
        "rationale": _text(output.get("rationale")),
        "budget_usd": request.get("budget_usd"),
        "allocated_usd": str(allocated_total.quantize(_CENT, rounding=ROUND_HALF_UP)),
        "unallocated_budget_usd": output.get("unallocated_budget_usd"),
        "scope_names": {
            _text(x.get("scope_id")): {
                "country": x.get("country"), "region": x.get("region"),
                "channel": x.get("channel"), "platform": x.get("platform"),
                "eligible": x.get("eligible"), "max_spend_usd": x.get("max_spend_usd"),
            }
            for x in scopes if _text(x.get("scope_id"))
        },
        "ad_names": {
            ad_id: {"brand": ad.get("brand"), "ad_copy": ad.get("ad_copy"), "cta": ad.get("cta"), "media_path": ad.get("media_path")}
            for ad_id, ad in ad_by_id.items()
        },
        "formula_checks": formulas,
        "metric_mismatch_count": len(metric_mismatches),
        "trace_status": _text(trace.get("status")) or "missing",
        "audit_record_count": len(audit),
    }


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise EvaluationInputError(f"CSV has no header: {path}")
            return list(reader.fieldnames), [dict(row) for row in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise EvaluationInputError(f"Could not read CSV {path}: {exc}") from exc


def read_trace_rows(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"Trace line {line_number} is invalid JSON: {exc}")
                    continue
                if not isinstance(value, dict):
                    errors.append(f"Trace line {line_number} is not a JSON object.")
                    continue
                rows.append(value)
    except (OSError, UnicodeError) as exc:
        raise EvaluationInputError(f"Could not read trace {path}: {exc}") from exc
    return rows, errors


def evaluate_repository(
    *,
    repo_root: Path = REPO_ROOT,
    csv_path: Path | None = None,
    trace_path: Path,
) -> dict[str, Any]:
    """Evaluate each scored request once; return a deterministic report model."""
    repo_root = Path(repo_root).resolve()
    csv_path = Path(csv_path).resolve() if csv_path else repo_root / "output.csv"
    trace_path = Path(trace_path).resolve()
    headers, output_records = read_csv_rows(csv_path)
    trace_records, trace_errors = read_trace_rows(trace_path)
    global_issues: list[str] = []
    if tuple(headers) != OUTPUT_COLUMNS:
        global_issues.append(f"output.csv header is {headers!r}; expected {list(OUTPUT_COLUMNS)!r} in that order.")
    for error in trace_errors:
        global_issues.append(error)

    output_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in output_records:
        output_by_case[_text(row.get("case_id"))].append(row)
    trace_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trace in trace_records:
        if _text(trace.get("request_source")) == "scored":
            trace_by_case[_text(trace.get("case_id"))].append(trace)
    unknown_output_ids = sorted(set(output_by_case) - {""})

    verdicts: list[dict[str, Any]] = []
    with CampaignDataAccess(repo_root=repo_root) as data:
        evidence_engine = EvidenceEngine(data_access=data)
        metrics_engine = MetricsEngine(evidence_engine=evidence_engine)
        scored_requests = list(data.iter_requests(sample=False))
        request_ids = [_text(row.get("case_id")) for row in scored_requests]
        if len(request_ids) != len(set(request_ids)):
            raise EvaluationInputError("Scored request file contains duplicate case IDs; refusing ambiguous evaluation.")
        extra_output_ids = sorted(set(unknown_output_ids) - set(request_ids))
        missing_csv_ids = sorted(set(request_ids) - set(output_by_case))
        if extra_output_ids:
            global_issues.append("output.csv contains non-scored case IDs: " + ", ".join(extra_output_ids[:20]) + (" (more omitted)" if len(extra_output_ids) > 20 else "."))
        for request in scored_requests:
            case_id = _text(request.get("case_id"))
            try:
                evidence = evidence_engine.get_case_evidence(case_id, sample=False)
                metrics = metrics_engine.calculate(evidence) if evidence is not None else None
                verdict = evaluate_case(
                    request,
                    output_by_case.get(case_id, []),
                    trace_by_case.get(case_id, []),
                    evidence,
                    metrics,
                    global_input_issues=global_issues,
                )
            except Exception as exc:  # Preserve a per-request result if one source record is malformed.
                verdict = evaluate_case(
                    request,
                    output_by_case.get(case_id, []),
                    trace_by_case.get(case_id, []),
                    None,
                    None,
                    global_input_issues=[*global_issues, f"Case evaluator exception: {type(exc).__name__}: {exc}"],
                )
            verdicts.append(verdict)

    if len(verdicts) != len(set(v["case_id"] for v in verdicts)):
        raise EvaluationInputError("Evaluator produced duplicate case verdicts.")
    if set(v["case_id"] for v in verdicts) != set(request_ids):
        raise EvaluationInputError("Evaluator coverage does not equal the scored request case_id set.")
    distribution = Counter(v["verdict"] for v in verdicts)
    return {
        "repo_root": str(repo_root),
        "csv_path": str(csv_path),
        "trace_path": str(trace_path),
        "scored_request_count": len(scored_requests),
        "output_row_count": len(output_records),
        "trace_row_count": len(trace_records),
        "missing_csv_case_ids": missing_csv_ids,
        "extra_output_case_ids": extra_output_ids,
        "verdict_distribution": {label: distribution.get(label, 0) for label in VERDICT_LABELS},
        "verdicts": verdicts,
    }


def _md(value: Any) -> str:
    return _text(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _ids_text(values: Any) -> str:
    ids = _ids(values)
    return ", ".join(f"`{_md(value)}`" for value in ids) if ids else "none recorded"


def render_report(result: Mapping[str, Any]) -> str:
    """Render a stable Markdown report; no run timestamp or numeric score."""
    counts = result.get("verdict_distribution", {})
    lines = [
        "# Participant-Run Evaluation (Not an Official HackerRank Score)",
        "",
        "## Scope and method",
        "",
        "This is a transparent participant-run audit, not an official HackerRank score. It assigns descriptive verdict labels and no numeric score. It evaluates every scored request once against the published output contract, request fields, campaign briefs, cutoff-filtered source records, output.csv, and the matching scored JSONL trace.",
        "",
        "Evidence availability is retrieved through the existing read-only CampaignDataAccess and cutoff-aware EvidenceEngine. Metrics are recalculated through the existing deterministic MetricsEngine, their serialized output fields are compared at two-decimal output precision, and primary/secondary arithmetic is checked from the metric components. Because evidence filtering and metric calculation reuse the solution engines, shared engine bugs are possible; these checks are not an independent HackerRank evaluator.",
        "",
        "Rule-based checks cover case coverage, JSON/output structure, case/campaign/cutoff identity, trace stages and evidence IDs, cited source IDs, metric values/statuses, arithmetic, ad/campaign identity, scope eligibility, request budget reconciliation, applicable spend caps, and the request's secondary threshold. Cap comparisons use the limits as represented by the evidence engine: positive remaining_capacity is not converted to dollars because no price-per-unit rule is published. Values are rounded only to the output's published two decimal places; this is serialization tolerance, not a performance threshold.",
        "",
        "Qualitative observations identify creative copy/CTA/media context and A/B assignment/change/held-fixed records. This evaluator does not use a vision model, judge creative effectiveness, validate statistical power, or infer causation. Such claims are marked for human review. Pending and unavailable values remain distinct from confirmed zero. No numeric score, undocumented metric threshold, forecast, or causal claim is created.",
        "",
        "## Participant-run verdict labels",
        "",
        "- **SUPPORTED** — all applicable deterministic checks pass, the funded decision has confirmed primary evidence and a passing secondary constraint where required, and no material unresolved evidence gap is identified. This does not certify creative semantics or statistical significance.",
        "- **PARTIALLY_SUPPORTED** — no deterministic rule issue was found, but one or more material qualitative claims, comparison interpretations, or non-critical evidence details remain unverified.",
        "- **INSUFFICIENT_EVIDENCE** — no deterministic rule issue was found, but missing, pending, unavailable, or incomplete core evidence prevents a complete assessment of the decision.",
        "- **ISSUE_FOUND** — a reproducible contradiction or published-rule violation was detected, such as a malformed/missing row, unsupported citation, future evidence reference, metric mismatch, ineligible/peer allocation, budget/cap violation, or failed/unknown secondary constraint on a funded placement.",
        "",
        "When multiple conditions apply, the displayed label follows this precedence: ISSUE_FOUND, then INSUFFICIENT_EVIDENCE, then PARTIALLY_SUPPORTED, then SUPPORTED. These are participant-defined reporting categories, not official challenge thresholds.",
        "",
        "## Run inputs and coverage",
        "",
        f"- Scored requests: {result.get('scored_request_count', 0)}; output CSV rows: {result.get('output_row_count', 0)}; scored trace records: {result.get('trace_row_count', 0)}.",
        f"- CSV input: `{_md(Path(str(result.get('csv_path', 'output.csv'))).name)}`.",
        f"- Trace input: `{_md(Path(str(result.get('trace_path', 'trace.jsonl'))).name)}`.",
        f"- Missing output case IDs: {_ids_text(result.get('missing_csv_case_ids', []))}.",
        f"- Extra output case IDs: {_ids_text(result.get('extra_output_case_ids', []))}.",
        "",
        "## Verdict distribution",
        "",
        "| Participant-run verdict | Cases |",
        "| --- | ---: |",
    ]
    for label in VERDICT_LABELS:
        lines.append(f"| `{label}` | {counts.get(label, 0)} |")
    lines.extend(["", "## Case-by-case findings", ""])

    for item in result.get("verdicts", []):
        case_id = _md(item.get("case_id"))
        inventory = item.get("record_inventory", {})
        lines.extend(
            [
                f"### {case_id} — `{item.get('verdict')}`",
                "",
                f"**Request:** campaign `{_md(item.get('campaign_id'))}`; `as_of={_md(item.get('as_of'))}`; objective `{_md(item.get('objective'))}`; requested budget {_money(item.get('budget_usd'))}.",
                "",
                "**Evidence — verified facts**",
                "",
                f"- Campaign brief: `{_md(item.get('campaign_brief_source_id') or 'unavailable')}`; brief primary definition: {_md(item.get('brief_primary_definition') or 'not explicitly labeled')}; qualifying outcome: {_md(item.get('brief_qualifying_outcome') or 'not explicitly labeled')}.",
                f"- Scope eligibility: eligible {_ids_text(item.get('eligible_scope_ids'))}; ineligible {_ids_text(item.get('ineligible_scope_ids'))}; unknown {_ids_text(item.get('unknown_scope_ids'))}.",
                f"- Client campaign ads: {_ids_text(item.get('client_ad_ids'))}; peer/other catalog ads (not recommended): {_ids_text(item.get('other_catalog_ad_ids'))}.",
                "- Scope details:",
            ]
        )
        if item.get("scope_details"):
            for scope in item["scope_details"]:
                lines.append(
                    f"  - `{_md(scope.get('scope_id'))}` eligibility={_md(scope.get('eligibility'))}; {_md(scope.get('country'))}/{_md(scope.get('region'))}; channel/platform={_md(scope.get('channel'))}/{_md(scope.get('platform'))}; audience={_md(str(scope.get('audience') or 'unavailable')[:180])}; max_spend_usd={_md(scope.get('max_spend_usd') if scope.get('max_spend_usd') is not None else 'unavailable')}."
                )
        else:
            lines.append("  - no scope records")
        lines.extend(
            [
                f"- Scope records: {_ids_text(inventory.get('scope_ids'))}; deliveries: {_ids_text(inventory.get('delivery_ids'))}.",
                f"- Outcome reports: {_ids_text(inventory.get('outcome_report_ids'))}; secondary reports: {_ids_text(inventory.get('secondary_report_ids'))}.",
                f"- Outcome report statuses: `{_md(json.dumps(item.get('outcome_status_counts', {}), sort_keys=True))}`; secondary report statuses: `{_md(json.dumps(item.get('secondary_status_counts', {}), sort_keys=True))}`.",
                f"- Limits: {_ids_text(inventory.get('ad_limit_ids'))}; comparison/arm IDs: {_ids_text(inventory.get('comparison_ids'))} / {_ids_text(inventory.get('arm_ids'))}; video segment reports: {_ids_text(inventory.get('video_segment_report_ids'))}.",
                "- Applicable limit records:",
            ]
        )
        if item.get("limit_details"):
            for limit in item["limit_details"]:
                lines.append(
                    f"  - `{_md(limit.get('limit_id'))}` ad/scope=`{_md(limit.get('ad_id') or '*')}`/`{_md(limit.get('scope_id') or '*')}`; cap={_md(limit.get('max_spend_usd') if limit.get('max_spend_usd') is not None else 'unavailable')}; remaining_capacity={_md(limit.get('remaining_capacity') if limit.get('remaining_capacity') is not None else 'unavailable')}; reported/effective={_md(limit.get('reported_on'))}/{_md(limit.get('effective_on'))}; status={_md(limit.get('current_status') or 'not labeled')}."
                )
        else:
            lines.append("  - none")
        lines.extend(
            [
                f"- Audit-excluded/withheld record IDs (a selected pending-settlement report may also appear here): {_ids_text(inventory.get('excluded_record_ids'))}; exclusion reasons: `{_md(json.dumps(item.get('audit_exclusion_counts', {}), sort_keys=True))}`.",
                "- Output evidence references:",
            ]
        )
        refs = item.get("evidence_references", [])
        if refs:
            for ref in refs:
                lines.append(f"  - `{_md(ref.get('source_id'))}` — {_md(ref.get('detail'))}")
        else:
            lines.append("  - none")
        for check in item.get("checks", []):
            if check.get("area") == "evidence":
                lines.append(f"- Evidence check `{check.get('state')}` {_md(check.get('name'))}: {_md(check.get('detail'))}")
        lines.extend(["", "**Reasoning — rule-based checks**", ""])
        formula_lines = item.get("formula_checks", [])
        if formula_lines:
            for detail in formula_lines:
                lines.append(f"- {_md(detail)}")
        elif item.get("metric_mismatch_count") == 0:
            lines.append("- No evidence-backed placement metrics were available to recalculate.")
        if item.get("metrics"):
            lines.append("- Decision metric rows:")
            for detail in _metric_details(item["metrics"]):
                lines.append(f"  - {_md(detail)}")
        lines.append(f"- Metric field mismatches: {item.get('metric_mismatch_count', 0)}.")
        for check in item.get("checks", []):
            if check.get("area") in {"reasoning", "output", "creative", "comparisons"}:
                lines.append(f"- Reasoning check `{check.get('state')}` {_md(check.get('name'))}: {_md(check.get('detail'))}")
        if item.get("recommendations"):
            lines.append("- Creative recommendations linked to catalog evidence:")
            for rec in item["recommendations"]:
                ad_id = _text(rec.get("ad_variant_id"))
                ad = item.get("ad_names", {}).get(ad_id, {}) if ad_id else {}
                paths = [x.strip() for x in _text(ad.get("media_path")).splitlines() if x.strip()]
                lines.append(
                    f"  - ad `{_md(ad_id or 'new idea')}`; element `{_md(rec.get('element'))}`; proposed change: {_md(rec.get('proposed_change'))}; source copy: {_md(ad.get('ad_copy') or 'unavailable')}; CTA: {_md(ad.get('cta') or 'unavailable')}; media paths: {_md(', '.join(paths) or 'none')}."
                )
        else:
            lines.append("- Creative recommendations: none; no creative claim was inferred.")
        if item.get("comparisons"):
            for comp in item["comparisons"]:
                lines.append(f"- Comparison `{_md(comp.get('comparison_id') or 'proposed')}`: status `{_md(comp.get('status'))}`; arms {_ids_text(comp.get('arms'))}; varied {_ids_text(comp.get('varied'))}; held fixed {_ids_text(comp.get('held_fixed'))}.")
        else:
            lines.append("- Comparisons/test proposals: none in the output row.")
        for detail in item.get("qualitative_observations", []):
            lines.append(f"- Qualitative observation: {_md(detail)}")
        for claim in item.get("unverifiable_claims", []):
            lines.append(f"- Unverifiable claim / human review: {_md(claim)}")
        for detail in item.get("missing_evidence", []):
            lines.append(f"- Missing/pending/unavailable evidence: {_md(detail)}")
        lines.extend(["", "**Decision — rule-based checks**", ""])
        lines.append(f"- Allocated {_money(item.get('allocated_usd'))}; unallocated {_money(item.get('unallocated_budget_usd'))}; request budget {_money(item.get('budget_usd'))}.")
        if item.get("allocations"):
            lines.append("- Funded placements:")
            for allocation in item["allocations"]:
                scope = allocation.get("scope") if isinstance(allocation.get("scope"), Mapping) else {}
                scope_id = _text(scope.get("scope_id"))
                scope_meta = item.get("scope_names", {}).get(scope_id, {})
                ad_id = _text(allocation.get("ad_variant_id"))
                lines.append(
                    f"  - ad `{_md(ad_id)}` / scope `{_md(scope_id)}` ({_md(scope_meta.get('country'))}, {_md(scope_meta.get('region'))}, {_md(scope_meta.get('channel'))}): {_money(allocation.get('allocation_usd'))}."
                )
        else:
            lines.append("- No placements were funded.")
        decision_checks = [c for c in item.get("checks", []) if c.get("area") == "decision"]
        for check in decision_checks:
            lines.append(f"- `{check.get('state')}` {_md(check.get('name'))}: {_md(check.get('detail'))}")
        if item.get("rationale"):
            lines.append(f"- Agent rationale (quoted): “{_md(item.get('rationale'))}”")
        verdict_reasons = item.get("reasons", [])
        if verdict_reasons:
            lines.extend(["", "**Verdict reason:** " + _md("; ".join(verdict_reasons[:3])) + (" Additional findings are listed above." if len(verdict_reasons) > 3 else "")])
        else:
            lines.extend(["", "**Verdict reason:** No deterministic issue was found in the applicable rule checks."])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def default_trace_path(repo_root: Path = REPO_ROOT) -> Path:
    """Read the trace belonging to the reported scored run from usage_report.md."""
    root = Path(repo_root)
    report_candidates = (
        root / "code" / "evaluation" / "usage_report.md",
        root / "evaluation" / "usage_report.md",
    )
    report_path = next((candidate for candidate in report_candidates if candidate.is_file()), None)
    if report_path is None:
        raise EvaluationInputError("Could not find usage_report.md under code/evaluation/ or evaluation/.")
    try:
        usage_report = report_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise EvaluationInputError(f"Could not read usage report {report_path}: {exc}") from exc
    match = re.search(r"agent_traces/(scored-[^`\s]+\.jsonl)", usage_report)
    if not match:
        raise EvaluationInputError(
            "usage_report.md does not identify a scored agent trace; pass --trace explicitly."
        )
    trace_candidates = (
        root / "code" / "evaluation" / "agent_traces" / match.group(1),
        root / "evaluation" / "agent_traces" / match.group(1),
    )
    trace_path = next((candidate for candidate in trace_candidates if candidate.is_file()), None)
    if trace_path is None:
        raise EvaluationInputError(f"The scored trace named in usage_report.md is missing under the source or packaged evaluation path: {match.group(1)}")
    return trace_path


def default_report_path(repo_root: Path = REPO_ROOT) -> Path:
    """Use the source-tree report path or the flat code.zip evaluation path."""
    root = Path(repo_root)
    source_path = root / "code" / "evaluation" / "evaluation.md"
    source_tree = (
        root / "code" / "evaluation" / "usage_report.md"
    ).is_file() or (root / "code" / "evaluation" / "agent_traces").is_dir()
    return source_path if source_tree else root / "evaluation" / "evaluation.md"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run transparent participant-level checks over a scored campaign output and trace.")
    parser.add_argument("--csv", default=str(REPO_ROOT / "output.csv"), help="Scored output CSV; default is repository-root output.csv.")
    parser.add_argument("--trace", help="Scored per-case JSONL trace; defaults to the trace named in evaluation/usage_report.md.")
    parser.add_argument("--report", help="Markdown report destination; defaults to code/evaluation/evaluation.md in the source tree or evaluation/evaluation.md in a flat code.zip extraction.")
    args = parser.parse_args(argv)
    report_path = Path(args.report) if args.report else default_report_path(REPO_ROOT)
    if not report_path.is_absolute():
        report_path = REPO_ROOT / report_path
    try:
        trace_path = Path(args.trace) if args.trace else default_trace_path(REPO_ROOT)
        result = evaluate_repository(csv_path=Path(args.csv), trace_path=trace_path)
        report = render_report(result)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8", newline="\n")
    except (EvaluationInputError, OSError, ValueError) as exc:
        print(f"Evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"Participant-run evaluation complete: {len(result['verdicts'])} cases.")
    print("Verdicts: " + ", ".join(f"{name}={count}" for name, count in result["verdict_distribution"].items()))
    print(f"Report: {report_path.resolve()} ({report_path.stat().st_size} bytes)")
    print("This report is not an official HackerRank score.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
