"""Deterministic campaign metric calculations over filtered evidence.

The evidence engine is the only source used here. Records it excluded for the
request cutoff or eligibility are therefore unavailable to these calculations.
This module calculates evidence summaries; it does not rank placements, forecast
results, recommend an allocation, or call an AI model.
"""

from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable

from evidence import EvidenceEngine


SUPPORTED_OBJECTIVES = {
    "cost_per_outcome",
    "max_confirmed_outcomes",
    "net_value",
}
VALID_OPERATORS = {"<", "<=", ">", ">=", "=", "=="}
_PER_AD_VALUE = re.compile(
    r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*"
    r"(?:per\s+qualifying\s+(?:unit|order|outcome)\s*)?"
    r"for\s+(ad_[A-Za-z0-9_-]+)",
    re.IGNORECASE,
)
_EFFECTIVE_DATE = re.compile(
    r"(?:published\s+and\s+)?effective\s+on\s+(\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)


class MetricsError(ValueError):
    """Raised when evidence is malformed beyond safe metric processing."""


def _number(value: Any) -> Decimal | None:
    """Parse a finite decimal while preserving numeric zero."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        result = Decimal(str(value).strip().replace(",", ""))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return result if result.is_finite() else None


def _output_number(value: Decimal | None, places: int = 2) -> int | float | None:
    if value is None:
        return None
    quantum = Decimal("1") if places == 0 else Decimal("1").scaleb(-places)
    rounded = value.quantize(quantum, rounding=ROUND_HALF_UP)
    if rounded == rounded.to_integral_value():
        return int(rounded)
    return float(rounded)


def _count(value: Any) -> int | None:
    parsed = _number(value)
    if parsed is None or parsed < 0 or parsed != parsed.to_integral_value():
        return None
    return int(parsed)


def _source_ids(rows: Iterable[dict[str, Any]], id_column: str) -> list[str]:
    ids: set[str] = set()
    for row in rows:
        values = row.get("source_ids")
        if isinstance(values, (list, tuple, set)):
            ids.update(str(value) for value in values if value is not None)
        elif row.get(id_column) is not None:
            ids.add(str(row[id_column]))
    return sorted(ids)


def _brief_line(brief: Any, label: str) -> str | None:
    """Return the text of one labeled metric line from a campaign brief."""
    if not isinstance(brief, dict) or not isinstance(brief.get("text"), str):
        return None
    pattern = re.compile(
        rf"^\s*-\s*\*\*{re.escape(label)}\*\*\s*(.*?)\s*$",
        re.IGNORECASE | re.MULTILINE,
    )
    match = pattern.search(brief["text"])
    return match.group(1).strip() if match else None


def _ad_specific_values(
    request: dict[str, Any], brief: dict[str, Any] | None, as_of: str
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Read explicitly stated per-ad contribution terms without guessing.

    A flat ``outcome_value_usd`` request field applies to every placement.
    A per-ad amount explicitly stated in the request or brief overrides it.
    Any such amount with an effective date after ``as_of`` is withheld.
    """
    parameters: dict[str, dict[str, Any]] = {}
    audit: list[dict[str, Any]] = []
    case_id = request.get("case_id")
    as_of_date = as_of[:10]
    sources = [("request.question", request.get("question"))]
    if isinstance(brief, dict):
        sources.append((str(brief.get("source_id") or "campaign_brief"), brief.get("text")))

    found: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source_name, text in sources:
        if not isinstance(text, str):
            continue
        for match in _PER_AD_VALUE.finditer(text):
            raw_value, ad_id = match.groups()
            amount = _number(raw_value)
            if amount is None:
                continue
            sentence_start = max(text.rfind(".", 0, match.start()), text.rfind("!", 0, match.start()), text.rfind("?", 0, match.start())) + 1
            clause = text[sentence_start : match.end()]
            effective_match = _EFFECTIVE_DATE.search(clause)
            effective_on = effective_match.group(1) if effective_match else None
            found[ad_id].append(
                {
                    "value": amount,
                    "source": source_name,
                    "effective_on": effective_on,
                }
            )

    for ad_id, entries in found.items():
        # The same value may be repeated in the request and its brief. Conflicting
        # terms for an ad are not resolved by arbitrary text order.
        unique_values = {entry["value"] for entry in entries}
        if len(unique_values) > 1:
            parameters[ad_id] = {
                "status": "unavailable",
                "reason": "conflicting_per_ad_unit_values",
                "source": [entry["source"] for entry in entries],
            }
            audit.append(
                {
                    "source_id": case_id,
                    "ad_id": ad_id,
                    "reason": "conflicting_per_ad_unit_values",
                    "detail": "The request and brief state different per-outcome values; no value was chosen.",
                }
            )
            continue
        entry = entries[0]
        effective_on = entry["effective_on"]
        if effective_on and effective_on > as_of_date:
            parameters[ad_id] = {
                "status": "unavailable",
                "reason": "unit_value_effective_after_as_of",
                "source": entry["source"],
                "effective_on": effective_on,
            }
            audit.append(
                {
                    "source_id": case_id,
                    "ad_id": ad_id,
                    "reason": "unit_value_effective_after_as_of",
                    "effective_on": effective_on,
                    "detail": "The stated contribution value is not effective at the request cutoff.",
                }
            )
            continue
        parameters[ad_id] = {
            "status": "confirmed",
            "value": entry["value"],
            "source": entry["source"],
            "effective_on": effective_on,
        }
    return parameters, audit


def _unit_value(
    request: dict[str, Any], ad_id: str, ad_parameters: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    per_ad = ad_parameters.get(ad_id)
    if per_ad is not None:
        if per_ad.get("status") != "confirmed":
            return dict(per_ad)
        return dict(per_ad)

    flat_value = _number(request.get("outcome_value_usd"))
    if flat_value is None:
        return {
            "status": "unavailable",
            "reason": "missing_outcome_value_per_outcome",
            "source": None,
        }
    return {
        "status": "confirmed",
        "value": flat_value,
        "source": "request.outcome_value_usd",
        "effective_on": None,
    }


def _metric_status(statuses: Iterable[str]) -> str:
    values = list(statuses)
    if not values or any(value == "unavailable" for value in values):
        return "unavailable"
    if any(value == "pending" for value in values):
        return "pending"
    if all(value == "confirmed" for value in values):
        return "confirmed"
    return "unavailable"


def _first_sentence(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = re.split(r"(?<=[.!?])\s+", value.strip(), maxsplit=1)[0]
    return re.sub(r"\s+", " ", text).strip().casefold()


def _random_assignment(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.casefold()
    if "nonrandom" in normalized or "not random" in normalized or "not randomized" in normalized:
        return False
    return re.search(r"\brandom(?:ized|ly)?\b", normalized) is not None


class MetricsEngine:
    """Calculate objective and secondary metrics from filtered case evidence.

    Use ``get_case_metrics`` to retrieve and calculate a case in one call, or
    ``calculate`` when evidence was already retrieved by ``EvidenceEngine``.
    """

    def __init__(
        self,
        evidence_engine: EvidenceEngine | None = None,
        *,
        data_access: Any | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        if evidence_engine is not None and data_access is not None:
            raise ValueError("Pass evidence_engine or data_access, not both.")
        self._owns_evidence_engine = False
        self._repo_root = repo_root
        if evidence_engine is not None:
            self.evidence_engine: EvidenceEngine | None = evidence_engine
        elif data_access is not None:
            self.evidence_engine = EvidenceEngine(data_access=data_access)
        else:
            # Calculation-only use does not open any databases. A read-only
            # evidence engine is created lazily if get_case_metrics is called.
            self.evidence_engine = None
            self._owns_evidence_engine = True

    def __enter__(self) -> "MetricsEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_evidence_engine and self.evidence_engine is not None:
            self.evidence_engine.close()

    def get_case_metrics(
        self, case_id: str, *, sample: bool = False
    ) -> dict[str, Any] | None:
        if self.evidence_engine is None:
            self.evidence_engine = EvidenceEngine(repo_root=self._repo_root)
        evidence = self.evidence_engine.get_case_evidence(case_id, sample=sample)
        if evidence is None:
            return None
        return self.calculate(evidence)

    def calculate(self, evidence: dict[str, Any]) -> dict[str, Any]:
        """Calculate placement metrics from an evidence-engine result."""
        if not isinstance(evidence, dict) or not isinstance(evidence.get("request"), dict):
            raise MetricsError("Evidence must contain a request dictionary.")
        request = dict(evidence["request"])
        case_id = str(request.get("case_id") or evidence.get("case_id") or "")
        as_of = str(evidence.get("as_of") or request.get("as_of") or "")
        brief = evidence.get("campaign_brief")
        primary_definition = _brief_line(brief, "Primary metric")
        qualifying_definition = _brief_line(brief, "Qualifying outcome")
        objective = str(request.get("objective") or "").strip().casefold()
        ad_parameters, parameter_audit = _ad_specific_values(request, brief, as_of)

        deliveries = [dict(row) for row in evidence.get("deliveries", []) if isinstance(row, dict)]
        outcome_reports = [dict(row) for row in evidence.get("outcome_reports", []) if isinstance(row, dict)]
        secondary_reports = [dict(row) for row in evidence.get("secondary_reports", []) if isinstance(row, dict)]
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for delivery in deliveries:
            ad_id = delivery.get("ad_id")
            scope_id = delivery.get("scope_id")
            if ad_id is None or scope_id is None:
                continue
            grouped[(str(ad_id), str(scope_id))].append(delivery)

        placements = [
            self._placement_metrics(
                request=request,
                objective=objective,
                ad_id=ad_id,
                scope_id=scope_id,
                deliveries=sorted(rows, key=lambda row: str(row.get("delivery_id") or "")),
                outcome_reports=outcome_reports,
                secondary_reports=secondary_reports,
                ad_parameters=ad_parameters,
            )
            for (ad_id, scope_id), rows in grouped.items()
        ]
        placements.sort(key=lambda row: (row["ad_id"], row["scope_id"]))
        comparisons = self._comparison_summaries(
            evidence=evidence,
            request=request,
            objective=objective,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            ad_parameters=ad_parameters,
        )
        objective_status = "supported" if objective in SUPPORTED_OBJECTIVES else "unsupported"
        result = {
            "case_id": case_id,
            "as_of": as_of,
            "objective": {
                "name": objective or None,
                "status": objective_status,
                "brief_primary_metric": primary_definition,
                "brief_qualifying_outcome": qualifying_definition,
                "success_event": request.get("success_event"),
                "outcome_value_usd": request.get("outcome_value_usd"),
                "incentive_cost_usd": request.get("incentive_cost_usd"),
                "secondary_metric": request.get("secondary_metric"),
                "secondary_operator": request.get("secondary_operator"),
                "secondary_limit_pct": request.get("secondary_limit_pct"),
            },
            "placements": placements,
            "comparisons": comparisons,
            "parameter_audit": parameter_audit,
            "evidence_ids": dict(evidence.get("evidence_ids") or {}),
        }
        return result

    @staticmethod
    def _placement_metrics(
        *,
        request: dict[str, Any],
        objective: str,
        ad_id: str,
        scope_id: str,
        deliveries: list[dict[str, Any]],
        outcome_reports: list[dict[str, Any]],
        secondary_reports: list[dict[str, Any]],
        ad_parameters: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        delivery_ids = sorted(
            {str(row["delivery_id"]) for row in deliveries if row.get("delivery_id") is not None}
        )
        outcomes = MetricsEngine._outcome_summary(
            deliveries=deliveries,
            reports=outcome_reports,
            success_event=request.get("success_event"),
        )
        spend = MetricsEngine._spend_summary(deliveries)
        secondary = MetricsEngine._secondary_summary(
            deliveries=deliveries,
            reports=secondary_reports,
            metric=request.get("secondary_metric"),
            operator=request.get("secondary_operator"),
            threshold=request.get("secondary_limit_pct"),
        )
        unit_value = _unit_value(request, ad_id, ad_parameters)
        primary = MetricsEngine._primary_metric(
            objective=objective,
            outcomes=outcomes,
            spend=spend,
            unit_value=unit_value,
            incentive_cost=request.get("incentive_cost_usd"),
        )
        efficiency = MetricsEngine._efficiency(objective, outcomes, spend, primary)
        report_ids = sorted(
            set(outcomes["source_report_ids"])
            | set(secondary["source_report_ids"])
        )
        return {
            "ad_id": ad_id,
            "scope_id": scope_id,
            "source_delivery_ids": delivery_ids,
            "spend": spend,
            "qualifying_outcomes": outcomes,
            "primary": primary,
            "secondary": secondary,
            "efficiency_per_spend_dollar": efficiency,
            "source_report_ids": report_ids,
        }

    @staticmethod
    def _spend_summary(deliveries: list[dict[str, Any]]) -> dict[str, Any]:
        values: list[Decimal] = []
        missing_delivery_ids: list[str] = []
        for row in deliveries:
            amount = _number(row.get("spend_usd"))
            delivery_id = row.get("delivery_id")
            if amount is None or amount < 0:
                if delivery_id is not None:
                    missing_delivery_ids.append(str(delivery_id))
                continue
            values.append(amount)
        status = "unavailable" if missing_delivery_ids or not deliveries else "confirmed"
        total = sum(values, Decimal(0)) if status == "confirmed" else None
        return {
            "name": "observed_spend",
            "value_usd": _output_number(total),
            "observed_known_spend_usd": _output_number(sum(values, Decimal(0))),
            "unit": "USD",
            "status": status,
            "formula": "sum(delivery_report.spend_usd) across eligible deliveries by as_of",
            "source_delivery_ids": sorted(
                str(row["delivery_id"]) for row in deliveries if row.get("delivery_id") is not None
            ),
            "missing_spend_delivery_ids": sorted(missing_delivery_ids),
        }

    @staticmethod
    def _outcome_summary(
        *,
        deliveries: list[dict[str, Any]],
        reports: list[dict[str, Any]],
        success_event: Any,
    ) -> dict[str, Any]:
        eligible_delivery_ids = {
            str(row.get("delivery_id"))
            for row in deliveries
            if row.get("delivery_id") is not None
        }
        matching = [
            row for row in reports
            if row.get("event") == success_event
            and row.get("delivery_id") is not None
            and str(row.get("delivery_id")) in eligible_delivery_ids
        ]
        by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in matching:
            by_delivery[str(row["delivery_id"])].append(row)

        components: list[dict[str, Any]] = []
        observed_counts: list[int] = []
        all_definitions: list[Any] = []
        statuses: list[str] = []
        for delivery in deliveries:
            delivery_id = str(delivery.get("delivery_id") or "")
            rows = by_delivery.get(delivery_id, [])
            if len(rows) != 1:
                status = "unavailable"
                count_value = None
                definition = None
                reason = "missing_outcome_report" if not rows else "multiple_measurement_definitions"
                selected_rows = rows
            else:
                row = rows[0]
                status = str(row.get("status") or "unavailable")
                definition = row.get("measurement_definition")
                raw_count = row.get("measurement_value", row.get("count"))
                count_value = _count(raw_count) if status == "confirmed" else None
                if status == "confirmed" and count_value is None:
                    status = "unavailable"
                    reason = "invalid_outcome_count"
                else:
                    reason = row.get("status_reason")
                selected_rows = [row]
            statuses.append(status)
            all_definitions.append(definition)
            if status == "confirmed" and count_value is not None:
                observed_counts.append(count_value)
            components.append(
                {
                    "delivery_id": delivery_id,
                    "report_ids": _source_ids(selected_rows, "report_id"),
                    "measurement_definition": definition,
                    "confirmed_count": count_value,
                    "status": status,
                    "reason": reason,
                }
            )

        normalized_definitions = {str(value) if value is not None else None for value in all_definitions}
        definitions_compatible = len(normalized_definitions) <= 1
        if not definitions_compatible:
            status = "unavailable"
            reason = "incompatible_measurement_definitions"
        else:
            status = _metric_status(statuses)
            reason = None if status == "confirmed" else "one_or_more_delivery_outcomes_unavailable"

        known_sum = sum(observed_counts) if definitions_compatible and observed_counts else None
        total = known_sum if status == "confirmed" and definitions_compatible else None
        report_ids = _source_ids(matching, "report_id")
        return {
            "name": "confirmed_qualifying_outcomes",
            "value": total,
            "confirmed_outcomes_observed": known_sum,
            "unit": "outcomes",
            "status": status,
            "formula": "sum of latest confirmed success_event counts across eligible deliveries; no snapshots are added",
            "measurement_definition": next(iter(normalized_definitions)) if definitions_compatible and normalized_definitions else None,
            "component_statuses": components,
            "reason": reason,
            "source_delivery_ids": sorted(
                str(row.get("delivery_id")) for row in deliveries if row.get("delivery_id") is not None
            ),
            "source_report_ids": report_ids,
        }

    @staticmethod
    def _primary_metric(
        *,
        objective: str,
        outcomes: dict[str, Any],
        spend: dict[str, Any],
        unit_value: dict[str, Any],
        incentive_cost: Any,
    ) -> dict[str, Any]:
        count_value = outcomes.get("value")
        spend_value = _number(spend.get("value_usd"))
        base = {
            "name": objective or None,
            "status": "unavailable",
            "value": None,
            "source_delivery_ids": list(outcomes.get("source_delivery_ids") or []),
            "source_report_ids": list(outcomes.get("source_report_ids") or []),
        }
        if objective not in SUPPORTED_OBJECTIVES:
            base.update({"unit": None, "reason": "unsupported_or_missing_objective"})
            return base

        if objective == "max_confirmed_outcomes":
            base.update(
                {
                    "name": objective,
                    "unit": "outcomes",
                    "value": count_value,
                    "status": outcomes.get("status", "unavailable"),
                    "formula": "count of confirmed qualifying outcomes by ad and scope",
                    "confirmed_outcomes_observed": outcomes.get("confirmed_outcomes_observed"),
                    "reason": outcomes.get("reason"),
                }
            )
            return base

        status = _metric_status([outcomes.get("status", "unavailable"), spend.get("status", "unavailable")])
        if objective == "cost_per_outcome":
            if status == "confirmed" and count_value == 0:
                status = "unavailable"
                reason = "zero_confirmed_outcomes_cost_is_undefined"
            elif status == "confirmed" and count_value is not None and spend_value is not None:
                base["value"] = _output_number(spend_value / Decimal(count_value))
                reason = None
            else:
                reason = outcomes.get("reason") if outcomes.get("status") != "confirmed" else "spend_unavailable"
            base.update(
                {
                    "name": objective,
                    "unit": "USD per outcome",
                    "status": status,
                    "formula": "sum eligible spend_usd / sum confirmed qualifying outcomes",
                    "spend_usd": spend.get("value_usd"),
                    "confirmed_outcomes": count_value,
                    "reason": reason,
                }
            )
            return base

        unit_amount = unit_value.get("value") if unit_value.get("status") == "confirmed" else None
        if unit_value.get("status") != "confirmed":
            status = "unavailable"
            reason = unit_value.get("reason", "missing_outcome_value_per_outcome")
        elif status != "confirmed":
            reason = outcomes.get("reason") if outcomes.get("status") != "confirmed" else "spend_unavailable"
        else:
            reason = None

        incentive = _number(incentive_cost)
        # Worked net-value plans leave incentive_cost_usd blank when there is
        # no per-outcome incentive; only that optional cost is treated as zero.
        if incentive_cost is None or (isinstance(incentive_cost, str) and not incentive_cost.strip()):
            incentive = Decimal(0)
            incentive_source = "not specified; no incentive deduction"
        elif incentive is None or incentive < 0:
            status = "unavailable"
            reason = "invalid_incentive_cost"
            incentive_source = "request.incentive_cost_usd"
        else:
            incentive_source = "request.incentive_cost_usd"

        if status == "confirmed" and count_value is not None and spend_value is not None and unit_amount is not None and incentive is not None:
            net = Decimal(count_value) * (unit_amount - incentive) - spend_value
            base["value"] = _output_number(net)
        else:
            status = "unavailable" if status == "confirmed" else status
        base.update(
            {
                "name": objective,
                "unit": "USD",
                "status": status,
                "formula": "confirmed outcomes × (unit contribution − per-outcome incentive) − eligible spend",
                "confirmed_outcomes": count_value,
                "spend_usd": spend.get("value_usd"),
                "unit_value_usd": _output_number(unit_amount),
                "unit_value_source": unit_value.get("source"),
                "unit_value_effective_on": unit_value.get("effective_on"),
                "incentive_cost_usd_used": _output_number(incentive),
                "incentive_cost_source": incentive_source,
                "reason": reason,
            }
        )
        return base

    @staticmethod
    def _secondary_summary(
        *,
        deliveries: list[dict[str, Any]],
        reports: list[dict[str, Any]],
        metric: Any,
        operator: Any,
        threshold: Any,
    ) -> dict[str, Any]:
        name = str(metric).strip() if metric is not None and str(metric).strip() else None
        delivery_ids = sorted(
            str(row.get("delivery_id")) for row in deliveries if row.get("delivery_id") is not None
        )
        eligible_delivery_ids = set(delivery_ids)
        selected = [
            row for row in reports
            if name is not None
            and row.get("metric") == name
            and row.get("delivery_id") is not None
            and str(row.get("delivery_id")) in eligible_delivery_ids
        ]
        by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in selected:
            by_delivery[str(row["delivery_id"])].append(row)

        statuses: list[str] = []
        numerators: list[int] = []
        denominators: list[int] = []
        windows: list[int | None] = []
        components: list[dict[str, Any]] = []
        for delivery_id in delivery_ids:
            rows = by_delivery.get(delivery_id, [])
            if len(rows) != 1:
                status = "unavailable"
                reason = "missing_secondary_report" if not rows else "multiple_secondary_snapshots"
                numerator = denominator = None
                window = None
                selected_rows = rows
            else:
                row = rows[0]
                status = str(row.get("status") or "unavailable")
                numerator = _count(row.get("numerator")) if status == "confirmed" else None
                denominator = _count(row.get("denominator")) if status == "confirmed" else None
                raw_window = _count(row.get("window_days"))
                window = raw_window
                reason = row.get("status_reason")
                if status == "confirmed" and numerator is None:
                    status, reason = "unavailable", "invalid_secondary_numerator"
                elif status == "confirmed" and (denominator is None or denominator <= 0):
                    status, reason = "unavailable", "non_positive_or_missing_denominator"
                elif status == "confirmed" and (window is None or window <= 0):
                    status, reason = "unavailable", "missing_or_invalid_measurement_window"
                selected_rows = [row]
            statuses.append(status)
            windows.append(window)
            if status == "confirmed" and numerator is not None and denominator is not None:
                numerators.append(numerator)
                denominators.append(denominator)
            components.append(
                {
                    "delivery_id": delivery_id,
                    "report_ids": _source_ids(selected_rows, "report_id"),
                    "numerator": numerator,
                    "denominator": denominator,
                    "window_days": window,
                    "status": status,
                    "reason": reason,
                }
            )

        distinct_windows = set(windows)
        if len(distinct_windows) > 1:
            status = "unavailable"
            reason = "incompatible_measurement_windows"
        else:
            status = _metric_status(statuses)
            reason = None if status == "confirmed" else "one_or_more_secondary_measurements_unavailable"
        numerator_total = sum(numerators) if status == "confirmed" and numerators else None
        denominator_total = sum(denominators) if status == "confirmed" and denominators else None
        rate = None
        if status == "confirmed" and numerator_total is not None and denominator_total is not None:
            if denominator_total <= 0:
                status = "unavailable"
                reason = "non_positive_or_missing_denominator"
            else:
                rate = Decimal(numerator_total) * Decimal(100) / Decimal(denominator_total)

        parsed_threshold = _number(threshold)
        normalized_operator = str(operator).strip() if operator is not None else None
        if normalized_operator not in VALID_OPERATORS:
            normalized_operator = None
        meets_limit: bool | None = None
        threshold_status = "unknown"
        if rate is not None and parsed_threshold is not None and normalized_operator is not None:
            meets_limit = {
                "<": rate < parsed_threshold,
                "<=": rate <= parsed_threshold,
                ">": rate > parsed_threshold,
                ">=": rate >= parsed_threshold,
                "=": rate == parsed_threshold,
                "==": rate == parsed_threshold,
            }[normalized_operator]
            threshold_status = "pass" if meets_limit else "fail"
        elif status != "confirmed":
            threshold_status = "unknown"

        return {
            "name": name,
            "value": _output_number(rate),
            "unit": "percent",
            "status": status,
            "formula": "100 × sum(latest confirmed numerators) / sum(latest confirmed denominators)",
            "numerator": numerator_total,
            "denominator": denominator_total,
            "window_days": next(iter(distinct_windows)) if len(distinct_windows) == 1 else None,
            "component_statuses": components,
            "operator": normalized_operator,
            "limit": _output_number(parsed_threshold),
            "meets_limit": meets_limit,
            "threshold_status": threshold_status,
            "reason": reason,
            "source_delivery_ids": delivery_ids,
            "source_report_ids": _source_ids(selected, "report_id"),
        }

    @staticmethod
    def _efficiency(
        objective: str,
        outcomes: dict[str, Any],
        spend: dict[str, Any],
        primary: dict[str, Any],
    ) -> dict[str, Any]:
        spend_value = _number(spend.get("value_usd"))
        if objective == "net_value":
            if primary.get("status") != "confirmed":
                status = primary.get("status", "unavailable")
                value = None
                reason = primary.get("reason") or "net_value_unavailable"
            elif spend_value is None or spend_value <= 0:
                status, value, reason = "unavailable", None, "zero_or_unavailable_spend"
            else:
                net_value = _number(primary.get("value"))
                status = "confirmed"
                value = net_value / spend_value if net_value is not None else None
                reason = None if value is not None else "net_value_unavailable"
            name = "net_value_per_spend_dollar"
            formula = "net value / eligible observed spend"
            unit = "net-value USD per spend USD"
        else:
            outcome_status = str(outcomes.get("status") or "unavailable")
            status = _metric_status([outcome_status, str(spend.get("status") or "unavailable")])
            count_value = _number(outcomes.get("value"))
            if status == "confirmed" and spend_value is not None and spend_value > 0 and count_value is not None:
                value = count_value / spend_value
                reason = None
            elif status == "confirmed" and spend_value == 0:
                status, value, reason = "unavailable", None, "zero_spend"
            else:
                value = None
                reason = outcomes.get("reason") or "spend_unavailable"
            name = "confirmed_outcomes_per_spend_dollar"
            formula = "confirmed qualifying outcomes / eligible observed spend"
            unit = "outcomes per spend USD"
        return {
            "name": name,
            "value": _output_number(value, places=4),
            "unit": unit,
            "status": status,
            "formula": formula,
            "reason": reason,
            "source_delivery_ids": list(outcomes.get("source_delivery_ids") or []),
            "source_report_ids": list(outcomes.get("source_report_ids") or []),
        }

    @classmethod
    def _comparison_summaries(
        cls,
        *,
        evidence: dict[str, Any],
        request: dict[str, Any],
        objective: str,
        outcome_reports: list[dict[str, Any]],
        secondary_reports: list[dict[str, Any]],
        ad_parameters: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        rows = [row for row in evidence.get("ab_tests", []) if isinstance(row, dict)]
        by_comparison: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            comparison_id = row.get("comparison_id")
            if comparison_id is not None:
                by_comparison[str(comparison_id)].append(dict(row))
        delivery_by_id = {
            str(row.get("delivery_id")): dict(row)
            for row in evidence.get("deliveries", [])
            if isinstance(row, dict) and row.get("delivery_id") is not None
        }
        result: list[dict[str, Any]] = []
        for comparison_id, comparison_rows in sorted(by_comparison.items()):
            by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in comparison_rows:
                if row.get("arm_id") is not None:
                    by_arm[str(row["arm_id"])].append(row)
            arms = sorted(by_arm)
            assignments = [row.get("assignment_method") for row in comparison_rows]
            held_sentences = [_first_sentence(row.get("held_fixed")) for row in comparison_rows]
            common_held_sentence = (
                held_sentences[0]
                if held_sentences and held_sentences[0] and all(value == held_sentences[0] for value in held_sentences)
                else None
            )
            randomized = len(assignments) == len(comparison_rows) and all(
                _random_assignment(value) for value in assignments
            )
            documented_shared_conditions = bool(
                common_held_sentence
                and ("shared" in common_held_sentence or "held fixed" in common_held_sentence)
            )
            design_supported = len(arms) >= 2 and randomized and documented_shared_conditions
            design_reasons = []
            if len(arms) < 2:
                design_reasons.append("fewer_than_two_distinct_arms")
            if not randomized:
                design_reasons.append("random_assignment_not_established_for_every_arm")
            if not documented_shared_conditions:
                design_reasons.append("common_held_fixed_conditions_not_established")

            source_delivery_ids = sorted(
                {str(row.get("delivery_id")) for row in comparison_rows if row.get("delivery_id") is not None}
            )
            summary: dict[str, Any] = {
                "comparison_id": comparison_id,
                "arm_ids": arms,
                "assignment_methods": [value for value in assignments if isinstance(value, str)],
                "changed_elements": sorted(
                    {str(row.get("changed_element")) for row in comparison_rows if row.get("changed_element")}
                ),
                "held_fixed": [str(row.get("held_fixed")) for row in comparison_rows if row.get("held_fixed")],
                "common_held_fixed_statement": common_held_sentence,
                "random_assignment_established": randomized,
                "held_fixed_conditions_established": documented_shared_conditions,
                "comparison_supported": design_supported,
                "source_delivery_ids": source_delivery_ids,
                "source_arm_ids": arms,
                "status": "insufficient_design_evidence" if not design_supported else "pending_analysis",
                "limitations": [],
            }
            if not design_supported:
                summary["limitations"] = design_reasons
                summary["arm_results"] = []
                result.append(summary)
                continue

            arm_results: list[dict[str, Any]] = []
            arm_metric_statuses: list[str] = []
            for arm_id in arms:
                arm_rows = by_arm[arm_id]
                arm_delivery_ids = sorted(
                    {str(row.get("delivery_id")) for row in arm_rows if row.get("delivery_id") is not None}
                )
                arm_deliveries = [delivery_by_id[value] for value in arm_delivery_ids if value in delivery_by_id]
                arm_ad_scopes: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
                for delivery in arm_deliveries:
                    if delivery.get("ad_id") is not None and delivery.get("scope_id") is not None:
                        arm_ad_scopes[(str(delivery["ad_id"]), str(delivery["scope_id"]))].append(delivery)
                placement_metrics = [
                    cls._placement_metrics(
                        request=request,
                        objective=objective,
                        ad_id=ad_id,
                        scope_id=scope_id,
                        deliveries=arm_rows_for_delivery,
                        outcome_reports=outcome_reports,
                        secondary_reports=secondary_reports,
                        ad_parameters=ad_parameters,
                    )
                    for (ad_id, scope_id), arm_rows_for_delivery in arm_ad_scopes.items()
                ]
                primary_status = [item["primary"].get("status", "unavailable") for item in placement_metrics]
                secondary_status = [item["secondary"].get("status", "unavailable") for item in placement_metrics]
                arm_status = _metric_status(primary_status + secondary_status)
                arm_metric_statuses.append(arm_status)
                arm_results.append(
                    {
                        "arm_id": arm_id,
                        "delivery_ids": arm_delivery_ids,
                        "status": arm_status,
                        "placement_metrics": placement_metrics,
                        "source_comparison_ids": [comparison_id],
                        "source_arm_ids": [arm_id],
                        "source_delivery_ids": arm_delivery_ids,
                        "source_report_ids": sorted(
                            {
                                source_id
                                for metric_row in placement_metrics
                                for source_id in metric_row.get("source_report_ids", [])
                            }
                        ),
                    }
                )

            summary["arm_results"] = arm_results
            summary["status"] = "analyzed" if arm_metric_statuses and all(
                value == "confirmed" for value in arm_metric_statuses
            ) else _metric_status(arm_metric_statuses)
            summary["claim_scope"] = (
                "randomized arm bundle; this summary does not attribute the result to an individual creative element"
            )
            if summary["status"] != "analyzed":
                summary["limitations"] = ["One or more arm metrics are pending or unavailable at as_of."]
            result.append(summary)
        return result

