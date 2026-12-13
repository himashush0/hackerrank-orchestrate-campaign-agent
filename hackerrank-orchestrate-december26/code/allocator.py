"""Deterministic budget allocation over eligible, evidenced placements.

The challenge does not prescribe a unique budget-splitting algorithm. This
module uses an explicit greedy policy: rank evidenced candidates for the
request's objective, then fund them in that order up to the remaining request
budget and all applicable cumulative caps. It never writes output.csv.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP
import math
from numbers import Real
from pathlib import Path
import re
from typing import Any

from evidence import EvidenceEngine
from metrics import MetricsEngine, SUPPORTED_OBJECTIVES


CENT = Decimal("0.01")


class AllocationError(ValueError):
    """Raised when case evidence or request budget cannot be allocated safely."""


def _decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        number = Decimal(str(value).strip().replace(",", "").replace("$", ""))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return number if number.is_finite() else None


def _money(value: Decimal | None) -> int | float | None:
    if value is None:
        return None
    rounded = value.quantize(CENT, rounding=ROUND_HALF_UP)
    if rounded == rounded.to_integral_value():
        return int(rounded)
    return float(rounded)


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        if len(text) == 10:
            return date.fromisoformat(text)
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        return None


def _eligibility(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, Real) and math.isfinite(float(value)):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"1", "true", "yes", "eligible"}:
            return True
        if normalized in {"0", "false", "no", "ineligible"}:
            return False
    return None


def _list_records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(row) for row in value if isinstance(row, dict)]


def _unique(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set)):
        return []
    return sorted({str(value) for value in values if value is not None})


def _record_id(record: dict[str, Any], fallback: str) -> Any:
    for name in ("source_id", "limit_id", "scope_id", "ad_id", "delivery_id"):
        if record.get(name) is not None:
            return record[name]
    return fallback


def _ranking_basis(objective: str, request: dict[str, Any]) -> str:
    if objective != "net_value":
        return objective
    question = str(request.get("question") or "").casefold()
    if re.search(r"\bper\s+(?:observed\s+)?(?:ad\s+)?spend\s+dollar\b|\bper\s+dollar\b|\bmost\s+efficient\b|\befficien(?:t|cy)\b", question):
        return "net_value_per_spend_dollar"
    return "net_value"


class BudgetAllocator:
    """Allocate one request's budget using its filtered evidence and metrics.

    ``allocate_case`` loads a request and its evidence through the existing
    engines. ``allocate`` accepts already-filtered evidence and calculated
    metrics, which is useful for tests and for an upstream orchestrator.
    """

    def __init__(
        self,
        evidence_engine: EvidenceEngine | None = None,
        metrics_engine: MetricsEngine | None = None,
        *,
        data_access: Any | None = None,
        repo_root: str | Path | None = None,
    ) -> None:
        if data_access is not None and (evidence_engine is not None or metrics_engine is not None):
            raise ValueError("Pass data_access or prebuilt engines, not both.")
        if metrics_engine is not None and evidence_engine is not None:
            if metrics_engine.evidence_engine not in (None, evidence_engine):
                raise ValueError("The metrics and evidence engines must use the same evidence engine.")
        self._repo_root = repo_root
        self._owns_evidence_engine = evidence_engine is None and metrics_engine is None and data_access is None
        self.evidence_engine = evidence_engine
        self.metrics_engine = metrics_engine
        self._data_access = data_access
        if self.evidence_engine is None and self.metrics_engine is not None:
            self.evidence_engine = self.metrics_engine.evidence_engine
        if self.evidence_engine is not None and self.metrics_engine is None:
            self.metrics_engine = MetricsEngine(evidence_engine=self.evidence_engine)
        if data_access is not None:
            self.evidence_engine = EvidenceEngine(data_access=data_access)
            self.metrics_engine = MetricsEngine(evidence_engine=self.evidence_engine)

    def __enter__(self) -> "BudgetAllocator":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_evidence_engine and self.evidence_engine is not None:
            self.evidence_engine.close()

    def _ensure_engines(self) -> tuple[EvidenceEngine, MetricsEngine]:
        if self.evidence_engine is None:
            self.evidence_engine = EvidenceEngine(repo_root=self._repo_root)
        if self.metrics_engine is None:
            self.metrics_engine = MetricsEngine(evidence_engine=self.evidence_engine)
        return self.evidence_engine, self.metrics_engine

    def allocate_case(
        self, case_id: str, *, sample: bool = False
    ) -> dict[str, Any] | None:
        evidence_engine, metrics_engine = self._ensure_engines()
        evidence = evidence_engine.get_case_evidence(case_id, sample=sample)
        if evidence is None:
            return None
        metrics = metrics_engine.calculate(evidence)
        return self.allocate(evidence, metrics)

    def allocate(
        self,
        evidence: dict[str, Any],
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Allocate from an evidence object and its objective-aware metrics."""
        if not isinstance(evidence, dict) or not isinstance(evidence.get("request"), dict):
            raise AllocationError("Evidence must contain a request dictionary.")
        if metrics is None:
            if self.metrics_engine is None:
                self.metrics_engine = MetricsEngine()
            metrics = self.metrics_engine.calculate(evidence)
        if not isinstance(metrics, dict):
            raise AllocationError("Metrics must be a dictionary from MetricsEngine.")

        request = dict(evidence["request"])
        case_id = str(request.get("case_id") or evidence.get("case_id") or "")
        campaign_id = request.get("campaign_id")
        as_of_text = str(evidence.get("as_of") or request.get("as_of") or "")
        cutoff = _as_date(as_of_text)
        budget = _decimal(request.get("budget_usd"))
        objective = str(request.get("objective") or "").strip().casefold()
        basis = _ranking_basis(objective, request)

        rejected: list[dict[str, Any]] = []
        if cutoff is None:
            rejected.append(
                {
                    "candidate": None,
                    "reason": "missing_or_invalid_as_of",
                    "detail": "The evidence cutoff cannot be verified; no allocation was made.",
                }
            )
        if budget is None or budget < 0:
            return self._empty_result(
                case_id=case_id,
                campaign_id=campaign_id,
                objective=objective,
                basis=basis,
                budget=None,
                rejected=rejected
                + [
                    {
                        "candidate": None,
                        "reason": "missing_or_invalid_budget",
                        "detail": "The request budget is not a valid non-negative amount.",
                    }
                ],
                evidence=evidence,
                metrics=metrics,
                allocation_status="invalid_budget",
            )
        if cutoff is None:
            return self._empty_result(
                case_id=case_id,
                campaign_id=campaign_id,
                objective=objective,
                basis=basis,
                budget=budget,
                rejected=rejected,
                evidence=evidence,
                metrics=metrics,
                allocation_status="invalid_as_of",
            )

        if objective not in SUPPORTED_OBJECTIVES:
            rejected.append(
                {
                    "candidate": None,
                    "reason": "unsupported_or_missing_objective",
                    "detail": f"Objective {objective!r} has no supported ranking rule.",
                }
            )
            return self._empty_result(
                case_id=case_id,
                campaign_id=campaign_id,
                objective=objective,
                basis=basis,
                budget=budget,
                rejected=rejected,
                evidence=evidence,
                metrics=metrics,
                allocation_status="unsupported_objective",
            )

        scopes = _list_records(evidence.get("scopes"))
        if not scopes:
            scopes = _list_records(evidence.get("eligible_scopes"))
        ads = _list_records(evidence.get("ads"))
        placements = _list_records(metrics.get("placements"))
        placement_by_key = {
            (str(row.get("ad_id")), str(row.get("scope_id"))): row
            for row in placements
            if row.get("ad_id") is not None and row.get("scope_id") is not None
        }
        scope_by_id = {
            str(row.get("scope_id")): row
            for row in scopes
            if row.get("scope_id") is not None
        }
        limits = _list_records(evidence.get("ad_limits"))

        candidates: list[dict[str, Any]] = []
        for ad in ads:
            ad_id = ad.get("ad_id")
            if ad_id is None:
                rejected.append(
                    {
                        "candidate": None,
                        "reason": "ad_id_missing",
                        "detail": "An ad catalog row without an ad ID cannot be funded.",
                    }
                )
                continue
            ad_id_text = str(ad_id)
            for scope in scopes:
                scope_id = scope.get("scope_id")
                if scope_id is None:
                    rejected.append(
                        {
                            "candidate": {"ad_id": ad_id_text, "scope_id": None},
                            "reason": "scope_id_missing",
                            "detail": "The scope record has no identifier.",
                        }
                    )
                    continue
                scope_id_text = str(scope_id)
                candidate_id = {"ad_id": ad_id_text, "scope_id": scope_id_text}
                source = str(ad.get("ad_source") or "").strip().casefold()
                ad_campaign = ad.get("campaign_id")
                if source in {"peer", "competitor", "peer_brand", "competitor_ad"}:
                    rejected.append(
                        {
                            "candidate": candidate_id,
                            "reason": "peer_ad_excluded",
                            "detail": "Peer ads are benchmarks, not client campaign placements.",
                        }
                    )
                    continue
                if ad_campaign is None or str(ad_campaign) != str(campaign_id):
                    rejected.append(
                        {
                            "candidate": candidate_id,
                            "reason": "ad_not_in_request_campaign",
                            "detail": "The ad's campaign ID does not match the request campaign.",
                        }
                    )
                    continue
                if source and source != "campaign":
                    rejected.append(
                        {
                            "candidate": candidate_id,
                            "reason": "ad_source_not_verified_as_client_campaign",
                            "detail": f"The ad source {source!r} is not verified as a client campaign ad.",
                        }
                    )
                    continue

                eligible = _eligibility(scope.get("eligible"))
                if eligible is not True:
                    reason = "scope_ineligible" if eligible is False else "scope_eligibility_unknown"
                    rejected.append(
                        {
                            "candidate": candidate_id,
                            "reason": reason,
                            "detail": "Only a scope explicitly marked eligible can receive budget.",
                        }
                    )
                    continue

                placement = placement_by_key.get((ad_id_text, scope_id_text))
                if placement is None:
                    rejected.append(
                        {
                            "candidate": candidate_id,
                            "reason": "no_eligible_historical_placement_evidence",
                            "detail": "No eligible, in-cutoff delivery metrics exist for this ad/scope pair.",
                        }
                    )
                    continue

                issue = self._metric_issue(placement, objective, request)
                if issue is not None:
                    rejected.append({"candidate": candidate_id, **issue})
                    continue

                applicable_limits, limit_issue, ignored_limits = self._applicable_limits(
                    limits=limits,
                    scope_id=scope_id_text,
                    ad_id=ad_id_text,
                    cutoff=cutoff,
                )
                if ignored_limits:
                    rejected.extend(
                        {
                            "candidate": candidate_id,
                            "reason": row["reason"],
                            "source_id": row.get("source_id"),
                            "detail": row["detail"],
                        }
                        for row in ignored_limits
                    )
                if limit_issue is not None:
                    rejected.append({"candidate": candidate_id, **limit_issue})
                    continue

                capacity_issue = self._capacity_issue(applicable_limits)
                if capacity_issue is not None:
                    rejected.append({"candidate": candidate_id, **capacity_issue})
                    continue

                scope_cap = _decimal(scope.get("max_spend_usd"))
                if scope.get("max_spend_usd") not in (None, "") and scope_cap is None:
                    rejected.append(
                        {
                            "candidate": candidate_id,
                            "reason": "invalid_scope_spend_cap",
                            "detail": "The scope's max_spend_usd is present but cannot be read as money.",
                        }
                    )
                    continue
                if scope_cap is not None and scope_cap < 0:
                    rejected.append(
                        {
                            "candidate": candidate_id,
                            "reason": "invalid_scope_spend_cap",
                            "detail": "A negative scope cap cannot support an allocation.",
                        }
                    )
                    continue

                rank_value = self._rank_value(placement, objective, basis)
                if rank_value is None:
                    rejected.append(
                        {
                            "candidate": candidate_id,
                            "reason": "ranking_metric_unavailable",
                            "detail": f"The required ranking metric {basis!r} is unavailable.",
                        }
                    )
                    continue
                candidates.append(
                    {
                        "ad_id": ad_id_text,
                        "scope_id": scope_id_text,
                        "ad": ad,
                        "scope": scope,
                        "placement": placement,
                        "scope_cap": scope_cap,
                        "limits": applicable_limits,
                        "rank_value": rank_value,
                        "rank_basis": basis,
                    }
                )

        candidates.sort(key=lambda candidate: self._sort_key(candidate, objective, basis))
        allocations: list[dict[str, Any]] = []
        details: list[dict[str, Any]] = []
        allocated_by_scope: dict[str, Decimal] = defaultdict(Decimal)
        allocated_by_pair: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
        allocated_by_ad: dict[str, Decimal] = defaultdict(Decimal)
        allocated_total = Decimal(0)
        seen_pairs: set[tuple[str, str]] = set()

        for rank, candidate in enumerate(candidates, start=1):
            ad_id = candidate["ad_id"]
            scope_id = candidate["scope_id"]
            pair = (ad_id, scope_id)
            if pair in seen_pairs:
                rejected.append(
                    {
                        "candidate": {"ad_id": ad_id, "scope_id": scope_id},
                        "reason": "duplicate_placement",
                        "detail": "Only one allocation record is allowed per ad/scope pair.",
                    }
                )
                continue
            seen_pairs.add(pair)

            remaining_budget = budget - allocated_total
            if remaining_budget <= 0:
                rejected.append(
                    {
                        "candidate": {"ad_id": ad_id, "scope_id": scope_id},
                        "reason": "request_budget_exhausted",
                        "detail": "Higher-ranked placements used the remaining request budget.",
                    }
                )
                continue

            cap_options: list[tuple[str, Decimal, Any]] = []
            scope_cap = candidate["scope_cap"]
            if scope_cap is not None:
                cap_options.append(
                    (
                        "scope_max_spend_usd",
                        max(Decimal(0), scope_cap - allocated_by_scope[scope_id]),
                        scope_id,
                    )
                )
            for limit in candidate["limits"]:
                limit_cap = _decimal(limit.get("max_spend_usd"))
                if limit_cap is None:
                    continue
                limit_scope = str(limit.get("scope_id")) if limit.get("scope_id") is not None else None
                limit_ad = str(limit.get("ad_id")) if limit.get("ad_id") is not None else None
                if limit_scope is None and limit_ad is None:
                    used = allocated_total
                elif limit_scope is not None and limit_ad is None:
                    used = allocated_by_scope[limit_scope]
                elif limit_scope is None and limit_ad is not None:
                    used = allocated_by_ad[limit_ad]
                else:
                    used = allocated_by_pair[(limit_ad or "", limit_scope or "")]
                cap_options.append(
                    (
                        "ad_limit_max_spend_usd",
                        max(Decimal(0), limit_cap - used),
                        limit.get("limit_id"),
                    )
                )
            if not cap_options:
                rejected.append(
                    {
                        "candidate": {"ad_id": ad_id, "scope_id": scope_id},
                        "reason": "no_applicable_spend_cap",
                        "detail": "No scope or ad spend cap establishes a supported dollar ceiling for this placement.",
                    }
                )
                continue

            amount = min([remaining_budget] + [option[1] for option in cap_options])
            amount = amount.quantize(CENT, rounding=ROUND_DOWN)
            if amount <= 0:
                limiting = [option for option in cap_options if option[1] <= 0]
                rejected.append(
                    {
                        "candidate": {"ad_id": ad_id, "scope_id": scope_id},
                        "reason": "applicable_spend_cap_exhausted",
                        "detail": "The cumulative scope/ad cap has no remaining spend capacity.",
                        "limit_ids": [str(option[2]) for option in limiting if option[2] is not None],
                    }
                )
                continue

            allocation = {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "allocation_usd": _money(amount),
            }
            binding = [
                {"cap": name, "source_id": source_id, "remaining_before_usd": _money(value)}
                for name, value, source_id in cap_options
                if value == amount
            ]
            detail = self._allocation_detail(
                case_id=case_id,
                campaign_id=campaign_id,
                rank=rank,
                candidate=candidate,
                amount=amount,
                binding_caps=binding,
                objective=objective,
                basis=basis,
            )
            allocations.append(allocation)
            details.append(detail)
            allocated_total += amount
            allocated_by_scope[scope_id] += amount
            allocated_by_pair[pair] += amount
            allocated_by_ad[ad_id] += amount

        unallocated = budget - allocated_total
        for candidate in candidates:
            pair = (candidate["ad_id"], candidate["scope_id"])
            if pair in {(row["ad_variant_id"], row["scope"]["scope_id"]) for row in allocations}:
                continue
            if any(
                row.get("candidate") == {"ad_id": pair[0], "scope_id": pair[1]}
                for row in rejected
            ):
                continue
            rejected.append(
                {
                    "candidate": {"ad_id": pair[0], "scope_id": pair[1]},
                    "reason": "not_funded_after_ranked_allocation",
                    "detail": "The request budget or a cumulative cap was consumed by higher-ranked feasible placements.",
                }
            )

        return {
            "case_id": case_id,
            "campaign_id": campaign_id,
            "as_of": as_of_text,
            "objective": objective,
            "ranking_basis": basis,
            "allocation_status": "allocated" if allocations else "no_supported_allocation",
            "requested_budget_usd": _money(budget),
            "allocations": allocations,
            "allocation_details": details,
            "unallocated_budget_usd": _money(unallocated),
            "rejected_candidates": rejected,
            "budget_reconciliation": {
                "requested_budget_usd": _money(budget),
                "allocated_total_usd": _money(allocated_total),
                "unallocated_budget_usd": _money(unallocated),
                "reconciles": allocated_total + unallocated == budget,
            },
            "allocation_policy": {
                "method": "objective-ranked greedy fill",
                "tie_break": "ad_id ascending, then scope_id ascending",
                "cap_basis": "new allocations are accumulated against scope and applicable ad limits",
                "historical_spend_treatment": "historical delivery spend is performance evidence and is not subtracted from the new request cap, consistent with the worked plans",
                "remaining_capacity_treatment": "explicit zero blocks the placement; positive counts are retained as availability evidence but are not converted to dollars because no price-per-unit rule is published",
            },
            "evidence_ids": dict(evidence.get("evidence_ids") or {}),
        }

    @staticmethod
    def _metric_issue(
        placement: dict[str, Any], objective: str, request: dict[str, Any]
    ) -> dict[str, Any] | None:
        primary = placement.get("primary")
        if not isinstance(primary, dict):
            return {"reason": "primary_metric_missing", "detail": "No primary metric was calculated."}
        if primary.get("name") != objective:
            return {
                "reason": "primary_objective_mismatch",
                "detail": "The placement metric does not match the request objective.",
            }
        if primary.get("status") != "confirmed":
            status = str(primary.get("status") or "unavailable")
            return {
                "reason": f"primary_metric_{status}",
                "detail": "Only confirmed primary metrics can rank a funded placement.",
            }
        value = _decimal(primary.get("value"))
        if value is None:
            return {"reason": "primary_metric_value_missing", "detail": "The confirmed primary metric has no numeric value."}
        if objective == "net_value" and value < 0:
            return {
                "reason": "negative_net_value",
                "detail": "A negative net value is dominated by leaving the same dollars unallocated.",
            }

        secondary_name = request.get("secondary_metric")
        if secondary_name:
            secondary = placement.get("secondary")
            if not isinstance(secondary, dict) or secondary.get("name") != secondary_name:
                return {
                    "reason": "secondary_metric_missing_or_mismatched",
                    "detail": "The request's protected metric is not available for this placement.",
                }
            if secondary.get("status") != "confirmed":
                status = str(secondary.get("status") or "unavailable")
                return {
                    "reason": f"secondary_metric_{status}",
                    "detail": "Pending or unavailable secondary evidence cannot be treated as passing.",
                    "source_report_ids": list(secondary.get("source_report_ids") or []),
                }
            if secondary.get("meets_limit") is not True:
                reason = "secondary_threshold_unknown" if secondary.get("meets_limit") is None else "secondary_threshold_failed"
                return {
                    "reason": reason,
                    "detail": "This placement does not have a confirmed pass against the request's secondary limit.",
                    "secondary_value": secondary.get("value"),
                    "operator": secondary.get("operator"),
                    "limit": secondary.get("limit"),
                    "source_report_ids": list(secondary.get("source_report_ids") or []),
                }
        return None

    @staticmethod
    def _rank_value(
        placement: dict[str, Any], objective: str, basis: str
    ) -> Decimal | None:
        if objective == "net_value" and basis == "net_value_per_spend_dollar":
            metric = placement.get("efficiency_per_spend_dollar")
            if not isinstance(metric, dict) or metric.get("status") != "confirmed":
                return None
            return _decimal(metric.get("value"))
        primary = placement.get("primary")
        return _decimal(primary.get("value")) if isinstance(primary, dict) else None

    @staticmethod
    def _sort_key(candidate: dict[str, Any], objective: str, basis: str) -> tuple[Any, ...]:
        score: Decimal = candidate["rank_value"]
        placement = candidate["placement"]
        primary_value = _decimal((placement.get("primary") or {}).get("value")) or Decimal(0)
        efficiency_value = _decimal((placement.get("efficiency_per_spend_dollar") or {}).get("value")) or Decimal(0)
        if objective == "cost_per_outcome":
            return (score, -efficiency_value, candidate["ad_id"], candidate["scope_id"])
        if objective == "max_confirmed_outcomes":
            return (-score, -efficiency_value, candidate["ad_id"], candidate["scope_id"])
        if objective == "net_value":
            return (-score, -primary_value, candidate["ad_id"], candidate["scope_id"])
        return (candidate["ad_id"], candidate["scope_id"])

    @staticmethod
    def _applicable_limits(
        *,
        limits: list[dict[str, Any]],
        scope_id: str,
        ad_id: str,
        cutoff: date,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None, list[dict[str, Any]]]:
        applicable: list[dict[str, Any]] = []
        ignored: list[dict[str, Any]] = []
        for limit in limits:
            row_scope = str(limit.get("scope_id")) if limit.get("scope_id") is not None else None
            row_ad = str(limit.get("ad_id")) if limit.get("ad_id") is not None else None
            if row_scope not in (None, scope_id) or row_ad not in (None, ad_id):
                continue
            if limit.get("current_status") == "superseded":
                continue
            reported = _as_date(limit.get("reported_on"))
            effective = _as_date(limit.get("effective_on"))
            if reported is None or effective is None:
                return [], {
                    "reason": "ad_limit_date_missing_or_invalid",
                    "detail": "An applicable cap has no valid reported_on/effective_on date.",
                    "source_id": limit.get("limit_id"),
                }, ignored
            if reported > cutoff or effective > cutoff:
                ignored.append(
                    {
                        "source_id": limit.get("limit_id"),
                        "reason": "future_ad_limit_ignored",
                        "detail": "The ad limit was not both reported and effective by as_of, so it was not used.",
                    }
                )
                continue
            if limit.get("current_status") == "ambiguous":
                return [], {
                    "reason": "ambiguous_active_ad_limit",
                    "detail": "Several equally current ad limits exist; the cap cannot be chosen safely.",
                    "source_id": limit.get("limit_id"),
                }, ignored
            applicable.append(limit)
        return applicable, None, ignored

    @staticmethod
    def _capacity_issue(limits: list[dict[str, Any]]) -> dict[str, Any] | None:
        for limit in limits:
            if "remaining_capacity" not in limit:
                continue
            capacity_value = limit.get("remaining_capacity")
            if capacity_value is None or (isinstance(capacity_value, str) and not capacity_value.strip()):
                continue
            capacity = _decimal(capacity_value)
            if capacity is None or capacity < 0:
                return {
                    "reason": "remaining_capacity_unknown_or_invalid",
                    "detail": "A reported remaining_capacity value could not be interpreted safely.",
                    "source_id": limit.get("limit_id"),
                }
            if capacity == 0:
                return {
                    "reason": "remaining_capacity_zero",
                    "detail": "The applicable ad limit reports no remaining inventory/capacity.",
                    "source_id": limit.get("limit_id"),
                }
        return None

    @staticmethod
    def _allocation_detail(
        *,
        case_id: str,
        campaign_id: Any,
        rank: int,
        candidate: dict[str, Any],
        amount: Decimal,
        binding_caps: list[dict[str, Any]],
        objective: str,
        basis: str,
    ) -> dict[str, Any]:
        placement = candidate["placement"]
        scope = candidate["scope"]
        primary = dict(placement.get("primary") or {})
        secondary = dict(placement.get("secondary") or {})
        delivery_ids = _unique(placement.get("source_delivery_ids"))
        primary_reports = _unique(primary.get("source_report_ids"))
        secondary_reports = _unique(secondary.get("source_report_ids"))
        limit_ids = _unique([limit.get("limit_id") for limit in candidate["limits"]])
        metric_value = primary.get("value")
        if secondary.get("name"):
            reason = (
                f"Selected at objective rank {rank}: {objective}={metric_value} "
                f"({primary.get('status')}); secondary metric {secondary.get('name')} "
                "is confirmed and passes its limit."
            )
        else:
            reason = (
                f"Selected at objective rank {rank}: {objective}={metric_value} "
                f"({primary.get('status')}); the request specifies no secondary metric."
            )
        return {
            "campaign_id": campaign_id,
            "case_id": case_id,
            "ad_id": candidate["ad_id"],
            "ad_variant_id": candidate["ad_id"],
            "scope_id": candidate["scope_id"],
            "country": scope.get("country"),
            "region": scope.get("region"),
            "platform": scope.get("platform"),
            "placement": scope.get("placement") or scope.get("channel"),
            "channel": scope.get("channel"),
            "allocation_usd": _money(amount),
            "objective_metric": primary,
            "ranking_basis": basis,
            "ranking_value": _money(candidate["rank_value"]),
            "secondary_metric": secondary,
            "supporting_evidence_ids": {
                "scope_id": candidate["scope_id"],
                "ad_id": candidate["ad_id"],
                "delivery_ids": delivery_ids,
                "primary_report_ids": primary_reports,
                "secondary_report_ids": secondary_reports,
                "ad_limit_ids": limit_ids,
            },
            "binding_caps": binding_caps,
            "explanation": reason,
        }

    @staticmethod
    def _empty_result(
        *,
        case_id: str,
        campaign_id: Any,
        objective: str,
        basis: str,
        budget: Decimal | None,
        rejected: list[dict[str, Any]],
        evidence: dict[str, Any],
        metrics: dict[str, Any],
        allocation_status: str,
    ) -> dict[str, Any]:
        return {
            "case_id": case_id,
            "campaign_id": campaign_id,
            "as_of": evidence.get("as_of"),
            "objective": objective,
            "ranking_basis": basis,
            "allocation_status": allocation_status,
            "requested_budget_usd": _money(budget),
            "allocations": [],
            "allocation_details": [],
            "unallocated_budget_usd": _money(budget),
            "rejected_candidates": rejected,
            "budget_reconciliation": {
                "requested_budget_usd": _money(budget),
                "allocated_total_usd": 0,
                "unallocated_budget_usd": _money(budget),
                "reconciles": budget is not None,
            },
            "allocation_policy": {
                "method": "objective-ranked greedy fill",
                "tie_break": "ad_id ascending, then scope_id ascending",
            },
            "evidence_ids": dict(evidence.get("evidence_ids") or {}),
        }

