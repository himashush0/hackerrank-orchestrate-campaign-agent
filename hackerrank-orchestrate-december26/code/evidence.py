"""Cutoff-aware evidence retrieval for the campaign challenge.

This module turns the raw records from :mod:`data_access` into a structured,
auditable view for one request. It does not rank ads, calculate performance
rates, recommend edits, or allocate budget.
"""

from __future__ import annotations

from datetime import date, datetime
import math
from numbers import Real
from pathlib import Path
from typing import Any, Iterable

from data_access import CampaignDataAccess


class EvidenceError(ValueError):
    """Raised when a request cannot be evaluated against a valid cutoff."""


def _records(value: Any) -> list[dict[str, Any]]:
    """Keep well-formed record dictionaries and tolerate malformed containers."""
    if not isinstance(value, (list, tuple)):
        return []
    return [dict(row) for row in value if isinstance(row, dict)]


def _date_value(value: Any) -> date | None:
    """Parse an ISO date or timestamp; return None for blanks and bad values."""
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
        # Challenge dates are ISO YYYY-MM-DD. Accept ISO timestamps too, but
        # validate the whole value rather than silently accepting a bad suffix.
        if len(text) == 10:
            return date.fromisoformat(text)
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        return None


def _date_is_after(value: Any, cutoff: date) -> bool:
    parsed = _date_value(value)
    return parsed is not None and parsed > cutoff


def _eligibility(value: Any) -> bool | None:
    """Convert common SQLite/CSV booleans without treating unknown as false."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Real) and math.isfinite(float(value)):
        if value == 1:
            return True
        if value == 0:
            return False
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "eligible"}:
            return True
        if normalized in {"0", "false", "no", "ineligible"}:
            return False
    return None


def _has_number(value: Any) -> bool:
    """Return whether a value is numeric, preserving zero as a real value."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return False
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _source_id(record: dict[str, Any], record_type: str) -> Any:
    id_columns = {
        "brief": "source_id",
        "scope": "scope_id",
        "ad": "ad_id",
        "delivery": "delivery_id",
        "limit": "limit_id",
        "outcome_report": "report_id",
        "secondary_report": "report_id",
        "comparison": "comparison_id",
        "video_segment": "segment_report_id",
    }
    return record.get(id_columns[record_type])


class EvidenceEngine:
    """Build cutoff-aware evidence from a ``CampaignDataAccess`` instance.

    Pass an existing data-access object for explicit lifetime management, or
    omit it to let the engine open and own its own read-only data connection.
    """

    def __init__(
        self,
        data_access: CampaignDataAccess | None = None,
        *,
        repo_root: str | Path | None = None,
    ) -> None:
        self._owns_data_access = data_access is None
        self.data_access = data_access or CampaignDataAccess(repo_root=repo_root)

    def __enter__(self) -> "EvidenceEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the data source only when this engine created it."""
        if self._owns_data_access:
            self.data_access.close()

    @staticmethod
    def _audit(
        audit: list[dict[str, Any]],
        *,
        record_type: str,
        source_id: Any,
        reason: str,
        detail: str,
        as_of: str,
        **metadata: Any,
    ) -> None:
        entry = {
            "record_type": record_type,
            "source_id": source_id,
            "reason": reason,
            "detail": detail,
            "as_of": as_of,
        }
        entry.update({key: value for key, value in metadata.items() if value is not None})
        audit.append(entry)

    @staticmethod
    def _filter_published_records(
        rows: Iterable[dict[str, Any]],
        *,
        record_type: str,
        id_column: str,
        cutoff: date,
        as_of: str,
        eligible_delivery_ids: set[str],
        delivery_exclusions: dict[str, str],
        audit: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        included: list[dict[str, Any]] = []
        for row in rows:
            source_id = row.get(id_column)
            delivery_id = row.get("delivery_id")
            if not delivery_id or delivery_id not in eligible_delivery_ids:
                reason = delivery_exclusions.get(str(delivery_id), "delivery_missing_or_unavailable")
                EvidenceEngine._audit(
                    audit,
                    record_type=record_type,
                    source_id=source_id,
                    reason=reason,
                    detail="The related delivery is not eligible evidence at this request cutoff.",
                    as_of=as_of,
                    delivery_id=delivery_id,
                )
                continue

            reported_on = row.get("reported_on")
            report_date = _date_value(reported_on)
            if report_date is None:
                EvidenceEngine._audit(
                    audit,
                    record_type=record_type,
                    source_id=source_id,
                    reason="missing_or_invalid_reported_on",
                    detail="The report has no valid publication date, so its availability cannot be established.",
                    as_of=as_of,
                    delivery_id=delivery_id,
                )
                continue
            if report_date > cutoff:
                EvidenceEngine._audit(
                    audit,
                    record_type=record_type,
                    source_id=source_id,
                    reason="reported_after_as_of",
                    detail="The record was published after the request cutoff and was excluded.",
                    as_of=as_of,
                    reported_on=reported_on,
                    delivery_id=delivery_id,
                )
                continue
            included.append(row)
        return included

    def get_case_evidence(
        self, case_id: str, *, sample: bool = False
    ) -> dict[str, Any] | None:
        """Return evidence available by the request's ``as_of`` date.

        ``None`` is returned for an unknown case. Report snapshots are selected
        independently for each delivery and measurement. A pending latest
        snapshot is retained for audit, but its metric values are withheld.
        """
        raw = self.data_access.get_case_evidence(case_id, sample=sample)
        if not isinstance(raw, dict):
            return None

        request = raw.get("request")
        if not isinstance(request, dict):
            return None
        as_of_value = request.get("as_of")
        cutoff = _date_value(as_of_value)
        if cutoff is None:
            raise EvidenceError(
                f"Request {case_id!r} has a missing or invalid as_of date: {as_of_value!r}"
            )
        as_of = cutoff.isoformat()
        campaign_id = request.get("campaign_id")
        audit: list[dict[str, Any]] = []

        brief = raw.get("campaign_brief")
        if not isinstance(brief, dict):
            brief = None
            self._audit(
                audit,
                record_type="campaign_brief",
                source_id=None,
                reason="missing_campaign_brief",
                detail="No campaign brief was linked to the request.",
                as_of=as_of,
            )
        else:
            brief = dict(brief)

        scopes = _records(raw.get("scopes"))
        eligible_scopes: list[dict[str, Any]] = []
        ineligible_scopes: list[dict[str, Any]] = []
        unknown_eligibility_scopes: list[dict[str, Any]] = []
        for scope in scopes:
            status = _eligibility(scope.get("eligible"))
            if status is True:
                eligible_scopes.append(scope)
            elif status is False:
                ineligible_scopes.append(scope)
                self._audit(
                    audit,
                    record_type="scope",
                    source_id=scope.get("scope_id"),
                    reason="scope_ineligible",
                    detail="Records from this scope are excluded from usable delivery evidence.",
                    as_of=as_of,
                )
            else:
                unknown_eligibility_scopes.append(scope)
                self._audit(
                    audit,
                    record_type="scope",
                    source_id=scope.get("scope_id"),
                    reason="scope_eligibility_missing_or_invalid",
                    detail="Scope eligibility is unknown, so its deliveries cannot be treated as eligible evidence.",
                    as_of=as_of,
                )
        if not scopes:
            self._audit(
                audit,
                record_type="scope",
                source_id=None,
                reason="missing_scope_records",
                detail="No scope records were linked to the request.",
                as_of=as_of,
            )

        ads = _records(raw.get("ads"))
        ad_by_id = {
            str(ad.get("ad_id")): ad for ad in ads if ad.get("ad_id") is not None
        }
        campaign_ad_ids = set(ad_by_id)
        eligible_scope_ids = {
            str(scope.get("scope_id"))
            for scope in eligible_scopes
            if scope.get("scope_id") is not None
        }
        known_scope_ids = {
            str(scope.get("scope_id"))
            for scope in scopes
            if scope.get("scope_id") is not None
        }

        all_deliveries = _records(raw.get("deliveries"))
        deliveries: list[dict[str, Any]] = []
        delivery_exclusions: dict[str, str] = {}
        for delivery in all_deliveries:
            delivery_id = delivery.get("delivery_id")
            delivery_key = str(delivery_id) if delivery_id is not None else ""
            scope_id = delivery.get("scope_id")
            scope_key = str(scope_id) if scope_id is not None else ""
            ad_id = delivery.get("ad_id")
            ad_key = str(ad_id) if ad_id is not None else ""

            if scope_key not in eligible_scope_ids:
                if scope_key in known_scope_ids:
                    reason = "delivery_in_ineligible_scope"
                    detail = "The delivery belongs to a scope marked ineligible for this request."
                else:
                    reason = "delivery_scope_missing_or_unknown"
                    detail = "The delivery has no matching scope record for this request."
                delivery_exclusions[delivery_key] = reason
                self._audit(
                    audit,
                    record_type="delivery",
                    source_id=delivery_id,
                    reason=reason,
                    detail=detail,
                    as_of=as_of,
                    scope_id=scope_id,
                )
                continue

            ad = ad_by_id.get(ad_key)
            if ad is None:
                delivery_exclusions[delivery_key] = "delivery_ad_missing_or_unknown"
                self._audit(
                    audit,
                    record_type="delivery",
                    source_id=delivery_id,
                    reason="delivery_ad_missing_or_unknown",
                    detail="The delivery's ad could not be verified against the campaign ad catalog.",
                    as_of=as_of,
                    ad_id=ad_id,
                )
                continue
            if campaign_id is None or str(ad.get("campaign_id")) != str(campaign_id):
                delivery_exclusions[delivery_key] = "delivery_campaign_mismatch"
                self._audit(
                    audit,
                    record_type="delivery",
                    source_id=delivery_id,
                    reason="delivery_campaign_mismatch",
                    detail="The delivery ad does not belong to the request's campaign.",
                    as_of=as_of,
                    ad_id=ad_id,
                    ad_campaign_id=ad.get("campaign_id"),
                )
                continue

            delivery_date = delivery.get("delivery_date")
            parsed_delivery_date = _date_value(delivery_date)
            if parsed_delivery_date is None:
                delivery_exclusions[delivery_key] = "missing_or_invalid_delivery_date"
                self._audit(
                    audit,
                    record_type="delivery",
                    source_id=delivery_id,
                    reason="missing_or_invalid_delivery_date",
                    detail="The delivery date cannot be checked against the request cutoff.",
                    as_of=as_of,
                    delivery_date=delivery_date,
                )
                continue
            if parsed_delivery_date > cutoff:
                delivery_exclusions[delivery_key] = "delivery_after_as_of"
                self._audit(
                    audit,
                    record_type="delivery",
                    source_id=delivery_id,
                    reason="delivery_after_as_of",
                    detail="The delivery happened after the request cutoff and was excluded.",
                    as_of=as_of,
                    delivery_date=delivery_date,
                )
                continue
            deliveries.append(delivery)

        eligible_delivery_ids = {
            str(row.get("delivery_id"))
            for row in deliveries
            if row.get("delivery_id") is not None
        }
        if not deliveries:
            self._audit(
                audit,
                record_type="delivery",
                source_id=None,
                reason="no_eligible_delivery_available",
                detail="No eligible, campaign-matched delivery was available by the cutoff.",
                as_of=as_of,
            )

        outcome_rows = self._filter_published_records(
            _records(raw.get("outcome_reports")),
            record_type="outcome_report",
            id_column="report_id",
            cutoff=cutoff,
            as_of=as_of,
            eligible_delivery_ids=eligible_delivery_ids,
            delivery_exclusions=delivery_exclusions,
            audit=audit,
        )
        secondary_rows = self._filter_published_records(
            _records(raw.get("secondary_reports")),
            record_type="secondary_report",
            id_column="report_id",
            cutoff=cutoff,
            as_of=as_of,
            eligible_delivery_ids=eligible_delivery_ids,
            delivery_exclusions=delivery_exclusions,
            audit=audit,
        )

        outcome_reports = self._select_snapshots(
            outcome_rows,
            group_columns=("delivery_id", "event", "measurement_definition"),
            record_type="outcome_report",
            cutoff=cutoff,
            as_of=as_of,
            audit=audit,
        )
        secondary_reports = self._select_snapshots(
            secondary_rows,
            group_columns=("delivery_id", "metric"),
            record_type="secondary_report",
            cutoff=cutoff,
            as_of=as_of,
            audit=audit,
        )

        # Add explicit unavailable records for the requested measures when a
        # delivery has no matching report as of the cutoff. This distinguishes
        # missing evidence from a measured zero without inventing values.
        requested_event = request.get("success_event")
        if requested_event:
            for delivery in deliveries:
                delivery_id = delivery.get("delivery_id")
                found = any(
                    row.get("delivery_id") == delivery_id
                    and row.get("event") == requested_event
                    for row in outcome_reports
                )
                if not found:
                    outcome_reports.append(
                        {
                            "report_id": None,
                            "source_ids": [],
                            "delivery_id": delivery_id,
                            "event": requested_event,
                            "measurement_definition": None,
                            "count": None,
                            "measurement_value": None,
                            "reported_on": None,
                            "settles_on": None,
                            "status": "unavailable",
                            "status_reason": "no_report_available_by_cutoff",
                        }
                    )
                    self._audit(
                        audit,
                        record_type="outcome_report",
                        source_id=None,
                        reason="missing_requested_outcome_report",
                        detail=f"No {requested_event!r} report was available for this delivery by the cutoff.",
                        as_of=as_of,
                        delivery_id=delivery_id,
                    )
        requested_secondary = request.get("secondary_metric")
        if requested_secondary:
            for delivery in deliveries:
                delivery_id = delivery.get("delivery_id")
                found = any(
                    row.get("delivery_id") == delivery_id
                    and row.get("metric") == requested_secondary
                    for row in secondary_reports
                )
                if not found:
                    secondary_reports.append(
                        {
                            "report_id": None,
                            "source_ids": [],
                            "delivery_id": delivery_id,
                            "metric": requested_secondary,
                            "numerator": None,
                            "denominator": None,
                            "reported_on": None,
                            "settles_on": None,
                            "status": "unavailable",
                            "status_reason": "no_report_available_by_cutoff",
                        }
                    )
                    self._audit(
                        audit,
                        record_type="secondary_report",
                        source_id=None,
                        reason="missing_requested_secondary_report",
                        detail=f"No {requested_secondary!r} report was available for this delivery by the cutoff.",
                        as_of=as_of,
                        delivery_id=delivery_id,
                    )

        ad_limits = self._select_limits(
            _records(raw.get("ad_limits")),
            cutoff=cutoff,
            as_of=as_of,
            eligible_scope_ids=eligible_scope_ids,
            known_scope_ids=known_scope_ids,
            campaign_ad_ids=campaign_ad_ids,
            audit=audit,
        )

        ab_rows = self._filter_published_records(
            _records(raw.get("ab_tests")),
            record_type="ab_comparison_arm",
            id_column="arm_id",
            cutoff=cutoff,
            as_of=as_of,
            eligible_delivery_ids=eligible_delivery_ids,
            delivery_exclusions=delivery_exclusions,
            audit=audit,
        )
        video_rows = self._filter_published_records(
            _records(raw.get("video_segment_metrics")),
            record_type="video_segment_metric",
            id_column="segment_report_id",
            cutoff=cutoff,
            as_of=as_of,
            eligible_delivery_ids=eligible_delivery_ids,
            delivery_exclusions=delivery_exclusions,
            audit=audit,
        )
        # Segment records are retained only as segment evidence. They are not
        # converted into campaign-level performance claims here.
        ab_tests = [dict(row) for row in ab_rows]
        video_segments = [dict(row) for row in video_rows]

        evidence_ids = self._evidence_ids(
            case_id=case_id,
            brief=brief,
            scopes=scopes,
            ads=ads,
            deliveries=deliveries,
            ad_limits=ad_limits,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            ab_tests=ab_tests,
            video_segments=video_segments,
            audit=audit,
        )
        audit.sort(
            key=lambda item: (
                str(item.get("record_type") or ""),
                str(item.get("source_id") or ""),
                str(item.get("reason") or ""),
            )
        )
        return {
            "case_id": case_id,
            "as_of": as_of,
            "request": dict(request),
            "campaign_brief": brief,
            "scopes": scopes,
            "eligible_scopes": eligible_scopes,
            "ineligible_scopes": ineligible_scopes,
            "unknown_eligibility_scopes": unknown_eligibility_scopes,
            "ads": ads,
            "deliveries": deliveries,
            "outcome_reports": outcome_reports,
            "secondary_reports": secondary_reports,
            "ad_limits": ad_limits,
            "ab_tests": ab_tests,
            "video_segment_metrics": video_segments,
            "audit_exclusions": audit,
            "evidence_ids": evidence_ids,
        }

    @staticmethod
    def _select_snapshots(
        rows: list[dict[str, Any]],
        *,
        group_columns: tuple[str, ...],
        record_type: str,
        cutoff: date,
        as_of: str,
        audit: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for row in rows:
            key = tuple(row.get(column) for column in group_columns)
            groups.setdefault(key, []).append(row)

        selected: list[dict[str, Any]] = []
        id_column = "report_id"
        value_columns = ("count",) if record_type == "outcome_report" else (
            "numerator",
            "denominator",
        )
        for key, candidates in groups.items():
            candidates_with_dates = [
                (row, _date_value(row.get("reported_on"))) for row in candidates
            ]
            candidates_with_dates = [
                (row, reported) for row, reported in candidates_with_dates if reported
            ]
            if not candidates_with_dates:
                continue
            latest_date = max(reported for _, reported in candidates_with_dates)
            latest = [
                row for row, reported in candidates_with_dates if reported == latest_date
            ]
            for row, reported in candidates_with_dates:
                if reported < latest_date:
                    EvidenceEngine._audit(
                        audit,
                        record_type=record_type,
                        source_id=row.get(id_column),
                        reason="superseded_snapshot",
                        detail="A later in-cutoff snapshot exists for the same measurement; snapshots are not added together.",
                        as_of=as_of,
                        reported_on=row.get("reported_on"),
                        selected_report_id=latest[0].get(id_column)
                        if len(latest) == 1
                        else None,
                    )

            if len(latest) > 1:
                ids = sorted(
                    {row.get(id_column) for row in latest if row.get(id_column) is not None}
                )
                merged = dict(latest[0])
                for column in value_columns:
                    merged[column] = None
                merged.update(
                    {
                        "report_id": ids[0] if len(ids) == 1 else None,
                        "source_ids": ids,
                        "measurement_value": None,
                        "status": "unavailable",
                        "status_reason": "ambiguous_latest_snapshot_date",
                    }
                )
                selected.append(merged)
                for row in latest:
                    EvidenceEngine._audit(
                        audit,
                        record_type=record_type,
                        source_id=row.get(id_column),
                        reason="ambiguous_latest_snapshot_date",
                        detail="Several latest snapshots share the same publication date; no arbitrary winner was chosen.",
                        as_of=as_of,
                        reported_on=row.get("reported_on"),
                    )
                continue

            row = dict(latest[0])
            report_id = row.get(id_column)
            row["source_ids"] = [report_id] if report_id is not None else []
            settlement_value = row.get("settles_on")
            settlement_date = _date_value(settlement_value)
            settlement_is_malformed = (
                settlement_value is not None
                and bool(str(settlement_value).strip())
                and settlement_date is None
            )
            settlement_pending = settlement_date is not None and settlement_date > cutoff

            if settlement_is_malformed:
                status = "unavailable"
                status_reason = "invalid_settles_on"
            elif settlement_pending:
                status = "pending"
                status_reason = "settlement_after_as_of"
            elif record_type == "outcome_report":
                status = "confirmed" if _has_number(row.get("count")) else "unavailable"
                status_reason = None if status == "confirmed" else "missing_outcome_count"
            else:
                denominator = row.get("denominator")
                numerator = row.get("numerator")
                if not _has_number(denominator):
                    status = "unavailable"
                    status_reason = "missing_secondary_denominator"
                elif float(denominator) <= 0:
                    status = "unavailable"
                    status_reason = "non_positive_secondary_denominator"
                elif not _has_number(numerator):
                    status = "unavailable"
                    status_reason = "missing_secondary_numerator"
                else:
                    status = "confirmed"
                    status_reason = None

            row["status"] = status
            row["status_reason"] = status_reason
            if record_type == "outcome_report":
                row["measurement_value"] = row.get("count") if status == "confirmed" else None
            else:
                row["measurement_value"] = None

            if status == "pending":
                # A report that has not settled by the cutoff must not expose
                # provisional metric values to downstream decision logic.
                for column in value_columns:
                    row[column] = None
                row["measurement_value"] = None
                EvidenceEngine._audit(
                    audit,
                    record_type=record_type,
                    source_id=report_id,
                    reason="settlement_after_as_of",
                    detail="The latest report was available, but its measurement had not settled by the cutoff; metric values were withheld.",
                    as_of=as_of,
                    reported_on=row.get("reported_on"),
                    settles_on=settlement_value,
                )
            elif status == "unavailable":
                EvidenceEngine._audit(
                    audit,
                    record_type=record_type,
                    source_id=report_id,
                    reason=status_reason or "measurement_unavailable",
                    detail="The selected report does not contain a usable measurement at the cutoff.",
                    as_of=as_of,
                    reported_on=row.get("reported_on"),
                )
            selected.append(row)

        selected.sort(
            key=lambda row: (
                str(row.get("delivery_id") or ""),
                str(row.get(group_columns[1]) or ""),
                str(row.get("measurement_definition") or ""),
            )
        )
        return selected

    @staticmethod
    def _select_limits(
        rows: list[dict[str, Any]],
        *,
        cutoff: date,
        as_of: str,
        eligible_scope_ids: set[str],
        known_scope_ids: set[str],
        campaign_ad_ids: set[str],
        audit: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        candidates: dict[tuple[str | None, str | None], list[dict[str, Any]]] = {}
        for row in rows:
            source_id = row.get("limit_id")
            scope_id = row.get("scope_id")
            ad_id = row.get("ad_id")
            scope_key = str(scope_id) if scope_id is not None else None
            ad_key = str(ad_id) if ad_id is not None else None

            if scope_key is not None and scope_key not in eligible_scope_ids:
                reason = "limit_scope_ineligible" if scope_key in known_scope_ids else "limit_scope_unknown"
                EvidenceEngine._audit(
                    audit,
                    record_type="ad_limit",
                    source_id=source_id,
                    reason=reason,
                    detail="The limit is not applicable to an eligible scope for this request.",
                    as_of=as_of,
                    scope_id=scope_id,
                )
                continue
            if ad_key is not None and ad_key not in campaign_ad_ids:
                EvidenceEngine._audit(
                    audit,
                    record_type="ad_limit",
                    source_id=source_id,
                    reason="limit_ad_not_in_campaign",
                    detail="The limit ad is not part of the request campaign's ad catalog.",
                    as_of=as_of,
                    ad_id=ad_id,
                )
                continue

            reported_on = row.get("reported_on")
            reported_date = _date_value(reported_on)
            if reported_date is None:
                EvidenceEngine._audit(
                    audit,
                    record_type="ad_limit",
                    source_id=source_id,
                    reason="missing_or_invalid_reported_on",
                    detail="The limit publication date cannot be verified.",
                    as_of=as_of,
                )
                continue
            if reported_date > cutoff:
                EvidenceEngine._audit(
                    audit,
                    record_type="ad_limit",
                    source_id=source_id,
                    reason="reported_after_as_of",
                    detail="The limit was reported after the request cutoff and was excluded.",
                    as_of=as_of,
                    reported_on=reported_on,
                )
                continue

            effective_on = row.get("effective_on")
            effective_date = _date_value(effective_on)
            if effective_date is None:
                EvidenceEngine._audit(
                    audit,
                    record_type="ad_limit",
                    source_id=source_id,
                    reason="missing_or_invalid_effective_on",
                    detail="The limit has no valid effective date and cannot be applied safely.",
                    as_of=as_of,
                    reported_on=reported_on,
                )
                continue
            if effective_date > cutoff:
                EvidenceEngine._audit(
                    audit,
                    record_type="ad_limit",
                    source_id=source_id,
                    reason="effective_after_as_of",
                    detail="The limit was not yet effective at the request cutoff.",
                    as_of=as_of,
                    reported_on=reported_on,
                    effective_on=effective_on,
                )
                continue

            key = (scope_key, ad_key)
            candidates.setdefault(key, []).append(row)

        selected: list[dict[str, Any]] = []
        for key, versions in candidates.items():
            ranked: list[tuple[date, date, dict[str, Any]]] = []
            for row in versions:
                # Both dates have already been validated above.
                ranked.append(
                    (
                        _date_value(row.get("effective_on")),  # type: ignore[arg-type]
                        _date_value(row.get("reported_on")),  # type: ignore[arg-type]
                        row,
                    )
                )
            latest_rank = max((effective, reported) for effective, reported, _ in ranked)
            latest = [
                row for effective, reported, row in ranked
                if (effective, reported) == latest_rank
            ]
            for effective, reported, row in ranked:
                if (effective, reported) < latest_rank:
                    EvidenceEngine._audit(
                        audit,
                        record_type="ad_limit",
                        source_id=row.get("limit_id"),
                        reason="superseded_limit",
                        detail="A newer effective in-cutoff limit exists for this scope/ad pair.",
                        as_of=as_of,
                        reported_on=row.get("reported_on"),
                        effective_on=row.get("effective_on"),
                    )
            if len(latest) > 1:
                for row in latest:
                    current = dict(row)
                    current["current_status"] = "ambiguous"
                    current["source_ids"] = [row.get("limit_id")] if row.get("limit_id") else []
                    selected.append(current)
                    EvidenceEngine._audit(
                        audit,
                        record_type="ad_limit",
                        source_id=row.get("limit_id"),
                        reason="ambiguous_latest_limit",
                        detail="Several latest limits have the same effective and report dates; all are retained for review.",
                        as_of=as_of,
                        reported_on=row.get("reported_on"),
                        effective_on=row.get("effective_on"),
                    )
            else:
                current = dict(latest[0])
                current["current_status"] = "current"
                current["source_ids"] = [current.get("limit_id")] if current.get("limit_id") else []
                selected.append(current)
        selected.sort(key=lambda row: (str(row.get("scope_id") or ""), str(row.get("ad_id") or "")))
        return selected

    @staticmethod
    def _evidence_ids(
        *,
        case_id: str,
        brief: dict[str, Any] | None,
        scopes: list[dict[str, Any]],
        ads: list[dict[str, Any]],
        deliveries: list[dict[str, Any]],
        ad_limits: list[dict[str, Any]],
        outcome_reports: list[dict[str, Any]],
        secondary_reports: list[dict[str, Any]],
        ab_tests: list[dict[str, Any]],
        video_segments: list[dict[str, Any]],
        audit: list[dict[str, Any]],
    ) -> dict[str, list[Any]]:
        def unique(values: Iterable[Any]) -> list[Any]:
            return sorted({value for value in values if value is not None}, key=str)

        outcome_ids = [
            source_id
            for row in outcome_reports
            for source_id in (row.get("source_ids") or [])
        ]
        secondary_ids = [
            source_id
            for row in secondary_reports
            for source_id in (row.get("source_ids") or [])
        ]
        excluded_ids = [row.get("source_id") for row in audit]
        result = {
            "case_ids": [case_id],
            "brief_source_ids": [brief.get("source_id")] if brief else [],
            "scope_ids": unique(row.get("scope_id") for row in scopes),
            "ad_ids": unique(row.get("ad_id") for row in ads),
            "delivery_ids": unique(row.get("delivery_id") for row in deliveries),
            "outcome_report_ids": unique(outcome_ids),
            "secondary_report_ids": unique(secondary_ids),
            "ad_limit_ids": unique(row.get("limit_id") for row in ad_limits),
            "comparison_ids": unique(row.get("comparison_id") for row in ab_tests),
            "arm_ids": unique(row.get("arm_id") for row in ab_tests),
            "video_segment_report_ids": unique(
                row.get("segment_report_id") for row in video_segments
            ),
            "excluded_record_ids": unique(excluded_ids),
        }
        result["all_source_ids"] = unique(
            value for ids in result.values() for value in ids
        )
        return result

