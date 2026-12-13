"""Read-only access to challenge CSV, SQLite, and campaign brief inputs.

This module retrieves source records only. It does not apply as_of filtering,
calculate performance metrics, choose allocations, or write files. Returned
dictionaries retain the source IDs used later for evidence citations.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Sequence

import pandas as pd

from config import (
    CAMPAIGN_BRIEFS_DIR,
    DATABASE_FILES,
    DATABASE_TABLES,
    REQUEST_COLUMNS,
    SAMPLE_REQUESTS_CSV,
    SCORED_REQUESTS_CSV,
    resolve_repo_root,
)


class DataAccessError(RuntimeError):
    """Raised when a source file cannot be read safely or has invalid shape."""


def _as_values(value: Any) -> list[Any] | None:
    """Normalize a scalar or collection into a list; None means no filter."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        return [value]
    return [item for item in value if item is not None]


def _intersect_values(
    left: list[Any] | None, right: list[Any] | None
) -> list[Any] | None:
    if left is None:
        return right
    if right is None:
        return left
    right_values = set(right)
    return [item for item in left if item in right_values]


def _clean_csv_value(value: Any) -> Any:
    """Convert pandas missing scalars and blank cells to Python None."""
    if value is None or value is pd.NA:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    """Read a request CSV with structural checks and explicit null handling."""
    if not path.is_file():
        raise DataAccessError(f"Required CSV does not exist: {path}")

    # Catch malformed quoting and rows with a different number of fields
    # before pandas loads the records.
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, None)
            if not header:
                raise DataAccessError(f"CSV is empty or has no header: {path}")
            if len(header) != len(set(header)):
                raise DataAccessError(f"CSV contains duplicate column names: {path}")
            missing = [column for column in REQUEST_COLUMNS if column not in header]
            if missing:
                raise DataAccessError(
                    f"CSV is missing required columns {missing}: {path}"
                )
            for record_number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise DataAccessError(
                        f"Malformed CSV record {record_number} in {path}: "
                        f"expected {len(header)} fields, found {len(row)}"
                    )
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataAccessError(f"Could not parse CSV {path}: {exc}") from exc

    try:
        frame = pd.read_csv(
            path,
            dtype="string",
            encoding="utf-8-sig",
            keep_default_na=False,
            na_filter=False,
            on_bad_lines="error",
        )
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as exc:
        raise DataAccessError(f"Could not load CSV {path}: {exc}") from exc

    records: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    for row_number, raw_record in enumerate(frame.to_dict(orient="records"), start=2):
        record = {key: _clean_csv_value(value) for key, value in raw_record.items()}
        case_id = record.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise DataAccessError(
                f"Missing case_id in CSV record {row_number} of {path}"
            )
        if case_id in seen_case_ids:
            raise DataAccessError(f"Duplicate case_id {case_id!r} in {path}")
        seen_case_ids.add(case_id)
        records.append(record)
    return records


class CampaignDataAccess:
    """Load and query the supplied challenge evidence without modifying it."""

    def __init__(self, repo_root: str | Path | None = None) -> None:
        self.repo_root = resolve_repo_root(repo_root)
        self.dataset_dir = self.repo_root / "dataset"
        self.scored_requests_path = self.dataset_dir / SCORED_REQUESTS_CSV.name
        self.sample_requests_path = self.dataset_dir / SAMPLE_REQUESTS_CSV.name
        self.briefs_dir = self.dataset_dir / CAMPAIGN_BRIEFS_DIR.name
        self.database_paths = {
            name: self.dataset_dir / filename
            for name, filename in DATABASE_FILES.items()
        }
        self._connections: dict[str, sqlite3.Connection] = {}
        self._closed = False

        try:
            self._scored_requests = _read_csv_records(self.scored_requests_path)
            self._sample_requests = _read_csv_records(self.sample_requests_path)
            self._scored_by_id = {
                record["case_id"]: record for record in self._scored_requests
            }
            self._sample_by_id = {
                record["case_id"]: record for record in self._sample_requests
            }
            self._briefs = self._load_briefs()
            self._open_databases()
            self._campaign_brands = self._load_campaign_brands()
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "CampaignDataAccess":
        if self._closed:
            raise DataAccessError("This CampaignDataAccess instance is closed.")
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close every SQLite connection; safe to call more than once."""
        for connection in self._connections.values():
            try:
                connection.close()
            except sqlite3.Error:
                pass
        self._connections.clear()
        self._closed = True

    @property
    def database_names(self) -> tuple[str, ...]:
        return tuple(self._connections)

    @property
    def scored_requests(self) -> list[dict[str, Any]]:
        return [dict(record) for record in self._scored_requests]

    @property
    def sample_requests(self) -> list[dict[str, Any]]:
        return [dict(record) for record in self._sample_requests]

    def iter_requests(self, sample: bool = False) -> Iterable[dict[str, Any]]:
        """Iterate scored requests by default, or sample requests explicitly."""
        source = self._sample_requests if sample else self._scored_requests
        for record in source:
            yield dict(record)

    def get_request(
        self, case_id: str, *, sample: bool = False
    ) -> dict[str, Any] | None:
        """Get one request; the scored CSV is the default source."""
        index = self._sample_by_id if sample else self._scored_by_id
        record = index.get(case_id)
        return dict(record) if record is not None else None

    def get_scored_request(self, case_id: str) -> dict[str, Any] | None:
        return self.get_request(case_id, sample=False)

    def get_sample_request(self, case_id: str) -> dict[str, Any] | None:
        return self.get_request(case_id, sample=True)

    def _load_briefs(self) -> dict[str, dict[str, str]]:
        if not self.briefs_dir.is_dir():
            raise DataAccessError(
                f"Campaign briefs directory is missing: {self.briefs_dir}"
            )
        briefs: dict[str, dict[str, str]] = {}
        try:
            for path in sorted(self.briefs_dir.glob("*.md")):
                content = path.read_text(encoding="utf-8-sig")
                source_id = path.relative_to(self.dataset_dir).as_posix()
                briefs[path.name] = {
                    "brief_id": path.stem,
                    "filename": path.name,
                    "source_id": source_id,
                    "text": content,
                }
        except (OSError, UnicodeError) as exc:
            raise DataAccessError(f"Could not load campaign brief: {exc}") from exc
        if not briefs:
            raise DataAccessError(
                f"No Markdown campaign briefs found in {self.briefs_dir}"
            )
        return briefs

    def _open_databases(self) -> None:
        for name, path in self.database_paths.items():
            if not path.is_file():
                raise DataAccessError(f"Required SQLite database is missing: {path}")
            try:
                uri = f"{path.resolve().as_uri()}?mode=ro"
                connection = sqlite3.connect(
                    uri, uri=True, isolation_level=None, timeout=5
                )
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA query_only = ON")
                table_name = DATABASE_TABLES[name]
                found = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table_name,),
                ).fetchone()
                if found is None:
                    connection.close()
                    raise DataAccessError(
                        f"Expected table {table_name!r} is missing from {path}"
                    )
                self._connections[name] = connection
            except DataAccessError:
                raise
            except sqlite3.Error as exc:
                raise DataAccessError(
                    f"Could not open SQLite database read-only at {path}: {exc}"
                ) from exc
        if len(self._connections) != len(DATABASE_FILES):
            raise DataAccessError("Not all supplied SQLite databases were opened.")

    def _connection(self, database: str) -> sqlite3.Connection:
        if self._closed:
            raise DataAccessError("This CampaignDataAccess instance is closed.")
        try:
            return self._connections[database]
        except KeyError as exc:
            raise DataAccessError(f"Unknown or unopened database: {database}") from exc

    def _query(
        self,
        database: str,
        table: str,
        conditions: Sequence[str] = (),
        parameters: Sequence[Any] = (),
        order_by: str | None = None,
    ) -> list[dict[str, Any]]:
        # Table/column names are constants in this module; values are bound.
        sql = f'SELECT * FROM "{table}"'
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        if order_by:
            sql += f" ORDER BY {order_by}"
        try:
            cursor = self._connection(database).execute(sql, tuple(parameters))
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as exc:
            raise DataAccessError(
                f"Could not query {database}.{table}: {exc}"
            ) from exc

    @staticmethod
    def _add_values_filter(
        column: str,
        value: Any,
        conditions: list[str],
        parameters: list[Any],
    ) -> None:
        values = _as_values(value)
        if values is None:
            return
        if not values:
            conditions.append("0")
            return
        if len(values) == 1:
            conditions.append(f'"{column}" = ?')
            parameters.append(values[0])
        else:
            placeholders = ", ".join("?" for _ in values)
            conditions.append(f'"{column}" IN ({placeholders})')
            parameters.extend(values)

    @staticmethod
    def _normalise_brand_keys(brand: str) -> set[str]:
        candidates = {brand, brand.replace("&", "and")}
        return {
            re.sub(r"[^a-z0-9]", "", candidate.casefold())
            for candidate in candidates
        }

    def _load_campaign_brands(self) -> dict[str, str]:
        rows = self._query(
            "ads",
            "ads",
            conditions=['"ad_source" = ?'],
            parameters=("campaign",),
            order_by="campaign_id, ad_id",
        )
        brand_sets: dict[str, set[str]] = {}
        for row in rows:
            campaign_id, brand = row.get("campaign_id"), row.get("brand")
            if campaign_id and brand:
                brand_sets.setdefault(campaign_id, set()).add(brand)
        return {
            campaign_id: next(iter(brands))
            for campaign_id, brands in brand_sets.items()
            if len(brands) == 1
        }

    def get_campaign_brief(
        self, campaign_id: str | None = None, *, brand: str | None = None
    ) -> dict[str, str] | None:
        """Find a brief by campaign ID or brand; return None if unresolved."""
        selected_brand = brand
        if campaign_id is not None:
            selected_brand = self._campaign_brands.get(campaign_id)
        if not selected_brand:
            return None
        keys = self._normalise_brand_keys(selected_brand)
        matches = [
            brief
            for filename, brief in self._briefs.items()
            if re.sub(r"[^a-z0-9]", "", Path(filename).stem.casefold()) in keys
        ]
        if len(matches) != 1:
            return None
        result = dict(matches[0])
        result["brand"] = selected_brand
        return result

    def get_briefs(self) -> list[dict[str, str]]:
        return [dict(brief) for brief in self._briefs.values()]

    def get_scopes(
        self,
        *,
        case_id: str | None = None,
        scope_id: str | Sequence[str] | None = None,
        eligible_only: bool = False,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        parameters: list[Any] = []
        self._add_values_filter("case_id", case_id, conditions, parameters)
        self._add_values_filter("scope_id", scope_id, conditions, parameters)
        if eligible_only:
            conditions.append('"eligible" = 1')
        return self._query(
            "case_scopes", "case_scopes", conditions, parameters, "scope_id"
        )

    def get_scope(self, scope_id: str) -> dict[str, Any] | None:
        rows = self.get_scopes(scope_id=scope_id)
        return rows[0] if rows else None

    def get_ads(
        self,
        *,
        campaign_id: str | Sequence[str] | None = None,
        ad_id: str | Sequence[str] | None = None,
        ad_source: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        parameters: list[Any] = []
        self._add_values_filter("campaign_id", campaign_id, conditions, parameters)
        self._add_values_filter("ad_id", ad_id, conditions, parameters)
        self._add_values_filter("ad_source", ad_source, conditions, parameters)
        return self._query("ads", "ads", conditions, parameters, "campaign_id, ad_id")

    def get_ad(self, ad_id: str) -> dict[str, Any] | None:
        rows = self.get_ads(ad_id=ad_id)
        return rows[0] if rows else None

    def get_deliveries(
        self,
        *,
        delivery_id: str | Sequence[str] | None = None,
        case_id: str | None = None,
        scope_id: str | Sequence[str] | None = None,
        ad_id: str | Sequence[str] | None = None,
        campaign_id: str | Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        scope_values = _as_values(scope_id)
        if case_id is not None:
            case_scope_ids = [
                row["scope_id"] for row in self.get_scopes(case_id=case_id)
            ]
            if not case_scope_ids:
                return []
            scope_values = _intersect_values(case_scope_ids, scope_values)

        ad_values = _as_values(ad_id)
        if campaign_id is not None:
            campaign_ad_ids = [
                row["ad_id"] for row in self.get_ads(campaign_id=campaign_id)
            ]
            if not campaign_ad_ids:
                return []
            ad_values = _intersect_values(campaign_ad_ids, ad_values)

        conditions: list[str] = []
        parameters: list[Any] = []
        self._add_values_filter("delivery_id", delivery_id, conditions, parameters)
        self._add_values_filter("scope_id", scope_values, conditions, parameters)
        self._add_values_filter("ad_id", ad_values, conditions, parameters)
        return self._query(
            "delivery_report",
            "delivery_report",
            conditions,
            parameters,
            "delivery_date, delivery_id",
        )

    def get_delivery(self, delivery_id: str) -> dict[str, Any] | None:
        rows = self.get_deliveries(delivery_id=delivery_id)
        return rows[0] if rows else None

    def get_ad_limits(
        self,
        *,
        limit_id: str | Sequence[str] | None = None,
        case_id: str | None = None,
        scope_id: str | Sequence[str] | None = None,
        ad_id: str | Sequence[str] | None = None,
        campaign_id: str | Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        scope_values = _as_values(scope_id)
        if case_id is not None:
            case_scope_ids = [
                row["scope_id"] for row in self.get_scopes(case_id=case_id)
            ]
            if not case_scope_ids:
                return []
            scope_values = _intersect_values(case_scope_ids, scope_values)

        ad_values = _as_values(ad_id)
        if campaign_id is not None:
            campaign_ad_ids = [
                row["ad_id"] for row in self.get_ads(campaign_id=campaign_id)
            ]
            if not campaign_ad_ids:
                return []
            ad_values = _intersect_values(campaign_ad_ids, ad_values)

        conditions: list[str] = []
        parameters: list[Any] = []
        self._add_values_filter("limit_id", limit_id, conditions, parameters)
        self._add_values_filter("scope_id", scope_values, conditions, parameters)
        self._add_values_filter("ad_id", ad_values, conditions, parameters)
        return self._query(
            "ad_limits", "ad_limits", conditions, parameters, "reported_on, limit_id"
        )

    def get_ad_limit(self, limit_id: str) -> dict[str, Any] | None:
        rows = self.get_ad_limits(limit_id=limit_id)
        return rows[0] if rows else None

    def _related_delivery_ids(
        self,
        *,
        delivery_id: str | Sequence[str] | None,
        case_id: str | None,
        scope_id: str | Sequence[str] | None,
        ad_id: str | Sequence[str] | None,
        campaign_id: str | Sequence[str] | None,
    ) -> list[str] | None:
        has_indirect_filter = any(
            value is not None
            for value in (case_id, scope_id, ad_id, campaign_id)
        )
        if not has_indirect_filter and delivery_id is None:
            return None
        if has_indirect_filter:
            rows = self.get_deliveries(
                case_id=case_id,
                scope_id=scope_id,
                ad_id=ad_id,
                campaign_id=campaign_id,
            )
            found = {row["delivery_id"] for row in rows}
        else:
            found = set()
        requested = _as_values(delivery_id)
        if requested is not None:
            found = (
                found.intersection(requested)
                if has_indirect_filter
                else set(requested)
            )
        return sorted(found)

    def _get_delivery_linked_rows(
        self,
        database: str,
        table: str,
        *,
        record_id_column: str | None = None,
        record_id: str | None = None,
        delivery_id: str | Sequence[str] | None = None,
        case_id: str | None = None,
        scope_id: str | Sequence[str] | None = None,
        ad_id: str | Sequence[str] | None = None,
        campaign_id: str | Sequence[str] | None = None,
        extra_column: str | None = None,
        extra_value: str | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        parameters: list[Any] = []
        if record_id_column is not None:
            self._add_values_filter(
                record_id_column, record_id, conditions, parameters
            )
        if extra_column is not None:
            self._add_values_filter(extra_column, extra_value, conditions, parameters)

        delivery_ids = self._related_delivery_ids(
            delivery_id=delivery_id,
            case_id=case_id,
            scope_id=scope_id,
            ad_id=ad_id,
            campaign_id=campaign_id,
        )
        self._add_values_filter("delivery_id", delivery_ids, conditions, parameters)
        return self._query(
            database, table, conditions, parameters, "reported_on, delivery_id"
        )

    def get_outcome_reports(
        self,
        *,
        report_id: str | None = None,
        delivery_id: str | Sequence[str] | None = None,
        case_id: str | None = None,
        scope_id: str | Sequence[str] | None = None,
        ad_id: str | Sequence[str] | None = None,
        campaign_id: str | Sequence[str] | None = None,
        event: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._get_delivery_linked_rows(
            "outcome_reports",
            "outcome_reports",
            record_id_column="report_id",
            record_id=report_id,
            delivery_id=delivery_id,
            case_id=case_id,
            scope_id=scope_id,
            ad_id=ad_id,
            campaign_id=campaign_id,
            extra_column="event",
            extra_value=event,
        )

    def get_secondary_reports(
        self,
        *,
        report_id: str | None = None,
        delivery_id: str | Sequence[str] | None = None,
        case_id: str | None = None,
        scope_id: str | Sequence[str] | None = None,
        ad_id: str | Sequence[str] | None = None,
        campaign_id: str | Sequence[str] | None = None,
        metric: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._get_delivery_linked_rows(
            "secondary_reports",
            "secondary_reports",
            record_id_column="report_id",
            record_id=report_id,
            delivery_id=delivery_id,
            case_id=case_id,
            scope_id=scope_id,
            ad_id=ad_id,
            campaign_id=campaign_id,
            extra_column="metric",
            extra_value=metric,
        )

    def get_ab_tests(
        self,
        *,
        comparison_id: str | None = None,
        arm_id: str | None = None,
        delivery_id: str | Sequence[str] | None = None,
        case_id: str | None = None,
        scope_id: str | Sequence[str] | None = None,
        ad_id: str | Sequence[str] | None = None,
        campaign_id: str | Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        parameters: list[Any] = []
        self._add_values_filter("comparison_id", comparison_id, conditions, parameters)
        self._add_values_filter("arm_id", arm_id, conditions, parameters)
        delivery_ids = self._related_delivery_ids(
            delivery_id=delivery_id,
            case_id=case_id,
            scope_id=scope_id,
            ad_id=ad_id,
            campaign_id=campaign_id,
        )
        self._add_values_filter("delivery_id", delivery_ids, conditions, parameters)
        return self._query(
            "ab_tests",
            "ab_tests",
            conditions,
            parameters,
            "comparison_id, arm_id, delivery_id",
        )

    def get_video_segment_metrics(
        self,
        *,
        segment_report_id: str | None = None,
        delivery_id: str | Sequence[str] | None = None,
        case_id: str | None = None,
        scope_id: str | Sequence[str] | None = None,
        ad_id: str | Sequence[str] | None = None,
        campaign_id: str | Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        conditions: list[str] = []
        parameters: list[Any] = []
        self._add_values_filter(
            "segment_report_id", segment_report_id, conditions, parameters
        )
        delivery_ids = self._related_delivery_ids(
            delivery_id=delivery_id,
            case_id=case_id,
            scope_id=scope_id,
            ad_id=ad_id,
            campaign_id=campaign_id,
        )
        self._add_values_filter("delivery_id", delivery_ids, conditions, parameters)
        return self._query(
            "video_segment_metrics",
            "video_segment_metrics",
            conditions,
            parameters,
            "reported_on, delivery_id, segment_start_ms",
        )

    @staticmethod
    def media_paths(media_path: Any) -> list[str]:
        """Split a catalog path, including newline-separated carousel paths."""
        if not isinstance(media_path, str) or not media_path.strip():
            return []
        return [
            part.strip().replace("\\", "/")
            for part in media_path.splitlines()
            if part.strip()
        ]

    def get_case_evidence(
        self, case_id: str, *, sample: bool = False
    ) -> dict[str, Any] | None:
        """Return raw records connected to one case, without cutoff filtering."""
        request = self.get_request(case_id, sample=sample)
        if request is None:
            return None
        campaign_id = request.get("campaign_id")
        scopes = self.get_scopes(case_id=case_id)
        ads = self.get_ads(campaign_id=campaign_id) if campaign_id else []
        deliveries = self.get_deliveries(case_id=case_id)
        outcome_reports = self.get_outcome_reports(case_id=case_id)
        secondary_reports = self.get_secondary_reports(case_id=case_id)
        ad_limits = self.get_ad_limits(case_id=case_id)
        ab_tests = self.get_ab_tests(case_id=case_id)
        video_segments = self.get_video_segment_metrics(case_id=case_id)
        brief = self.get_campaign_brief(campaign_id=campaign_id)

        evidence_ids = {
            "brief_sources": [brief["source_id"]] if brief else [],
            "scope_ids": sorted({row["scope_id"] for row in scopes}),
            "ad_ids": sorted(
                {row["ad_id"] for row in ads}
                | {row["ad_id"] for row in deliveries if row.get("ad_id")}
            ),
            "delivery_ids": sorted({row["delivery_id"] for row in deliveries}),
            "ad_limit_ids": sorted({row["limit_id"] for row in ad_limits}),
            "outcome_report_ids": sorted(
                {row["report_id"] for row in outcome_reports}
            ),
            "secondary_report_ids": sorted(
                {row["report_id"] for row in secondary_reports}
            ),
            "comparison_ids": sorted({row["comparison_id"] for row in ab_tests}),
            "arm_ids": sorted({row["arm_id"] for row in ab_tests}),
            "video_segment_report_ids": sorted(
                {row["segment_report_id"] for row in video_segments}
            ),
        }
        return {
            "request": request,
            "campaign_brief": brief,
            "scopes": scopes,
            "eligible_scopes": [
                row for row in scopes if row.get("eligible") == 1
            ],
            "ads": ads,
            "deliveries": deliveries,
            "outcome_reports": outcome_reports,
            "secondary_reports": secondary_reports,
            "ad_limits": ad_limits,
            "ab_tests": ab_tests,
            "video_segment_metrics": video_segments,
            "evidence_ids": evidence_ids,
        }
