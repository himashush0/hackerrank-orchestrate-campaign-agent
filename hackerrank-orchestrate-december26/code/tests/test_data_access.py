from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATABASE_FILES
from data_access import CampaignDataAccess, DataAccessError, _read_csv_records


def test_all_databases_open_and_have_expected_tables() -> None:
    with CampaignDataAccess() as data:
        assert set(data.database_names) == set(DATABASE_FILES)
        for name in DATABASE_FILES:
            assert data._connection(name).execute("SELECT 1").fetchone()[0] == 1


def test_scored_and_sample_requests_are_looked_up_separately() -> None:
    with CampaignDataAccess() as data:
        sample = data.get_sample_request("case_01")
        assert sample is not None
        assert sample["case_id"] == "case_01"
        assert sample["campaign_id"]

        scored_ids = {row["case_id"] for row in data.iter_requests()}
        assert len(scored_ids) == len(data.scored_requests)
        assert data.get_scored_request(next(iter(scored_ids))) is not None
        assert data.get_request("missing-case-id") is None


def test_scope_delivery_and_ad_relationships_resolve() -> None:
    with CampaignDataAccess() as data:
        scopes = data.get_scopes(case_id="case_01")
        assert scopes
        scope_ids = {scope["scope_id"] for scope in scopes}

        deliveries = data.get_deliveries(case_id="case_01")
        assert deliveries
        for delivery in deliveries:
            assert delivery["scope_id"] in scope_ids
            assert data.get_scope(delivery["scope_id"]) is not None
            ad = data.get_ad(delivery["ad_id"])
            assert ad is not None
            assert ad["ad_id"] == delivery["ad_id"]


def test_delivery_linked_lookups_preserve_evidence_ids() -> None:
    with CampaignDataAccess() as data:
        evidence = data.get_case_evidence("case_01", sample=True)
        assert evidence is not None
        assert evidence["outcome_reports"]
        assert evidence["secondary_reports"]
        assert evidence["ad_limits"]
        assert evidence["ab_tests"]
        assert evidence["video_segment_metrics"]

        first_delivery = evidence["deliveries"][0]
        delivery_id = first_delivery["delivery_id"]
        assert data.get_delivery(delivery_id) == first_delivery
        assert data.get_outcome_reports(delivery_id=delivery_id)
        assert data.get_secondary_reports(delivery_id=delivery_id)
        assert data.get_ab_tests(delivery_id=delivery_id)

        for record in evidence["outcome_reports"]:
            assert record["report_id"] in evidence["evidence_ids"]["outcome_report_ids"]
        for record in evidence["video_segment_metrics"]:
            assert (
                record["segment_report_id"]
                in evidence["evidence_ids"]["video_segment_report_ids"]
            )


def test_campaign_brief_is_available_for_a_sample_case() -> None:
    with CampaignDataAccess() as data:
        request = data.get_sample_request("case_01")
        assert request is not None
        brief = data.get_campaign_brief(campaign_id=request["campaign_id"])
        assert brief is not None
        assert brief["source_id"].startswith("campaign_briefs/")
        assert brief["text"].strip()
        assert (data.dataset_dir / brief["source_id"]).is_file()

        client_campaign_ids = {
            row["campaign_id"] for row in data.get_ads(ad_source="campaign")
        }
        assert client_campaign_ids
        assert all(
            data.get_campaign_brief(campaign_id=campaign_id) is not None
            for campaign_id in client_campaign_ids
        )


def test_missing_ids_return_none_or_empty_lists() -> None:
    with CampaignDataAccess() as data:
        assert data.get_scope("missing-scope") is None
        assert data.get_ad("missing-ad") is None
        assert data.get_delivery("missing-delivery") is None
        assert data.get_ad_limit("missing-limit") is None
        assert data.get_scopes(scope_id="missing-scope") == []
        assert data.get_ads(ad_id="missing-ad") == []
        assert data.get_deliveries(delivery_id="missing-delivery") == []
        assert data.get_outcome_reports(report_id="missing-report") == []
        assert data.get_secondary_reports(report_id="missing-report") == []
        assert data.get_ab_tests(comparison_id="missing-comparison") == []
        assert (
            data.get_video_segment_metrics(
                segment_report_id="missing-segment-report"
            )
            == []
        )
        assert data.get_campaign_brief(campaign_id="missing-campaign") is None


def test_source_sqlite_connections_are_read_only() -> None:
    with CampaignDataAccess() as data:
        for name in DATABASE_FILES:
            connection = data._connection(name)
            assert connection.execute("PRAGMA query_only").fetchone()[0] == 1
            with pytest.raises(sqlite3.OperationalError):
                connection.execute("CREATE TABLE _read_only_probe (value INTEGER)")


def test_malformed_csv_fails_with_a_clear_data_access_error(
    tmp_path: Path,
) -> None:
    malformed = tmp_path / "malformed.csv"
    malformed.write_text(
        '"case_id,campaign_id\n"unterminated,record\n',
        encoding="utf-8",
        newline="",
    )
    with pytest.raises(DataAccessError, match="Could not parse CSV"):
        _read_csv_records(malformed)
