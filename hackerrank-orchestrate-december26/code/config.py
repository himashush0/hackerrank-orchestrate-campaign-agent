"""Portable paths and input file names for the campaign challenge."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_repo_root(repo_root: str | os.PathLike[str] | None = None) -> Path:
    """Return the checkout root, with optional argument/environment override."""
    if repo_root is not None:
        return Path(repo_root).expanduser().resolve()
    override = os.environ.get("CAMPAIGN_REPO_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


REPO_ROOT = resolve_repo_root()
CODE_DIR = Path(__file__).resolve().parent
DATASET_DIR = REPO_ROOT / "dataset"
SCORED_REQUESTS_CSV = DATASET_DIR / "marketing_requests.csv"
SAMPLE_REQUESTS_CSV = DATASET_DIR / "sample_marketing_requests.csv"
CAMPAIGN_BRIEFS_DIR = DATASET_DIR / "campaign_briefs"

# Logical database name -> supplied filename.
DATABASE_FILES = {
    "ab_tests": "ab_tests.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ads": "ads.sqlite",
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}

DATABASE_TABLES = {
    "ab_tests": "ab_tests",
    "ad_limits": "ad_limits",
    "ads": "ads",
    "case_scopes": "case_scopes",
    "delivery_report": "delivery_report",
    "outcome_reports": "outcome_reports",
    "secondary_reports": "secondary_reports",
    "video_segment_metrics": "video_segment_metrics",
}

REQUEST_COLUMNS = (
    "case_id",
    "campaign_id",
    "question",
    "as_of",
    "decision_deadline",
    "budget_usd",
    "objective",
    "success_event",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_metric",
    "secondary_operator",
    "secondary_limit_pct",
)
