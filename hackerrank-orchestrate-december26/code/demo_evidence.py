"""Print an auditable evidence summary without making campaign decisions."""

from __future__ import annotations

import argparse
import json
import sys

from data_access import CampaignDataAccess
from evidence import EvidenceEngine


def _print_section(title: str, value: object) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def main() -> int:
    # Campaign copy includes Unicode punctuation and symbols. Avoid failures on
    # Windows consoles configured with a legacy code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = argparse.ArgumentParser(
        description="Show request evidence available by its as_of date."
    )
    parser.add_argument(
        "--case-id",
        default="case_01",
        help="Request identifier (default: case_01).",
    )
    parser.add_argument(
        "--source",
        choices=("sample", "scored"),
        default="sample",
        help="Use sample requests by default, or select the scored request CSV.",
    )
    args = parser.parse_args()

    with CampaignDataAccess() as data:
        engine = EvidenceEngine(data)
        evidence = engine.get_case_evidence(
            args.case_id, sample=args.source == "sample"
        )

    if evidence is None:
        print(f"No {args.source} request found for {args.case_id!r}.")
        return 1

    _print_section("Request and cutoff", {"request": evidence["request"], "as_of": evidence["as_of"]})
    _print_section("Campaign brief", evidence["campaign_brief"])
    _print_section(
        "Scopes",
        {
            "eligible": evidence["eligible_scopes"],
            "ineligible": evidence["ineligible_scopes"],
            "unknown_eligibility": evidence["unknown_eligibility_scopes"],
        },
    )
    _print_section("Campaign ads", evidence["ads"])
    _print_section("Eligible deliveries by cutoff", evidence["deliveries"])
    _print_section("Outcome report snapshots", evidence["outcome_reports"])
    _print_section("Secondary report snapshots", evidence["secondary_reports"])
    _print_section("Current applicable limits", evidence["ad_limits"])
    _print_section("Available A/B comparison arms", evidence["ab_tests"])
    _print_section("Video segment evidence", evidence["video_segment_metrics"])
    _print_section("Audit exclusions and missing evidence", evidence["audit_exclusions"])
    _print_section("Evidence source IDs", evidence["evidence_ids"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

