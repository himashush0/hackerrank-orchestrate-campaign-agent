"""Print raw evidence linked to a request. This script makes no predictions."""

from __future__ import annotations

import argparse
import json
import sys

from data_access import CampaignDataAccess


def _print_json(title: str, value: object) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def main() -> int:
    # Windows consoles can use a legacy encoding that cannot print some
    # characters present in ad copy. UTF-8 with safe fallback keeps the demo
    # from failing while preserving normal Unicode output where supported.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    parser = argparse.ArgumentParser(
        description="Show source records connected to one request."
    )
    parser.add_argument(
        "--case-id",
        default="case_01",
        help="Request identifier to inspect (default: case_01).",
    )
    parser.add_argument(
        "--source",
        choices=("sample", "scored"),
        default="sample",
        help="Request CSV to query (default: sample).",
    )
    args = parser.parse_args()

    try:
        with CampaignDataAccess() as data:
            evidence = data.get_case_evidence(
                args.case_id, sample=(args.source == "sample")
            )
            if evidence is None:
                print(
                    f"No {args.source} request found for case_id={args.case_id!r}.",
                    file=sys.stderr,
                )
                return 1

            _print_json("Request details", evidence["request"])
            brief = evidence["campaign_brief"]
            print("\n=== Campaign brief ===")
            if brief is None:
                print("No unambiguous campaign brief was found.")
            else:
                print(f"Evidence source: {brief['source_id']}")
                print(brief["text"])

            _print_json("Eligible scopes", evidence["eligible_scopes"])
            _print_json("Related ads", evidence["ads"])
            _print_json("Deliveries", evidence["deliveries"])
            _print_json("Outcome reports", evidence["outcome_reports"])
            _print_json("Secondary reports", evidence["secondary_reports"])
            _print_json("Available limits", evidence["ad_limits"])
            _print_json("A/B test records", evidence["ab_tests"])
            _print_json("Video segment metrics", evidence["video_segment_metrics"])
            _print_json("Evidence record IDs", evidence["evidence_ids"])
            print(
                "\nThese are raw source records. This demonstration does not apply "
                "the as_of cutoff or calculate metrics."
            )
    except Exception as exc:
        print(f"Could not load case evidence: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
