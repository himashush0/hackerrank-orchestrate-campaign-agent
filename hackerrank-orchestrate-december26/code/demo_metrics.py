"""Print deterministic campaign metric summaries for three sample requests."""

from __future__ import annotations

import sys

from data_access import CampaignDataAccess
from metrics import MetricsEngine


def _show_case(engine: MetricsEngine, case_id: str) -> None:
    result = engine.get_case_metrics(case_id, sample=True)
    print(f"\n=== {case_id} ===")
    if result is None:
        print("No sample request was found.")
        return

    objective = result["objective"]
    print(f"As of: {result['as_of']}")
    print(f"Objective: {objective['name']} ({objective['status']})")
    if objective.get("brief_primary_metric"):
        print(f"Brief definition: {objective['brief_primary_metric']}")
    print("Placement metrics (no allocation recommendations):")
    for placement in result["placements"]:
        primary = placement["primary"]
        secondary = placement["secondary"]
        spend = placement["spend"]
        outcomes = placement["qualifying_outcomes"]
        limit = secondary.get("limit")
        print(
            f"  ad={placement['ad_id']} scope={placement['scope_id']} "
            f"spend=${spend['value_usd']} ({spend['status']}) "
            f"outcomes={outcomes['value']} ({outcomes['status']}) "
            f"primary={primary['name']}:{primary['value']} ({primary['status']}) "
            f"secondary={secondary['name']}:{secondary['value']}% "
            f"({secondary['status']}, {secondary['operator']} {limit}, "
            f"limit={secondary['threshold_status']})"
        )
        print(
            f"    formula: {primary.get('formula')} | "
            f"secondary formula: {secondary.get('formula')}"
        )
        print(
            f"    delivery IDs={placement['source_delivery_ids']} "
            f"report IDs={placement['source_report_ids']}"
        )

    for comparison in result["comparisons"]:
        print(
            f"  comparison={comparison['comparison_id']} status={comparison['status']} "
            f"design_supported={comparison['comparison_supported']} "
            f"arms={comparison['arm_ids']}"
        )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    with CampaignDataAccess() as data:
        engine = MetricsEngine(data_access=data)
        for case_id in ("case_01", "case_03", "case_12"):
            _show_case(engine, case_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

