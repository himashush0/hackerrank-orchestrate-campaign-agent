"""Run the complete orchestration on the first three sample requests only."""

from __future__ import annotations

import json
import sys

from agent import CampaignAgent
from data_access import CampaignDataAccess


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")

    with CampaignDataAccess() as data:
        with CampaignAgent(data) as agent:
            requests = agent.get_requests(sample=True)[:3]
            result = agent.run(requests, sample=True)

    request_by_id = {str(request.get("case_id")): request for request in requests}
    for row in result.rows:
        request = request_by_id[row["case_id"]]
        print(f"\n=== {row['case_id']} ===")
        print(
            "Request: "
            + json.dumps(
                {
                    key: request.get(key)
                    for key in (
                        "campaign_id", "as_of", "budget_usd", "objective",
                        "success_event", "secondary_metric", "secondary_operator",
                        "secondary_limit_pct",
                    )
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        print(f"Unallocated budget: ${row['unallocated_budget_usd']}")
        for column, title in (
            ("allocations_json", "Allocations"),
            ("creative_recommendations_json", "Creative recommendations"),
            ("comparisons_json", "Supported completed comparisons"),
        ):
            values = json.loads(row[column])
            print(f"{title}: {json.dumps(values, ensure_ascii=False, indent=2)}")
        metric_rows = json.loads(row["decision_metrics_json"])
        print(f"Decision metrics: {len(metric_rows)} placement(s); statuses and nulls preserved.")
        references = json.loads(row["evidence_refs_json"])
        print(
            f"Evidence references: {len(references)} source(s): "
            + ", ".join(reference["source_id"] for reference in references)
        )
        print(f"Rationale: {row['rationale']}")

    if result.errors:
        print("\nSome sample cases failed; no output file was written.", file=sys.stderr)
        for error in result.errors:
            print(f"{error['case_id']}: {error['error']}", file=sys.stderr)
        return 1
    print("\nSample-only demonstration complete; no CSV was written.")
    print("Model calls: 0; tokens: 0; estimated model cost: $0.00; external tools: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
