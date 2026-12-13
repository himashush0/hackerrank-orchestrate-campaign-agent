"""Show sample-case allocation decisions, evidence, and rejected candidates."""

from __future__ import annotations

import sys
from typing import Any

from allocator import BudgetAllocator


def _candidate_label(candidate: Any) -> str:
    if not isinstance(candidate, dict):
        return "request-level"
    return f"ad={candidate.get('ad_id', '?')} scope={candidate.get('scope_id', '?')}"


def _show_case(allocator: BudgetAllocator, case_id: str) -> None:
    result = allocator.allocate_case(case_id, sample=True)
    print(f"\n=== {case_id} ===")
    if result is None:
        print("No sample request was found.")
        return

    print(f"Campaign: {result['campaign_id']} | as_of: {result['as_of']}")
    print(f"Objective: {result['objective']} (ranked by {result['ranking_basis']})")
    print(f"Requested budget: ${result['requested_budget_usd']}")
    print(f"Unallocated: ${result['unallocated_budget_usd']}")
    print("Selected placements:")
    if not result["allocations"]:
        print("  None; available evidence did not support a feasible placement.")
    for allocation, detail in zip(result["allocations"], result["allocation_details"]):
        geo = ", ".join(
            str(detail[key]) for key in ("country", "region") if detail.get(key)
        ) or "location unspecified"
        channel = detail.get("placement") or detail.get("channel") or "placement unspecified"
        primary = detail["objective_metric"]
        secondary = detail["secondary_metric"]
        print(
            f"  ad={allocation['ad_variant_id']} scope={allocation['scope']['scope_id']} "
            f"({geo}; {channel}) -> ${allocation['allocation_usd']}"
        )
        print(
            f"    {primary['name']}={primary.get('value')} ({primary.get('status')}); "
            f"secondary={secondary.get('name')}:{secondary.get('value')} "
            f"({secondary.get('status')}, meets_limit={secondary.get('meets_limit')})"
        )
        print(f"    Why: {detail['explanation']}")
        print(f"    Evidence IDs: {detail['supporting_evidence_ids']}")
        print(f"    Binding caps: {detail['binding_caps']}")

    print("Rejected or unfunded candidates:")
    if not result["rejected_candidates"]:
        print("  None.")
    for rejected in result["rejected_candidates"]:
        source_id = rejected.get("source_id")
        citation = f" | source={source_id}" if source_id else ""
        print(
            f"  {_candidate_label(rejected.get('candidate'))}: "
            f"{rejected.get('reason')} — {rejected.get('detail', '')}{citation}"
        )


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    with BudgetAllocator() as allocator:
        for case_id in ("case_01", "case_03", "case_12"):
            _show_case(allocator, case_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

