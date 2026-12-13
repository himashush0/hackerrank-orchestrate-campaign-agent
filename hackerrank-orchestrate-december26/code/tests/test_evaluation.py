from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import re
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
EVALUATOR_PATH = REPO_ROOT / "code" / "evaluation" / "main.py"
SPEC = importlib.util.spec_from_file_location("campaign_participant_evaluator", EVALUATOR_PATH)
assert SPEC is not None and SPEC.loader is not None
evaluator = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evaluator
SPEC.loader.exec_module(evaluator)


def _synthetic_case() -> tuple[dict, dict, dict, dict, dict]:
    request = {
        "case_id": "case_eval_test",
        "campaign_id": "campaign_eval_test",
        "as_of": "2026-10-10",
        "budget_usd": "100.00",
        "objective": "cost_per_outcome",
        "success_event": "purchase",
        "secondary_metric": "refund_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": "10",
        "question": "Reduce cost per purchase while keeping refunds below the limit.",
    }
    ids = [
        request["case_id"], "campaign_briefs/eval.md", "scope_eval_1", "scope_eval_2",
        "ad_eval_1", "delivery_eval_1", "outcome_eval_1", "secondary_eval_1",
    ]
    evidence_ids = {
        "case_ids": [request["case_id"]],
        "brief_source_ids": ["campaign_briefs/eval.md"],
        "scope_ids": ["scope_eval_1", "scope_eval_2"],
        "ad_ids": ["ad_eval_1"],
        "delivery_ids": ["delivery_eval_1"],
        "outcome_report_ids": ["outcome_eval_1"],
        "secondary_report_ids": ["secondary_eval_1"],
        "ad_limit_ids": [],
        "comparison_ids": [],
        "arm_ids": [],
        "video_segment_report_ids": [],
        "excluded_record_ids": [],
        "all_source_ids": sorted(ids),
    }
    evidence = {
        "case_id": request["case_id"],
        "as_of": request["as_of"],
        "request": dict(request),
        "campaign_brief": {
            "source_id": "campaign_briefs/eval.md",
            "text": "Primary metric: Cost per qualifying purchase.\nQualifying outcome: One confirmed purchase.",
        },
        "scopes": [
            {"scope_id": "scope_eval_1", "eligible": 1, "max_spend_usd": 100},
            {"scope_id": "scope_eval_2", "eligible": 0, "max_spend_usd": 100},
        ],
        "eligible_scopes": [{"scope_id": "scope_eval_1", "eligible": 1, "max_spend_usd": 100}],
        "ineligible_scopes": [{"scope_id": "scope_eval_2", "eligible": 0, "max_spend_usd": 100}],
        "unknown_eligibility_scopes": [],
        "ads": [{"ad_id": "ad_eval_1", "campaign_id": request["campaign_id"], "ad_source": "campaign", "brand": "Evaluation brand", "ad_copy": "Shop today", "cta": "Shop now", "media_path": ""}],
        "deliveries": [{"delivery_id": "delivery_eval_1", "ad_id": "ad_eval_1", "scope_id": "scope_eval_1", "delivery_date": "2026-10-01", "spend_usd": 20}],
        "outcome_reports": [{"report_id": "outcome_eval_1", "delivery_id": "delivery_eval_1", "event": "purchase", "count": 4, "measurement_value": 4, "reported_on": "2026-10-03", "status": "confirmed", "source_ids": ["outcome_eval_1"]}],
        "secondary_reports": [{"report_id": "secondary_eval_1", "delivery_id": "delivery_eval_1", "metric": "refund_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-10-04", "status": "confirmed", "source_ids": ["secondary_eval_1"]}],
        "ad_limits": [],
        "ab_tests": [],
        "video_segment_metrics": [],
        "audit_exclusions": [],
        "evidence_ids": evidence_ids,
    }
    metric_placement = {
        "ad_id": "ad_eval_1",
        "scope_id": "scope_eval_1",
        "source_delivery_ids": ["delivery_eval_1"],
        "spend": {"value_usd": 20, "status": "confirmed"},
        "qualifying_outcomes": {
            "value": 4,
            "status": "confirmed",
            "component_statuses": [{"delivery_id": "delivery_eval_1", "report_ids": ["outcome_eval_1"], "confirmed_count": 4, "status": "confirmed"}],
            "source_report_ids": ["outcome_eval_1"],
        },
        "primary": {
            "name": "cost_per_outcome", "value": 5, "unit": "USD per outcome", "status": "confirmed",
            "spend_usd": 20, "confirmed_outcomes": 4, "source_report_ids": ["outcome_eval_1"],
        },
        "secondary": {
            "name": "refund_rate", "value": 5, "unit": "percent", "status": "confirmed",
            "numerator": 1, "denominator": 20, "operator": "<=", "limit": 10, "meets_limit": True,
            "source_report_ids": ["secondary_eval_1"],
        },
    }
    metrics = {"placements": [metric_placement], "comparisons": []}
    output_metrics = [evaluator._metric_projection(metric_placement)]
    refs = [
        {"source_id": source_id, "detail": "Synthetic test citation."}
        for source_id in ids
    ]
    output = {
        "case_id": request["case_id"],
        "allocations_json": json.dumps([{"ad_variant_id": "ad_eval_1", "scope": {"scope_id": "scope_eval_1"}, "allocation_usd": 100}]),
        "unallocated_budget_usd": "0.00",
        "decision_metrics_json": json.dumps(output_metrics),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps(refs),
        "rationale": "Used confirmed cost_per_outcome evidence; allocated $100.00.",
    }
    trace = {
        "case_id": request["case_id"],
        "campaign_id": request["campaign_id"],
        "as_of": request["as_of"],
        "request_source": "scored",
        "status": "completed",
        "stages": [{"name": name, "status": "completed"} for name in evaluator.STAGE_NAMES],
        "evidence_ids": {"all_source_ids": sorted(ids)},
    }
    return request, output, trace, evidence, metrics


def test_verdict_labels_are_explicit_and_valid() -> None:
    assert set(evaluator.VERDICT_LABELS) == {
        "SUPPORTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE", "ISSUE_FOUND"
    }


def test_supported_case_preserves_citations_and_checks_budget_and_eligibility() -> None:
    request, output, trace, evidence, metrics = _synthetic_case()
    result = evaluator.evaluate_case(request, [output], [trace], evidence, metrics)

    assert result["verdict"] == "SUPPORTED"
    assert result["case_id"] == request["case_id"]
    assert {ref["source_id"] for ref in result["evidence_references"]} >= {
        request["case_id"], "campaign_briefs/eval.md", "delivery_eval_1", "outcome_eval_1", "secondary_eval_1"
    }
    assert any(c["name"] == "budget_reconciliation" and c["state"] == "VERIFIED" for c in result["checks"])
    assert any(c["name"] == "scope_eligible_scope_eval_1" and c["state"] == "VERIFIED" for c in result["checks"])


def test_ineligible_scope_and_budget_overrun_are_detected() -> None:
    request, output, trace, evidence, metrics = _synthetic_case()
    output["allocations_json"] = json.dumps([
        {"ad_variant_id": "ad_eval_1", "scope": {"scope_id": "scope_eval_2"}, "allocation_usd": 101}
    ])
    result = evaluator.evaluate_case(request, [output], [trace], evidence, metrics)

    assert result["verdict"] == "ISSUE_FOUND"
    issue_names = {c["name"] for c in result["checks"] if c["state"] == "ISSUE"}
    assert "budget_reconciliation" in issue_names
    assert "scope_eligible" in issue_names or "scope_belongs_to_case" in issue_names
    assert "allocation_has_decision_metric" in issue_names


def test_pending_metrics_remain_null_and_do_not_become_zero() -> None:
    placement = {
        "primary": {"name": "cost_per_outcome", "status": "pending", "value": None},
        "qualifying_outcomes": {"status": "pending", "value": None},
        "spend": {"value_usd": 20},
    }
    state, detail = evaluator._primary_formula_check("cost_per_outcome", placement)
    assert state == "UNKNOWN"
    assert "no zero was inferred" in detail
    assert placement["primary"]["value"] is None
    assert placement["qualifying_outcomes"]["value"] is None


def test_pending_source_records_make_case_partial_not_a_zero_performance_result() -> None:
    request, output, trace, evidence, metrics = _synthetic_case()
    output["allocations_json"] = "[]"
    output["unallocated_budget_usd"] = "100.00"
    evidence["outcome_reports"][0].update({"status": "pending", "count": None, "measurement_value": None})
    evidence["secondary_reports"][0].update({"status": "pending", "numerator": None, "denominator": None})
    placement = metrics["placements"][0]
    placement["qualifying_outcomes"].update({"status": "pending", "value": None})
    placement["primary"].update({"status": "pending", "value": None})
    placement["secondary"].update({"status": "pending", "value": None, "numerator": None, "denominator": None, "meets_limit": None})
    output["decision_metrics_json"] = json.dumps([evaluator._metric_projection(placement)])

    result = evaluator.evaluate_case(request, [output], [trace], evidence, metrics)

    assert result["verdict"] in {"PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE"}
    assert result["verdict"] != "SUPPORTED"
    assert any("Pending source report outcome_eval_1" in line for line in result["missing_evidence"])
    serialized = json.loads(output["decision_metrics_json"])[0]
    assert serialized["qualifying_outcomes"] is None
    assert serialized["primary"]["value"] is None
    assert serialized["secondary"]["value"] is None


def test_missing_threshold_is_unknown_not_an_invented_default() -> None:
    placement = {
        "secondary": {
            "status": "confirmed", "value": 5, "numerator": 1, "denominator": 20,
            "operator": None, "limit": None, "meets_limit": None,
        }
    }
    state, detail = evaluator._secondary_formula_check(placement)
    assert state == "UNKNOWN"
    assert "does not provide" in detail


def test_default_paths_support_flat_code_zip_layout(tmp_path: Path) -> None:
    evaluation_dir = tmp_path / "evaluation"
    trace_dir = evaluation_dir / "agent_traces"
    trace_dir.mkdir(parents=True)
    # A flat archive includes code/evaluation/main.py but stores reports under
    # evaluation/, so the mere presence of that code directory is not decisive.
    (tmp_path / "code" / "evaluation").mkdir(parents=True)
    (tmp_path / "code" / "evaluation" / "main.py").write_text("", encoding="utf-8")
    trace_name = "scored-test.jsonl"
    (evaluation_dir / "usage_report.md").write_text(
        "Trace: code/evaluation/agent_traces/" + trace_name + "\n", encoding="utf-8"
    )
    trace = trace_dir / trace_name
    trace.write_text("", encoding="utf-8")

    assert evaluator.default_trace_path(tmp_path) == trace
    assert evaluator.default_report_path(tmp_path) == evaluation_dir / "evaluation.md"


def test_evaluator_output_is_deterministic_for_identical_case_inputs() -> None:
    inputs = _synthetic_case()
    first = evaluator.evaluate_case(*[inputs[0]], [inputs[1]], [inputs[2]], inputs[3], inputs[4])
    second = evaluator.evaluate_case(*[inputs[0]], [inputs[1]], [inputs[2]], inputs[3], inputs[4])
    assert first == second
    assert evaluator.render_report({"verdict_distribution": {label: 0 for label in evaluator.VERDICT_LABELS}, "verdicts": [first]}) == evaluator.render_report({"verdict_distribution": {label: 0 for label in evaluator.VERDICT_LABELS}, "verdicts": [second]})


def test_full_scored_run_has_one_verdict_per_case_and_renders_markdown(tmp_path: Path) -> None:
    usage = (REPO_ROOT / "code" / "evaluation" / "usage_report.md").read_text(encoding="utf-8")
    match = re.search(r"agent_traces/(scored-[^`\s]+\.jsonl)", usage)
    assert match, "usage report must identify the scored trace to evaluate"
    trace_path = REPO_ROOT / "code" / "evaluation" / "agent_traces" / match.group(1)
    assert evaluator.default_trace_path(REPO_ROOT) == trace_path
    result = evaluator.evaluate_repository(repo_root=REPO_ROOT, trace_path=trace_path)
    repeated = evaluator.evaluate_repository(repo_root=REPO_ROOT, trace_path=trace_path)

    request_ids = {row["case_id"] for row in csv.DictReader((REPO_ROOT / "dataset" / "marketing_requests.csv").open(encoding="utf-8-sig", newline=""))}
    verdict_ids = [item["case_id"] for item in result["verdicts"]]
    assert result["scored_request_count"] == 500
    assert len(verdict_ids) == 500
    assert len(verdict_ids) == len(set(verdict_ids))
    assert set(verdict_ids) == request_ids
    assert set(result["verdict_distribution"]) == set(evaluator.VERDICT_LABELS)
    assert sum(result["verdict_distribution"].values()) == 500

    report = evaluator.render_report(result)
    assert evaluator.render_report(repeated) == report
    report_path = tmp_path / "evaluation.md"
    report_path.write_text(report, encoding="utf-8", newline="\n")
    assert report.startswith("# Participant-Run Evaluation (Not an Official HackerRank Score)")
    assert report.count("### case_") == 500
    assert "## Verdict distribution" in report
    assert "## Case-by-case findings" in report
    assert "No numeric score" in report
