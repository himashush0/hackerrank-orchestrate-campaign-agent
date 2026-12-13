from __future__ import annotations

import copy
import csv
from decimal import Decimal
import json
from pathlib import Path
import sys
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent, OUTPUT_COLUMNS
from data_access import CampaignDataAccess


def _request(case_id: str = "case_test", budget: int = 10) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "campaign_id": "campaign_test",
        "as_of": "2026-01-10",
        "budget_usd": budget,
        "objective": "cost_per_outcome",
        "success_event": "purchase",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "refund_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": 10,
        "question": "Reduce cost per purchase and respect the refund limit.",
        "decision_deadline": None,
    }


def _evidence(request: dict[str, Any] | None = None, *, peer: bool = False) -> dict[str, Any]:
    request = copy.deepcopy(request or _request())
    ads = [
        {
            "ad_id": "ad_client",
            "campaign_id": request["campaign_id"],
            "ad_source": "campaign",
            "brand": "Test brand",
            "ad_copy": "Order today.",
            "cta": "Order Now",
            "media_path": "",
        }
    ]
    id_list = [request["case_id"], "brief_test", "scope_test", "ad_client", "delivery_test", "outcome_test", "secondary_test"]
    if peer:
        ads.append({
            "ad_id": "ad_peer", "campaign_id": request["campaign_id"],
            "ad_source": "peer", "brand": "Peer brand", "ad_copy": "Peer copy",
            "cta": "Learn More", "media_path": "",
        })
        id_list.append("ad_peer")
    return {
        "case_id": request["case_id"],
        "as_of": request["as_of"],
        "request": request,
        "campaign_brief": {"source_id": "brief_test", "text": "Objective and brand context."},
        "scopes": [{"scope_id": "scope_test", "eligible": 1, "max_spend_usd": 100}],
        "eligible_scopes": [{"scope_id": "scope_test", "eligible": 1, "max_spend_usd": 100}],
        "ineligible_scopes": [],
        "ads": ads,
        "deliveries": [{"delivery_id": "delivery_test", "ad_id": "ad_client", "scope_id": "scope_test", "delivery_date": "2026-01-08", "spend_usd": 8}],
        "outcome_reports": [{"report_id": "outcome_test", "source_ids": ["outcome_test"], "delivery_id": "delivery_test", "event": "purchase", "count": 2, "measurement_value": 2, "status": "confirmed", "reported_on": "2026-01-09"}],
        "secondary_reports": [{"report_id": "secondary_test", "source_ids": ["secondary_test"], "delivery_id": "delivery_test", "metric": "refund_rate", "numerator": 1, "denominator": 20, "status": "confirmed", "reported_on": "2026-01-09"}],
        "ad_limits": [],
        "ab_tests": [],
        "video_segment_metrics": [],
        "evidence_ids": {
            "case_ids": [request["case_id"]], "brief_source_ids": ["brief_test"],
            "scope_ids": ["scope_test"], "ad_ids": [ad["ad_id"] for ad in ads],
            "delivery_ids": ["delivery_test"], "outcome_report_ids": ["outcome_test"],
            "secondary_report_ids": ["secondary_test"], "ad_limit_ids": [],
            "comparison_ids": [], "arm_ids": [], "video_segment_report_ids": [],
            "excluded_record_ids": [], "all_source_ids": id_list,
        },
    }


def _metrics(*, primary_value: Any = 4, primary_status: str = "confirmed") -> dict[str, Any]:
    return {
        "case_id": "case_test",
        "as_of": "2026-01-10",
        "objective": {"name": "cost_per_outcome"},
        "placements": [{
            "ad_id": "ad_client", "scope_id": "scope_test",
            "source_delivery_ids": ["delivery_test"], "source_report_ids": ["outcome_test", "secondary_test"],
            "spend": {"value_usd": 8, "status": "confirmed"},
            "qualifying_outcomes": {"value": 2, "status": "confirmed"},
            "primary": {"name": "cost_per_outcome", "value": primary_value, "unit": "USD", "status": primary_status, "source_report_ids": ["outcome_test"]},
            "secondary": {"name": "refund_rate", "value": 5 if primary_status == "confirmed" else None, "unit": "percent", "status": "confirmed" if primary_status == "confirmed" else "unavailable", "operator": "<=", "limit": 10, "meets_limit": True if primary_status == "confirmed" else None, "source_report_ids": ["secondary_test"]},
        }],
        "comparisons": [],
        "evidence_ids": {},
    }


def _allocation(request: dict[str, Any], *, amount: Any = Decimal("4.00"), unallocated: Any = Decimal("6.00"), ad_id: str = "ad_client") -> dict[str, Any]:
    return {
        "case_id": request["case_id"],
        "requested_budget_usd": request["budget_usd"],
        "allocations": [{"ad_variant_id": ad_id, "scope": {"scope_id": "scope_test"}, "allocation_usd": amount}] if amount else [],
        "allocation_details": [{"explanation": "Selected by the objective-aware ranking.", "supporting_evidence_ids": {"scope_id": "scope_test", "ad_id": ad_id, "delivery_ids": ["delivery_test"], "primary_report_ids": ["outcome_test"], "secondary_report_ids": ["secondary_test"], "ad_limit_ids": []}}] if amount else [],
        "unallocated_budget_usd": unallocated,
        "budget_reconciliation": {"reconciles": Decimal(str(amount or 0)) + Decimal(str(unallocated)) == Decimal(str(request["budget_usd"]))},
        "rejected_candidates": [],
        "evidence_ids": {},
    }


class _FakeData:
    def __init__(self, repo_root: Path, requests: list[dict[str, Any]]) -> None:
        self.repo_root = repo_root
        self.dataset_dir = repo_root / "dataset"
        self._requests = requests

    def iter_requests(self, sample: bool = False):
        del sample
        return iter(copy.deepcopy(self._requests))


class _FakeEvidence:
    def __init__(self, evidence_by_case: dict[str, dict[str, Any]], *, fail_cases: set[str] | None = None) -> None:
        self.evidence_by_case = evidence_by_case
        self.fail_cases = fail_cases or set()
        self.calls: list[tuple[str, bool]] = []

    def get_case_evidence(self, case_id: str, *, sample: bool = False):
        self.calls.append((case_id, sample))
        if case_id in self.fail_cases:
            return None
        return copy.deepcopy(self.evidence_by_case[case_id])


class _FakeMetrics:
    def __init__(self, *, fail_cases: set[str] | None = None, per_case: dict[str, dict[str, Any]] | None = None) -> None:
        self.fail_cases = fail_cases or set()
        self.per_case = per_case or {}
        self.calls: list[str] = []

    def calculate(self, evidence: dict[str, Any]):
        case_id = evidence["request"]["case_id"]
        self.calls.append(case_id)
        if case_id in self.fail_cases:
            raise RuntimeError("planned metric failure")
        return copy.deepcopy(self.per_case.get(case_id, _metrics()))


class _FakeAllocator:
    def __init__(self, *, per_case: dict[str, dict[str, Any]] | None = None) -> None:
        self.per_case = per_case or {}
        self.calls: list[str] = []

    def allocate(self, evidence: dict[str, Any], metrics: dict[str, Any]):
        del metrics
        case_id = evidence["request"]["case_id"]
        self.calls.append(case_id)
        request = evidence["request"]
        default = _allocation(
            request,
            amount=None,
            unallocated=Decimal(str(request["budget_usd"])),
        )
        return copy.deepcopy(self.per_case.get(case_id, default))


class _FakeCreative:
    def __init__(self, *, peer_recommendation: bool = False) -> None:
        self.calls: list[str] = []
        self.peer_recommendation = peer_recommendation

    def analyze(self, evidence: dict[str, Any], metrics: dict[str, Any]):
        del metrics
        case_id = evidence["request"]["case_id"]
        self.calls.append(case_id)
        ads = [ad for ad in evidence["ads"] if ad["ad_source"] == "campaign"]
        recs = [{"ad_variant_id": "ad_client", "element": "CTA", "proposed_change": "Test clearer action wording.", "reference": "CTA copy"}]
        if self.peer_recommendation:
            recs.append({"ad_variant_id": "ad_peer", "element": "copy", "proposed_change": "Copy peer offer."})
        return {"ads": ads, "creative_recommendations": recs, "evidence_refs": [{"source_id": "ad_client", "detail": "Client ad source."}]}


def _agent(tmp_path: Path, requests: list[dict[str, Any]], *, fail_cases: set[str] | None = None, evidence_overrides: dict[str, dict[str, Any]] | None = None, metrics_by_case: dict[str, dict[str, Any]] | None = None, allocation_by_case: dict[str, dict[str, Any]] | None = None, peer_recommendation: bool = False):
    evidence_map = {request["case_id"]: _evidence(request) for request in requests}
    evidence_map.update(evidence_overrides or {})
    data = _FakeData(tmp_path, requests)
    evidence_engine = _FakeEvidence(evidence_map)
    metrics_engine = _FakeMetrics(fail_cases=fail_cases, per_case=metrics_by_case)
    default_allocations = {
        request["case_id"]: _allocation(request)
        for request in requests
        if Decimal(str(request["budget_usd"])) == Decimal("10")
    }
    default_allocations.update(allocation_by_case or {})
    allocator = _FakeAllocator(per_case=default_allocations)
    creative = _FakeCreative(peer_recommendation=peer_recommendation)
    agent = CampaignAgent(data, repo_root=tmp_path, evidence_engine=evidence_engine, metrics_engine=metrics_engine, allocator=allocator, creative_engine=creative)
    return agent, evidence_engine, metrics_engine, allocator, creative


def test_complete_pipeline_exact_schema_and_valid_json(tmp_path: Path) -> None:
    with CampaignDataAccess() as data:
        request = next(data.iter_requests(sample=True))
        with CampaignAgent(data) as agent:
            result = agent.run([request], sample=True)

    assert result.complete
    row = result.rows[0]
    assert tuple(row) == OUTPUT_COLUMNS
    for column in OUTPUT_COLUMNS:
        if column.endswith("_json"):
            parsed = json.loads(row[column])
            assert isinstance(parsed, list)
            assert all(isinstance(item, dict) for item in parsed)
    for allocation in json.loads(row["allocations_json"]):
        assert set(allocation) == {"ad_variant_id", "scope", "allocation_usd"}
        assert set(allocation["scope"]) == {"scope_id"}
    for metric in json.loads(row["decision_metrics_json"]):
        assert set(metric) == {"ad_variant_id", "scope", "spend_usd", "qualifying_outcomes", "primary", "secondary"}
        assert set(metric["primary"]) == {"name", "value", "unit", "status"}
        assert set(metric["secondary"]) == {
            "name", "value", "unit", "status", "operator", "limit", "meets_limit"
        }
    for recommendation in json.loads(row["creative_recommendations_json"]):
        assert set(recommendation).issubset({"ad_variant_id", "element", "proposed_change", "reference"})
        assert {"ad_variant_id", "element", "proposed_change"}.issubset(recommendation)
    for comparison in json.loads(row["comparisons_json"]):
        assert set(comparison) == {"status", "comparison_id", "arms", "varied", "held_fixed", "finding"}
        assert all(isinstance(comparison[field], list) for field in ("arms", "varied", "held_fixed"))
    for ref in json.loads(row["evidence_refs_json"]):
        assert set(ref) == {"source_id", "detail"}
    assert Decimal(row["unallocated_budget_usd"]) >= 0
    assert result.traces[0]["status"] == "completed"
    assert [step["name"] for step in result.traces[0]["stages"]] == [
        "data_access", "evidence", "metrics", "allocation", "creative", "output_construction"
    ]
    assert result.traces[0]["model_usage"]["model_calls"] == 0
    assert result.traces[0]["model_usage"]["total_tokens"] == 0
    assert result.traces[0]["model_usage"]["estimated_cost_usd"] == 0


def test_all_scored_requests_are_processed_once(tmp_path: Path) -> None:
    with CampaignDataAccess() as data:
        requests = data.scored_requests
        assert len(requests) == 500
        agent, evidence, metrics, allocator, creative = _agent(tmp_path, requests)
        result = agent.run(requests, sample=False)

    case_ids = [request["case_id"] for request in requests]
    assert result.complete
    assert len(result.rows) == 500
    assert [row["case_id"] for row in result.rows] == case_ids
    assert [case_id for case_id, is_sample in evidence.calls] == case_ids
    assert all(not is_sample for _, is_sample in evidence.calls)
    assert metrics.calls == allocator.calls == creative.calls == case_ids
    assert len({trace["case_id"] for trace in result.traces}) == 500


def test_budget_reconciliation_and_deterministic_output(tmp_path: Path) -> None:
    request = _request()
    agent, *_ = _agent(tmp_path, [request])
    first = agent.run([request], sample=True)
    second = agent.run([request], sample=True)

    assert first.complete and second.complete
    assert first.rows == second.rows
    row = first.rows[0]
    allocations = json.loads(row["allocations_json"])
    total = sum(Decimal(str(item["allocation_usd"])) for item in allocations)
    assert total + Decimal(row["unallocated_budget_usd"]) == Decimal("10.00")


@pytest.mark.parametrize(("status", "value"), [("pending", None), ("unavailable", None)])
def test_pending_and_missing_metrics_remain_null(tmp_path: Path, status: str, value: Any) -> None:
    request = _request()
    metrics = _metrics(primary_value=value, primary_status=status)
    no_allocation = _allocation(request, amount=None, unallocated=Decimal("10.00"))
    agent, *_ = _agent(tmp_path, [request], metrics_by_case={request["case_id"]: metrics}, allocation_by_case={request["case_id"]: no_allocation})
    result = agent.run([request], sample=True)

    assert result.complete
    metric = json.loads(result.rows[0]["decision_metrics_json"])[0]
    assert metric["primary"]["status"] == status
    assert metric["primary"]["value"] is None
    assert json.loads(result.rows[0]["allocations_json"]) == []
    assert Decimal(result.rows[0]["unallocated_budget_usd"]) == Decimal("10.00")


def test_case_failure_is_traced_and_does_not_write_partial_csv(tmp_path: Path) -> None:
    first, second = _request("case_bad"), _request("case_good")
    agent, evidence, metrics, allocator, creative = _agent(tmp_path, [first, second], fail_cases={"case_bad"})
    output_path = tmp_path / "output.csv"
    trace_path = tmp_path / "case-traces.jsonl"
    result = agent.run([first, second], sample=True, output_path=output_path, trace_path=trace_path)

    assert not result.complete
    assert [row["case_id"] for row in result.rows] == ["case_good"]
    assert not output_path.exists()
    assert [case_id for case_id, _ in evidence.calls] == ["case_bad", "case_good"]
    assert metrics.calls == ["case_bad", "case_good"]
    assert allocator.calls == creative.calls == ["case_good"]
    traces = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    failed = next(trace for trace in traces if trace["case_id"] == "case_bad")
    assert failed["status"] == "error"
    assert failed["stages"][-1] == {"name": "metrics", "status": "failed"}
    assert failed["error"]["message"] == "planned metric failure"
    assert failed["model_usage"]["model_calls"] == 0


def test_future_evidence_fails_case_instead_of_reaching_output(tmp_path: Path) -> None:
    request = _request()
    evidence = _evidence(request)
    evidence["outcome_reports"].append({"report_id": "future_outcome", "reported_on": "2026-01-11"})
    agent, *_ = _agent(tmp_path, [request], evidence_overrides={request["case_id"]: evidence})
    result = agent.run([request], sample=True)

    assert not result.complete
    assert result.rows == []
    assert "after as_of" in result.errors[0]["error"]
    assert result.traces[0]["stages"][-1] == {"name": "evidence", "status": "failed"}


def test_peer_ad_recommendations_are_removed(tmp_path: Path) -> None:
    request = _request()
    evidence = _evidence(request, peer=True)
    agent, *_ = _agent(tmp_path, [request], evidence_overrides={request["case_id"]: evidence}, peer_recommendation=True)
    result = agent.run([request], sample=True)

    assert result.complete
    recommendations = json.loads(result.rows[0]["creative_recommendations_json"])
    assert recommendations
    assert all(rec["ad_variant_id"] != "ad_peer" for rec in recommendations)


def test_bad_peer_allocation_is_rejected(tmp_path: Path) -> None:
    request = _request()
    bad = _allocation(request, amount=Decimal("4.00"), unallocated=Decimal("6.00"), ad_id="ad_peer")
    agent, *_ = _agent(tmp_path, [request], evidence_overrides={request["case_id"]: _evidence(request, peer=True)}, allocation_by_case={request["case_id"]: bad})
    result = agent.run([request], sample=True)

    assert not result.complete
    assert "peer ad" in result.errors[0]["error"]
    assert not result.rows


def test_csv_writer_uses_exact_header_utf8_and_lf(tmp_path: Path) -> None:
    request = _request()
    agent, *_ = _agent(tmp_path, [request])
    result = agent.run([request], sample=True)
    output = tmp_path / "nested" / "result.csv"
    agent.write_csv(output, result.rows)

    raw = output.read_bytes()
    assert b"\r\n" not in raw
    with output.open("r", encoding="utf-8", newline="") as handle:
        parsed = list(csv.reader(handle))
    assert tuple(parsed[0]) == OUTPUT_COLUMNS
    assert len(parsed) == 2


def test_write_inside_dataset_is_refused(tmp_path: Path) -> None:
    request = _request()
    agent, *_ = _agent(tmp_path, [request])
    with pytest.raises(ValueError, match="will not write generated files inside dataset"):
        agent.write_csv(tmp_path / "dataset" / "output.csv", [])
