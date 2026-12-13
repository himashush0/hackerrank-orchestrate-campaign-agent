from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_COLUMNS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)
JSON_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


def test_starter_main_py_forwards_sample_pipeline(tmp_path: Path) -> None:
    output_path = tmp_path / "sample-output.csv"
    trace_path = tmp_path / "sample-trace.jsonl"
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "code/main.py",
            "--source",
            "sample",
            "--output",
            str(output_path),
            "--trace",
            str(trace_path),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Source: sample; cases: 37; successful: 37; failed: 0" in completed.stdout
    with output_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == EXPECTED_COLUMNS
        rows = list(reader)
    assert len(rows) == 37
    for row in rows:
        for column in JSON_COLUMNS:
            assert isinstance(json.loads(row[column]), list)
    assert len(trace_path.read_text(encoding="utf-8").splitlines()) == 37
