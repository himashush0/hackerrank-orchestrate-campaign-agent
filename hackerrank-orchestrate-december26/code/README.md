# Are the Campaigns Working? — Python solution

## Setup and inputs

The solution uses Python, pandas, Pillow, and OpenCV as declared in the
repository's `requirements.txt`. Install them with `python -m pip install -r
requirements.txt`. The supplied `dataset/` must remain beside the `code/`
directory; it is intentionally excluded from `code.zip`.

## Run

From the repository root, the challenge starter command remains supported and
runs the full scored pipeline:

```bash
python -B code/main.py
```

On Windows, use:

```powershell
.\venv\Scripts\python.exe -B code\main.py
```

`code/main.py` is a thin compatibility wrapper around `code/agent.py`. The
agent reads all scored requests, applies the `as_of` evidence cutoff, and
writes root `output.csv` only when all cases pass its output checks. It also
writes per-case JSONL traces under `code/evaluation/agent_traces/`. To run the
37 sample cases without overwriting the scored output, use:

```bash
python -B code/main.py --source sample --output sample-output.csv --trace sample-trace.jsonl
```

Run tests from the repository root with:

```bash
python -B -m pytest -p no:cacheprovider code/tests -q
```

## Method and participant-run evaluation

The orchestration sequence reuses the data access, cutoff-aware evidence,
metrics, budget allocation, and creative analysis engines. The local pipeline
is deterministic and uses no external model or tool; its model calls, tokens,
and model cost are zero. A/B findings are limited to supported completed
comparisons. No unsupported proposed-test details or visual observations are
invented.

`evaluation/usage_report.md` records the actual scored run. Reproduce the
participant-run audit from the repository root with:

```bash
python -B code/evaluation/main.py
```

On Windows:

```powershell
.\venv\Scripts\python.exe -B code\evaluation\main.py
```

The evaluator reads root `output.csv` and the scored trace named in the usage
report, then writes `code/evaluation/evaluation.md` in this checkout. When
running from the flat extracted `code.zip` layout, its report path is
`evaluation/evaluation.md`. It does not regenerate or modify `output.csv`.
The report covers evidence/cutoff and citations, metric arithmetic, objective
alignment, eligibility, budget reconciliation, applicable caps, secondary
limits, comparison records, and creative recommendations for each scored
case.

These are transparent participant-run checks, not HackerRank's official
score. The evaluator reuses the local cutoff-aware evidence and metric
engines, so shared engine bugs remain possible. Creative meaning, statistical
power, causal interpretation, and proposed-test learning value are identified
for human review rather than numerically scored. It does not invent thresholds
or convert pending/unavailable values to zero.
