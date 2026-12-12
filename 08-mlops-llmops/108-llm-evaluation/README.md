# Day 108 — LLM Evaluation

Can a candidate improve on the same golden cases and still fail a release
gate? This study compares two versions of a synthetic document QA application.
It tracks per-case transitions, checks a critical abstention slice and treats
the judge's failure flag as a prediction that can be wrong.

The golden fixture gives each case an ID, category, criticality and a written
rationale. Each version has a hand-assigned reference outcome. The candidate
also has a simulated judge flag. This separation makes two kinds of failure
visible: an application regression and an evaluator that misses it.

## Run locally

From the repository root with Python 3.11 or newer:

```bash
python -m pip install -e ".[dev]"
python 08-mlops-llmops/108-llm-evaluation/example.py
python scripts/validate_repo.py tests --scope 08-mlops-llmops/108-llm-evaluation
```

The example prints a JSON report to stdout. [example.py](example.py)

- Reusable calculations cover paired changes, judge calibration, agreement,
  uncertainty, scoring, gates and Pareto dominance. [evaluation_metrics.py](evaluation_metrics.py)
- The tests check hand-calculated results, invalid inputs and seeded resampling.
  [tests/test_evaluation.py](tests/test_evaluation.py)
- The notes explain how to design a golden set, interpret calibration and use
  evidence in a release decision. [notes.md](notes.md)

Check improvements and regressions on the same case IDs. Read the critical
slice and the judge's missed failures before considering the aggregate. On
the fixed fixture, the candidate passes 9/12 cases against 7/12, while critical
passes drop from 4/4 to 2/4. The critical gate blocks the release. The fixture
uses synthetic labels and illustrative thresholds. Interpretation requires
author review. [Dated analytical run](notes.md#synthetic-release-check--2026-12-11)

## Interactive visual lab

Sixteen experiments extend the small release fixture with a separate,
configurable document QA simulation. Inspect case coverage, claim support,
judge biases, annotation agreement, intervals and release decisions with
offline interactive charts, GIFs and PNGs. The seed and generated CSVs let you
reproduce the calculations. [Visual lab guide](VISUAL_LAB.md) · [Dated results](VISUAL_RESULTS.md)
