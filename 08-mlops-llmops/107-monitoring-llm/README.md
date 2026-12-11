# Day 107 — Monitoring LLM Applications

How much of a release regression can a monitoring window miss? This study
pairs a baseline and a candidate on the same 100 synthetic tasks. It compares
evidence support, verified factual errors and toxicity alongside request
latency, billed tokens and estimated inference cost. A second pass fills in
withheld claim reviews on the same candidate replies so the effect of
selective evaluation can be inspected directly.

## Run locally

From the repository root with stable Python 3.11 or newer:

```bash
python 08-mlops-llmops/107-monitoring-llm/example.py
python 08-mlops-llmops/107-monitoring-llm/from_scratch.py
python scripts/validate_repo.py tests --scope 08-mlops-llmops/107-monitoring-llm
```

Both examples use the standard library and print to stdout. The focused tests
use the repository's `dev` extra (`python -m pip install -e ".[dev]"`).

- The paired fixture reports HTTP success, task acceptance, review coverage,
  operational timings and costs. [example.py](example.py)
- The claim aggregator takes supplied labels and reports micro and macro
  groundedness, factual coverage and two hallucination rates. [from_scratch.py](from_scratch.py)
- Tests cover metric denominators, streaming timing, failed-request costs
  and the matched audit. [tests/test_monitoring.py](tests/test_monitoring.py)
- The notes explain sampling, evaluator error, pricing, telemetry boundaries
  and how to investigate a change. [notes.md](notes.md)

## Interactive visual lab

Eleven offline experiments connect the claim matrix, operating thresholds
and latency distributions to a streaming timeline, context and cost
models, Pareto trade-offs, review uncertainty and a request-level incident
replay. The visual runs use their own seeded synthetic data. Start with the
[visual guide](VISUAL_LAB.md) or the [generator](visualizations.py), and consult
the [dated visual results](VISUAL_RESULTS.md) for the configurations actually
run. GIFs, standalone HTMLs, plots and telemetry CSV regenerate locally
under the ignored output directory.

## Synthetic experiment · 2026-12-11

**Hypothesis.** Selective claim reviews can conceal verified false replies.
Stable HTTP success and median latency can coexist with lower task acceptance,
higher tail latency and higher cost per accepted task.

**Configuration.** The run used Windows and Python 3.11.14. The deterministic
fixture uses 80 general and 20 policy tasks per version. Ten candidate policy
replies are initially missing claim reviews. Eight contain a verified false claim and a
different claim with unresolved factuality in the complete claim audit.
The audit fills only the missing claim reviews. The candidate has 1,000
additional input tokens per attempt, and eight tasks in the latency tail
include a billed retry that adds 3 seconds. The toxicity threshold is 0.50.
The hypothetical prices per million billed input and output tokens are
0.50 and 2.00 USD. Task acceptance is supplied independently of review
availability and HTTP delivery.

**Observed results.** The complete claim audit reuses the same candidate
telemetry and task outcomes. Counts in parentheses show the numerator and
denominator for selected rates.

| Metric | Baseline | Candidate at initial coverage | Same candidate after claim audit |
|---|---:|---:|---:|
| HTTP success | 100% | 100% | 100% |
| Task acceptance | 96% | 88% | 88% |
| Claim review coverage | 100% | 90% | 100% |
| Groundedness, micro | 99.16% | 98.99% | 92.44% |
| Groundedness, macro | 98.99% | 98.88% | 94.95% |
| Verified false claims among resolved claims | 0.42% (1/237) | 0.51% (1/197) | 3.93% (9/229) |
| Replies with a verified false claim among determinate replies | 1.02% (1/98) | 1.14% (1/88) | 9.18% (9/98) |
| Reference-positive toxicity among labeled replies | 2.02% (2/99) | 4.04% (4/99) | 4.04% (4/99) |
| Toxicity recall among paired scores and labels | 50% (1/2) | 50% (2/4) | 50% (2/4) |
| End-to-end P50 / P95 | 1.4 / 1.7 s | 1.4 / 4.7 s | 1.4 / 4.7 s |
| Mean billed input / output tokens | 1,920 / 100 | 3,192 / 103.2 | 3,192 / 103.2 |
| Inference USD per task | 0.001160 | 0.001802 | 0.001802 |
| Inference USD per accepted task | 0.001208 | 0.002048 | 0.002048 |

### Interpretation candidates for author review

- Initial coverage missed eight of the nine verified false replies in the
  candidate. After restoring the missing reviews, the rate rose from
  1/88 to 9/98. The workload and responses are identical in those two columns.
- The median elapsed time stayed at 1.4 seconds while P95 rose from 1.7 to
  4.7 seconds. The held-constant median and slower tail follow from placing
  the additional attempt on eight already-slow tasks.
- All tasks returned an HTTP success. Acceptance, scored on a separate
  fixture label, fell from 96 to 88. Higher billed usage and fewer accepted
  tasks both increased modeled cost per accepted task.

The source is a hand-built synthetic fixture with fixed timings, task
outcomes, scores and reference labels. It uses no public dataset. The
educational aggregation operates on supplied observations. Real-world rates
require a reviewed sampling design and validated evaluators. The example
does not call a model, retrieve evidence, classify text, measure a service or
estimate provider bills.
