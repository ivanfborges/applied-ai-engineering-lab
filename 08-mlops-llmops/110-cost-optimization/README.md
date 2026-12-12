# Day 110 — Cost Optimization in GenAI

How much does a successful task cost after accounting for failed answers,
validation and fallback calls? This study compares eight policies on the same
synthetic workload. Every policy reports spend per offered task, spend per
successful task, correct answers in the hard slice, wrong answers delivered,
budget-blocked tasks and completed fallback calls.

| Mechanism | What the example changes |
|---|---|
| Token budget | Shrinks input while preserving its shared prefix. Evidence-dependent tasks incur an assumed quality penalty. The spend cap separately reserves room for maximum output. |
| Prefix caching | Discounts cached input tokens on eligible first calls. Each call still generates and pays for output. |
| Model routing | Sends easy tasks to a small model and hard tasks directly to a premium model. |
| Batching | Selects a fictional batch tariff for offline-eligible tasks. The example does not simulate queueing or model execution. |
| Fallback | Uses an imperfect validator to decide when to make a second call. Both calls and validation count toward spend. |

## Run locally

From the repository root with Python 3.11 or later. The examples use the
standard library and run offline.

```bash
python 08-mlops-llmops/110-cost-optimization/example.py --tasks 10000 --seed 42
python 08-mlops-llmops/110-cost-optimization/from_scratch.py
```

Use the canonical `.[dev]` extra for pytest if the development environment is
not already set up.

```bash
python scripts/validate_repo.py tests --scope 08-mlops-llmops/110-cost-optimization
```

- [example.py](example.py) compares paired policies and applies a per-task spend cap.
- [from_scratch.py](from_scratch.py) implements token billing and a fixed-cost cascade calculation.
- [Tests](tests/test_cost_optimization.py) cover billing, budget admission, validator errors and the command-line entry point.
- [Technical notes](notes.md) explain the cost model, assumptions and design trade-offs.
- [Experiment record](results.md) documents the configuration, observed results and interpretation candidates.

## Interactive visual lab

The separate offline lab adds ten modules covering token budgets, cache
economics, routing, fallback, scheduling, agent retries, policy comparisons,
Pareto efficiency, sensitivity and request flow. It uses a three-tier synthetic
workload and a separate configuration. The guide provides generation commands
for the GIFs, PNGs and interactive HTML gallery. The visual experiment record
contains synthetic results and preview candidates for author review.
[Visual lab guide](VISUAL_LAB.md) · [Visual experiment record](VISUAL_RESULTS.md)

## What to look for

In the recorded run, prefix caching changes spend with identical task outcomes
because cache availability affects only the fixture's tariff. Trimming reduces
both spend per success and the number of successful hard tasks. Lowering the
combined policy's cap blocks all hard tasks. These cases motivate tracking
slice-level success and budget blocks alongside aggregate cost.

The workload and correctness labels are synthetic, and all rates are fictional.
The local run provides no measured LLM quality, serving latency, cloud billing
or production evidence. Implementation and local validation are complete;
interpretation requires author review.
