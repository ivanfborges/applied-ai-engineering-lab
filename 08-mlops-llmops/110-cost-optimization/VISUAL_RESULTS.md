# Visual experiment record

## 2026-12-12 — Reviewed preview run

**Hypothesis.** A policy with a lower cost per offered task can cost more per
successful task. A fallback, cache discount or scheduler can affect different
parts of cost, quality and latency. Feasibility can change when the operator
changes the limits.

**Configuration.** Codex ran the command below locally on Windows with
Python 3.11.14, NumPy 2.4.6, Matplotlib 3.11.2, Pillow 12.3.0 and
Plotly 6.9.0. All model rates and workload labels are fictional. The run
used one paired workload of 10,000 offered tasks. The routing and sensitivity
surfaces use at most its first 1,500 tasks. The scheduler animation follows
the first 11 jobs of a separately seeded 64-job workload. The agent heatmap
uses 32 seeds per cell.

```powershell
python 08-mlops-llmops/110-cost-optimization/visualizations.py --all --requests 10000 --seed 42 --quality preview --output-dir 08-mlops-llmops/110-cost-optimization/outputs/2026-12-12-full
```

The run generated 10 GIFs, five PNGs and 11 standalone Plotly HTMLs,
plus a gallery and JSON report. The report records the complete effective
configuration and numeric outcomes. Keep the generated directory ignored.
The initial preview run remains local. The reviewed run uses a revised cost
scale, separate stress caps and a policy grid without duplicate settings for
inactive cache or validation stages. The earlier [analytical run](results.md)
retains its own settings and results.

A scoped `--topic caching --no-gif` run with the same seed, request count and
configuration regenerated the cache surface with clearer region labels.
The cache economics matched the full run exactly. The local run report
identifies the revised asset and scoped source run.

## Observed synthetic results

| Policy | USD / offered task | USD / success | Successful tasks | P95 (s) |
|---|---:|---:|---:|---:|
| Premium only | 0.012438 | 0.012802 | 9,716 | 2.202 |
| Small only | 0.001987 | 0.002595 | 7,657 | 0.556 |
| Routing only | 0.006706 | 0.007218 | 9,291 | 2.176 |
| Prefix cache only | 0.011445 | 0.011780 | 9,716 | 2.111 |
| Token budget only | 0.010962 | 0.012238 | 8,958 | 1.936 |
| Small-first cascade | 0.006071 | 0.006430 | 9,441 | 2.664 |
| Combined | 0.005878 | 0.006556 | 8,965 | 3.616 |
| Severe context cap | 0.006244 | 1.892147 | 33 | 1.588 |

The small-first cascade made 2,520 fallback calls. Its first validator missed
262 incorrect answers and rejected 439 correct ones. The premium model itself
produced 159 incorrect fallback answers before final validation.

Of 162 grid policies, 28 were Pareto efficient and 84 satisfied all four
configured limits. At a minimum success rate of 88%, maximum failure rate of
15%, maximum P95 of 3.8 seconds and budget of USD 0.023 per offered task,
configuration P158 had the lowest feasible cost per success (USD 0.005654).
It reached 91.34% success and 3.563 seconds P95, with routing, prefix cache
and batching enabled.

| Separate fixture | Result |
|---|---|
| Analytical prefix cache | At 65% token coverage, miss cost was USD 0.012240, hit cost was USD 0.008808 and overhead was USD 0.000240 per eligible lookup. The break-even hit probability was 6.99%. |
| Scheduling | On the 11-job animation workload, static batching had a P95 of 4.27 s and total cost of USD 0.008086. Continuous refill had a P95 of 2.04 s and cost USD 0.008586. The managed async tariff reduced estimated cost to USD 0.005293 with a P95 of 6.07 s. |
| Agent | The trace with finite simulation limits made 11 model calls and spent USD 0.062903, including premium fallback. The bounded trace made three calls and spent USD 0.011894 before stopping at the USD 0.012 cap. |
| Architecture | At a cap of USD 0.013 per task, 7,348 tasks succeeded. The replay logged 1,168 budget denials, 405 authorization denials, 690 late responses suppressed and zero spend-cap overruns. The event counts describe individual gates. |

## Interpretation candidates for author review

The combined policy had a lower cost per offered task than the small-first
cascade. Its lower simulated success rate reversed the comparison when
normalized by successful tasks. The severe context cap illustrates the
same denominator effect while exposing its sensitivity to the assumed
correctness curve and the workload's evidence requirements.

The scheduler separates three mechanisms. Sharing setup changed estimated
cost, reusing slots changed completion latency, and the managed batch tariff
changed billing through a configured discount. The agent cap limited paid
work by stopping before validation, which also ended the chance to finish that
task in the bounded trace. Review the workload mix, correctness dependence,
validator rates, pricing, deadlines and latency fixture before drawing
operational conclusions. The Pareto comparison covers this finite grid.

## Candidate GitHub previews

| Local artifact | Teaching value |
|---|---|
| `01_token_budgeting.gif` | Shows allocated capacity alongside actual billed use. |
| `02_cache_hit_rate_vs_cost.png` | Makes cache overhead and break-even reuse visible together. |
| `04_cascade_break_even.gif` | Shows the break-even boundary disappear as stage costs change. |
| `06_agent_cost_amplification.gif` | Connects retries and paid fallback to a task budget. |
| `08_pareto_optimization.gif` | Shows the frontier evolve as policies enter the comparison. |

These candidates remain in the ignored run directory pending author selection.
Full HTML and report files are local regeneration outputs.

## Local visual verification

Pillow decoded every frame of the ten GIFs and all five PNGs. The offline
desktop Chrome 159 audit opened the gallery and all 11 chart pages. It
exercised the quality floor, both routing cutoffs, the policy metric menu,
the Pareto feasibility controls, surface selection and camera rotation on
all six 3D charts. The scoped cache surface was checked again after rerendering.
The audit saw zero JavaScript errors and zero external requests, with
Canvas2D and WebGL performance warnings in the software renderer. This evidence
covers the inspected Windows desktop browser and fixture.
