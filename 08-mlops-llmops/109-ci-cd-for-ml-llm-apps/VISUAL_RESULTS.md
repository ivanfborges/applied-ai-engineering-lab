# Day 109 visual results · 2026-12-12

Codex generated the lab locally on Windows with CPython 3.11.14, NumPy 2.4.6,
Matplotlib 3.11.2, Pillow 12.3.0 and Plotly 6.9.0. Figures, GIFs, interactive
charts and operational values use synthetic data. **The interpretations
below are candidates for author review.**

## Run records

~~~powershell
$day = "08-mlops-llmops/109-ci-cd-for-ml-llm-apps"
python "$day/visualizations.py" --all --quick --output-dir "$day/outputs/review-quick-s42"
python "$day/visualizations.py" --all --seed 42 --output-dir "$day/outputs/review-full-s42"
python "$day/visualizations.py" --all --seed 42 --output-dir "$day/outputs/review-full-s42-v2"
~~~

The quick run used 120 operational samples, a mean of 120 arrivals per minute
and 600 bootstrap draws. The full runs used 480 operational samples, 480
arrivals per minute on average and 5,000 bootstrap draws. All runs used seed
42, 4 GIF frames per second, 120 PNG DPI and 100 GIF DPI. The quick run
preceded expanded rollback reason labels and the testing frequency scale. The
first full run preceded the equal-time progression contrast and final 3D
quality bound. These are distinct records alongside the [analytical study
runs](notes.md#local-synthetic-runs--2026-12-12).

## Application outcomes in the full run

All three versions passed 3/3 local unit assertions, 2/2 integration checks
and 1/1 smoke-style check. Correctness requires the expected answer and
citation. Citation validity uses only issued citations. Abstentions are
evaluated on the two unanswerable questions.

| Version | Correct | Valid citations | Correct abstentions | Critical failures | Simulated p95 | Simulated mean cost | Local gate exit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable | 11/12 | 10/10 | 2/2 | 0 | 1.897 s | $0.01259 | Baseline |
| Healthy | 12/12 | 10/10 | 2/2 | 0 | 1.552 s | $0.01139 | 0 |
| Regressed | 8/12 | 10/11 | 1/2 | 1 | 4.655 s | $0.02599 | 1 |

The regressed reply on unknown-01 passed the response contract while violating
the expected abstention. The minimum quality, point non-regression and critical
gates blocked the release. The mock answers and golden labels use a shared
knowledge base. The latency and cost columns come from a separate simulated
workload and are absent from the local CLI's point-based gate.

## Recorded experiments and interpretation candidates

| Module | Hypothesis and configuration | Observed or calculated result | Interpretation candidate and limit |
|---|---|---|---|
| 01–02 Pipeline and evaluation | Compare the two candidates with the same unit, integration and smoke checks and 12 golden cases. | Both pass the basic checks. The behavioral gate rejects the regressed candidate, and the pipeline marks every later stage skipped for that candidate. | Check scope explains the different verdicts. Registry, staging and production are simulated. |
| 03 Threshold boundaries | Hold baseline at 91.67% and the quality floor at 90%. Vary tolerance and candidate score. | At 2 pp tolerance the effective floor is 90%. With the browser controls set to a 94% baseline, 90% floor and 2 pp tolerance, a 91% candidate fails the relative rule. | The binding constraint can change. Three numeric inputs describe a policy rather than a measured production threshold. |
| 04 Paired bootstrap | Compare the constructed 20 pairs with 480 seeded simulated independent pairs using a 95% one-sided lower bound and a 2 pp margin. | 20 pairs yield +5.00 pp with a −10.00 pp bound and fail. 480 pairs yield +13.75 pp with a +10.42 pp bound and pass. The quick 200-pair scenario yields +16.00 pp with a +10.50 pp bound. | A positive mean can leave a negative lower bound. The populations also differ in their constructed transition frequencies, so this contrast does not isolate sample size. |
| 05 Multi-objective acceptance | Evaluate 60 synthetic points with floors or ceilings of 90%, 3 s, $0.02 and zero critical failures. | 9 points qualify. The 96% / 1.7 s / $0.012 point fails safety alone. The exact numeric boundary with zero critical failures qualifies. | A three-axis plot needs an explicit marker and reason for the fourth constraint. The population represents designed scenarios. |
| 06 Canary | Compare stage-specific traffic with a nominal 5% start, delayed reviewed outcomes and absolute budgets. | In the full run healthy reaches 100% at minute 13 with 13 realized failures among 1,766 routed requests and 14.128 expected given that exposure. The counterfactual regressed canary rolls back after error, latency and cost breaches. It returns to 0% at minute 2 with 4 realized versus 4.42 expected failures among 26 routed requests. The quick run reaches 100% at minute 18 and restores the regressed route at minute 5. | Evidence windows determine routing decisions. Total failure counts compare different exposures. Results depend on simulated rates, thresholds and label delay. |
| 07 Exposure surface | Hold rate at 1,000 requests/min, time at 10 min and candidate failure probability at 10%. | The fixed 5% canary gives 50 expected failures, of which 45 are excess relative to 1% stable risk on the same requests. The equal-time five-stage progression gives 380 across the same 10 minutes. Immediate full traffic gives 1,000. | Compare schedules over equal durations. The surface gives an expectation under constant rates and no feedback. |
| 08 Routing strategies | Compare user-visible traffic, candidate installations and mirrored traffic through six routing policies. | The shadow trace mirrors 100% while serving 0% of user responses from the candidate. Blue-green prepares both environments before the serving switch. | Shadowing can consume candidate capacity and needs side-effect isolation. The illustrated instance shares do not estimate resource requirements. |
| 09 Sample-size uncertainty | Compare exact integer binary counts and two-sided normal and Wilson intervals. | At 90/100, normal gives 84.12–95.88% and Wilson gives 82.56–94.48%. For zero failures in 100 independent trials the exact one-sided upper bound is 2.95% and the approximation is 3%. | The normal interval can misbehave at extremes. The bounds depend on independent, representative observations. |
| 10 Compatibility | Change the embedding model, reuse the index, rebuild it, then attempt partial and complete rollback. | The stale index and code-only rollback fail the declared compatibility check. Rebuild and full restoration pass. | Version edges determine compatibility in this fixture. A matching dependency graph leaves quality and state recovery to their own validation. |
| 11 Test scheduling | Compare hypothetical ordinal ratings and event schedules across five change types. | In the example, embedding changes trigger behavioral evaluation at pull request while routine code changes trigger unit and integration checks there. | Select scope according to affected contracts, quality risk and cost. The trade-off scale is illustrative. |

## Local review

Each run generated 12 PNGs, 11 GIFs, eight standalone interactive pages,
one gallery and two JSON reports. The final run's file audit decoded every
PNG and all GIF frames and resolved all 66 gallery references. The fixture
responses, simulated samples, bootstrap means and canary trajectories matched
a repeated calculation at the same configuration.

The scoped validator passed 41 tests across the analytical and visual test
files. An offline desktop Chrome 159 run completed 17 browser checks on the
final gallery and charts. It exercised threshold and exposure controls,
canary and schedule selectors, the uncertainty slider and both 3D cameras.
It recorded zero JavaScript errors, zero external requests and eight
Canvas2D/WebGL performance warnings under software rendering. The audit
covers the tested desktop browser and controls. Native GPU, cross-browser,
mobile, accessibility and real deployment behavior require separate evidence.

### Preview candidates for author review

Paths below are relative to each ignored run directory under outputs. The
local asset audit records full SHA-256 digests. These are proposed selections
for GitHub review.

| Run | File | Size | Why select it |
|---|---|---:|---|
| review-full-s42-v2 | animations/01_cicd_pipeline_execution.gif | 818 KiB | Shows where pipeline paths diverge and which stages are skipped. |
| review-full-s42-v2 | figures/04_bootstrap_distribution.png | 66 KiB | Shows both empirical distributions, policy margin and lower bounds. |
| review-full-s42-v2 | interactive/05_multiobjective_acceptance_region.html | 4.65 MiB | Rotation and hover expose the safety veto inside the numeric volume. Link as an offline download if selected. |
| review-quick-s42 | animations/06_canary_rollback.gif | 229 KiB | The lower-volume run visibly holds before rollback and restores stable traffic. |

The gate thresholds, sampling assumptions and interpretations await author
review together with the preview choices. [Reproduction guide](VISUAL_LAB.md)

## Proposed publication summary

An offline lab traces a synthetic document QA release through functional
checks, behavioral evaluation, staged routing and rollback. The experiments
show a schema-valid behavioral regression, a positive paired estimate with
insufficient non-regression evidence, and a critical safety veto inside the
numeric operating region.
