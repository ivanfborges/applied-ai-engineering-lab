# Local visual runs

These records use a larger synthetic dataset than the
[12-case analytical study](notes.md#synthetic-release-check--2026-12-11).
The dataset, simulated evaluator behavior and example release policies were
designed to expose known failure modes. Interpretations await author review.

## Initial quick run · 2026-12-11

**Hypothesis.** A candidate can improve the overall pass rate while regressing
on a critical slice, and a simulated judge with high accuracy can still miss
some failures.

**Configuration.** Windows, Python 3.11.14, seed 42, 500 paired cases and 600
bootstrap draws. Implementations used NumPy 2.4.6, pandas 3.1.1, scikit-learn
1.9.1, Plotly 6.9.0, Matplotlib 3.11.2 and Pillow 12.3.0. Quick mode ran
pipeline, regression, quality gates, judge calibration, bootstrap and
dashboard. The ignored run directory is `outputs/review-quick-s42/`.

**Observed.** The model replacement passed 443/500 cases against 360/500 for
baseline. It introduced 24 paired regressions and had 47 critical failures.
The judge had 41 true positives, 28 false positives, 16 false negatives and
415 true negatives on these same candidate replies. The quick dashboard
estimated the paired change at +16.6 percentage points with a 95% percentile
interval from +12.2 to +20.8 points. The strict release policy held the
candidate on the independent critical floor.

**Interpretation candidate for author review.** The aggregate and paired
interval describe change on these cases. The gate captures the intended
critical-slice regression. Judge accuracy (91.2%) and failure recall (71.9%)
tell different stories on the constructed label mix.

**Limitations and follow-up.** The first quick bootstrap generator flipped
pass and fail cases with the same probability. Since baseline had more
passes, the nominal near-parity scenario landed at −6.2 points, with a
paired interval of −9.4 to −3.0 points. The subsequent lab balances absolute
repair and regression counts to demonstrate a separate near-parity scenario.
The fixed fixture and its repeated templates limit all sample-level
interpretations. No human annotators, judge model or deployment was involved.

## Full run · 2026-12-11

**Hypotheses.** Workload composition and evaluator operating points can move
reported quality without changing the application. A candidate can clear an
overall improvement test and still violate an independent critical floor.
Preserving pairing should change uncertainty when the two outcomes on each
case are dependent.

**Configuration.** The full run used the same Windows environment, dependency
versions, seed 42 and 500 cases per application version. All sixteen experiments
ran with 4,000 bootstrap draws where applicable. Near parity was constructed
with 30 repairs and 30 regressions. The non-inferiority margin was −2
percentage points. Run files are under `outputs/review-full-s42/`. The
manifest and CSVs contain the experimental results and denominators.

| Question | Measured result on the synthetic fixtures |
|---|---|
| Can the same row count hide missing coverage? | Both samples had 500 rows. The routine-only sample contained 168 unique cases and zero critical cases, compared with 500 unique cases and 221 critical cases in the broad sample. |
| When does lexical overlap fail? | The incorrect negation had cosine 0.860 to the original reference, compared with 0.154 and 0.665 for the two correct paraphrases. |
| Can the aggregate rise alongside critical regression? | Model replacement rose from 72.0% to 88.6% overall and dropped from 89.6% to 78.7% on critical cases. Paired changes were 107 repairs and 24 regressions. On the strict release scenario, the overall interval was +12.6 to +21.0 pp and the critical floor held the release. |
| What changes under duplication? | The micro-average rose from 88.6% to 97.0%. The macro-average stayed at 88.6% and the critical rate at 78.7%. Failure rows rose from 57 to 120 because duplicated cases count as additional rows. |
| Does a weighted score clear every floor? | Baseline's weighted score was 87.4%, above the 85% minimum. Its faithfulness was 84.2%, below the independent 90% floor. |
| Can high judge accuracy hide failure misses? | In the 2%-prevalence scenario with configured sensitivity 35% and specificity 99%, realized accuracy was 97.8% and realized recall was 50.0%. The judge missed 5 of 10 failures. |
| How does prevalence affect annotator agreement? | The observed agreement was 90.6% at 2% and 20% failure prevalence under the same simulated error settings. Kappa was 0.228 and 0.737, respectively, as expected agreement changed. |
| Does pairing change the interval? | Near parity had a paired interval of −3.0 to +3.0 pp versus −5.8 to +5.6 pp under independent resampling. The paired interval crossed the −2 pp margin. The improvement case cleared it, while the degradation case had its full paired interval below it. |
| What changes when selective review is added? | Judge-only recall was 71.9%, with 16 missed failures at 45.19 hypothetical cost units. The hybrid selective strategy reached 91.2% recall, with five missed failures at 247.28 units. |

**Interpretation candidates for author review.** Inspect newly failing case
IDs before accepting a release that improves overall. Report judge recall and
the number of missed failures alongside accuracy, especially at low
prevalence. In the near-parity case, uncertainty about the tolerable loss
remains even though the point estimate equals zero.

**Limitations.** Cases share templates and the five version behaviors were
constructed. Independent reference standards, domain review, a defensible
sampling design and calibrated production costs are required for an empirical
release decision. The observed intervals quantify variation under these
resampling schemes on the fixed fixture.

The run produced 10 GIFs, 7 PNGs, 13 interactive plots, the HTML gallery and
18 CSVs. The quick and full case and version summary CSVs matched byte for
byte. Run-specific bootstrap records stay separate.

Offline Chrome 159 loaded the gallery and all 13 plot pages. The audited
actions covered nine scenario selections and the quality-gate camera drag and
reset. The audit recorded zero page or console errors and zero HTTP(S)
requests. Canvas and software WebGL emitted performance warnings. The browser
results describe this Windows run and viewport.

## Wilson endpoint check · 2026-12-11

**Hypothesis and configuration.** Recompute experiment 12 with
`--experiment uncertainty --no-gif --n-cases 200 --seed 7` and the same
environment after making the Wilson bounds exactly zero and one at the
corresponding boundary counts. Review the 20-case zero-success example.

**Observed.** For 0/20 successes, the Wilson interval was [0%, 16.1%] and the
untruncated normal interval was [0%, 0%]. The standalone interval chart and CSV
were saved under `outputs/review-uncertainty-s7/`. The full run keeps its
original floating-point results, which displayed the same bounds at this
precision.

**Interpretation candidate for author review.** The normal interval's
zero width at zero successes conceals sampling uncertainty. Both methods rely
on the binomial sampling model. The 200-case fixture is exported by the CLI;
the interval example itself uses its own integer counts.

## Preview candidates · author review required

| Full-run export | Bytes | Reason to inspect |
|---|---:|---|
| `animations/07_quality_gate_animation.gif` | 44,784 | One independent floor blocks a version that clears the weighted floor. |
| `animations/09_judge_calibration.gif` | 76,331 | False negatives stay visible alongside evaluator accuracy. |
| `figures/13_bootstrap_distribution.png` | 47,300 | The paired and independent intervals separate visually around the prespecified margin. |

All three are regenerable ignored files. The local asset audit records SHA-256
hashes for review and comparison.
