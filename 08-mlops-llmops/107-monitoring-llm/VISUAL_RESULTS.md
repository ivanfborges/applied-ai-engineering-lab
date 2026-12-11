# Day 107 visual experiment record · 2026-12-11

See the [lab guide](VISUAL_LAB.md) for assumptions, controls and commands.
The runs here use synthetic outcomes, costs and timings. The analytical
100-task experiment has its own [dated record](README.md#synthetic-experiment--2026-12-11).
Interpretations below are candidates for author review.

## Initial quick run

`20261211T145617556798Z-quick` used Windows, Python 3.11.14, NumPy 2.4.6,
Matplotlib 3.11.2, Plotly 6.9.0 and Pillow 12.3.0. The command used
`--all --quick --seed 42`, 12 requested frames at 6 FPS, 640 base draws
per relevant panel, 400 sampling repetitions and 32 dashboard windows.
GIFs with discrete states can coalesce repeated frames. The first run
exposed clipped outer node borders in the architecture diagram, and
Matplotlib substituted a bold weight for semibold. The next run uses
expanded diagram bounds and an explicit bold weight.

| Experiment and hypothesis | Quick-run observation |
|---|---|
| 01 · A claim's support and truth can disagree. Reply length changes weighting. | The five-claim walkthrough had 2 supported, 1 contradicted, 2 insufficient and 1 unresolved claim. The two-reply length example gave 50% macro and 20% micro grounding. |
| 02 · A common score rule can yield different precision at different prevalences. | At threshold 0.50, balanced precision was 235/262 (89.69%) and rare-event precision was 9/67 (13.43%). Predicting safe for all 640 rare-cohort examples would score 97.97% accuracy and miss all 13 labeled events. |
| 03 · The base population median can stay fixed as dispersion increases the tail. | With the same 640 draws and median 1.5 s, increasing sigma from 0.25 to 0.90 moved successful P95 from 2.278 s to 6.734 s. Both observed medians rounded to 1.500 s. All-task SLO misses rose from 2.50% to 18.28%. A separate 6% slow mixture at sigma 0.35 produced 7 timeouts and P95 of 6.554 s. |
| 04 · Buffering moves the delivery clock while leaving decode fixed. | At 1,200 input tokens and 60 output tokens, model TTFT was 1.509 s. Delivered TTFT was 1.509 s streaming and 2.960 s buffered. Model TPOT was 22.22 ms in both. |
| 05 · Shortening input lowers spend and can lose information in a specified model. | At turn 18 with five 360-token chunks and an 8,000-token cap, unlimited history used 90,360 cumulative billed tokens and USD 0.04977. Compression used 56,527 tokens and USD 0.03285 with a final modeled retention of 86%. |
| 06 · The lower cost per billed request may reverse once acceptance is required. | Economy had 740 attempts and 341 accepted tasks, compared with 644 attempts and 608 accepted tasks for Reliable. Economy cost USD 0.000946 per billed request and USD 0.002054 per accepted task. Reliable cost USD 0.001671 and USD 0.001770 respectively. |
| 07 · Feasibility can sharply narrow a discrete trade-off set. | 51 of 144 configured points were globally Pareto efficient. Three satisfied all five default SLO limits, and three were efficient in the feasible set. |
| 08 · Larger samples narrow uncertainty. Oversampling requires the population mix. | At n=20, 216/400 uniform samples had zero failures, with a Wilson upper bound of 16.11% for an observed zero. At n=10,000 the unweighted risk-sample mean was 8.50% and the weighted mean was 2.49% against 2.50% truth. At that size the empirical Wilson coverage was 94.75%. |
| 09 · Additional review cannot remove detector bias. | With prevalence 2%, sensitivity 90% and specificity 95%, the expected flag rate was 6.70%. Across 300 replicates the detected-rate SD fell from 2.66 percentage points at n=100 to 0.256 points at n=10,000, while the means stayed near 6.70%. |
| 10 · Operational and semantic alerts can occur at different times. | 2,880 requests were simulated. Acceptance opened at window 15, P95 at 16, and groundedness and evaluator-flag alerts at 19. Rollback was at 25. P95, acceptance and grounding recovered at 27, 30 and 31. The evaluator-flag alert remained active at the final clock tick. |
| 11 · One key can join the serving event and a later semantic review. | The architecture animation used one example trace ID across the conceptual paths. It represents the join that the replay's CSV exercises. |

The initial quick CSV had 2,833 delivered requests, 30 terminal failures
and 17 timeouts. Of the delivered requests, 853 were selected for eventual
review. End-of-run rolling coverage was 90 available reviews out of 770
delivered replies. Selection and availability have different denominators
and clocks.

The initial browser audit opened all ten interactive files offline in
Chrome. It recorded 22 checks, zero JavaScript errors and zero external
requests, with six WebGL-related warnings. The browser exercise covered
the selected local flows and one narrow viewport on the streaming page.

## Standard run

`20261211T151220760667Z-full` used the same Windows runtime, package
versions and seed. The command used `--all --seed 42`, 30 requested
frames at 6 FPS, 2,500 base draws, 2,000 sampling repetitions and 60 replay
windows. The run generated 11 GIFs, 10 standalone HTMLs, three PNGs and
one telemetry CSV, totaling 63,311,032 bytes before the local index and
JSON manifest. The architecture PNG shows the complete borders and a
reviewed rollout path returning to the RAG application. Numeric rows
in the manifests are selected controlled snapshots. Some GIF frames use
intermediate settings for animation.

| Comparison | Standard-run observation |
|---|---|
| Toxicity at threshold 0.50 | Precision was 89.84% in the balanced cohort and 15.88% in the 2% cohort. In the latter, 37 positives were found and 13 were missed. |
| Fixed base latency median | Successful P50 changed from 1.496 s to 1.479 s, and P95 from 2.300 s to 6.756 s, going from sigma 0.25 to 0.90. Overall SLO misses went from 1.16% to 15.32%. |
| Attempt cost and task cost | Economy cost USD 0.000946 per billed attempt and USD 0.002073 per accepted task. Reliable cost USD 0.001671 and USD 0.001807 respectively. The two policies ran on the same 2,500 task draws. |
| Pareto and feasibility | The run again had 144 points, 51 global frontier points and three feasible points. The feasible frontier had three points. |
| Prevalence and review allocation | At n=20, 1,203 of 2,000 samples observed zero failures. At n=10,000, empirical Wilson coverage was 95.15%, the pooled risk-sample mean was 8.50%, and the weighted mean was 2.50%. |
| Evaluator bias | Across 900 replicates the flag-rate SD was 2.51 percentage points at n=100 and 0.246 at n=10,000. Their means were 6.71% and 6.73% against a true prevalence of 2%. |

The standard replay contains 10,139 request-level events, of which 9,979
were delivered, 99 failed and 61 timed out. There were 2,942 selections
for eventual review. The rolling snapshots use the reviews available
at each specified minute.

| Rolling measure | Window 10 · baseline | Window 39 · before mitigation | Window 59 · end |
|---|---:|---:|---:|
| HTTP success | 98.59% | 98.93% | 98.23% |
| Accepted tasks | 92.73% | 70.93% | 91.47% |
| Reviewed groundedness | 93.64% | 73.62% | 94.40% |
| Available evaluator flags | 3.64% | 16.24% | 1.67% |
| Simulator false replies | 2.56% | 11.53% | 2.34% |
| Review coverage | 110 / 977 | 197 / 1,579 | 180 / 1,497 |
| P95 terminal elapsed time | 2.264 s | 6.820 s | 2.192 s |
| Inference USD per accepted task | 0.001389 | 0.003798 | 0.001404 |

P95 and acceptance alerts opened at 25, groundedness at 29 and
evaluator flags at 31. The scheduled mitigation was at 40 and rollback
at 48. The P95 alert cleared at 47. Acceptance, evaluator flags and
groundedness cleared at 50, 54 and 55. Check alert timing against threshold
persistence, review availability and the rolling window before drawing
conclusions about the effect of any intervention.

### Interpretation candidates

- Claim coverage and label quality change what a monitoring signal means.
  The weighting example and toy evaluator demonstrate distinct ways to
  hide or inflate an error rate. Domain annotations are needed to quantify
  those effects in a real system.
- Stable median latency can coexist with a materially slower tail.
  The observed successful tail also depends on which requests timed out.
  The fixed serving-time assumptions and constructed slow mixture limit
  transfer to real capacity or SLO planning.
- The cheaper billed-attempt policy produced the more expensive accepted
  task in both visual runs. That ordering depends on the declared
  acceptance, retry and pricing models. The Pareto plot preserves the
  separate objectives and adds all constraints without a weighted score.
- The delayed replay highlights when a signal becomes actionable under
  one illustrative policy. The detector switch, traffic mix, seeded
  outcome noise and review lag can all change that timing. The word
  “recovery” in the replay denotes an alert transition, with investigation
  and corrective actions provided by the scheduled scenario.

### Export verification

The byte size and SHA-256 of every requested export matched its manifest
on both runs. Pillow decoded every composited GIF frame and each PNG.
CSV checks reconciled unique request and trace IDs, terminal counts and
end-of-run review and cost totals. The standard browser audit repeated
22 checks across the ten standalone pages and gallery, including
control interactions, 3D rotation and zoom, and numerical comparisons to
the Python result. It recorded zero JavaScript errors and zero external
requests, with six software WebGL warnings. Verification used local
desktop Chrome and selected flows.

## Preview recommendations for author review

| Local candidate | Source run | Bytes | Why consider it |
|---|---|---:|---|
| `01_groundedness_and_hallucination.gif` | Standard | 269,328 | The animation maps a sourced but false claim and an unresolved claim into separate cells. |
| `07_pareto_frontier.png` | Standard | 119,407 | Three projections show global efficiency, feasibility and the result of combining constraints. |
| `10_production_monitoring_dashboard.gif` | Initial quick | 551,294 | The compact sequence shows acceptance, review delay, tail latency and recovery together. |

The three candidates total 940,029 bytes. The standard dashboard GIF is
2,166,109 bytes and its self-contained HTML is 8,030,380 bytes, so the
smaller replay is the suggested preview. The run manifests retain sizes
and SHA-256 hashes. Keep the complete galleries, CSV, JSON records and
browser evidence in ignored local run directories pending author review.
