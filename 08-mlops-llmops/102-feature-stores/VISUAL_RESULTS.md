# Visual execution record — 2026-12-10

The standard gallery ran with `python -m visual_lab.run --all --seed 42` from
the Day 102 directory. The selected run is `outputs/2026-12-10T204214500914Z/`.
It is separate from the standard-library example documented in the [study notes](notes.md).
Earlier gallery iterations remain in their own dated output directories.

The run used Python 3.11.14 on Windows, NumPy 2.4.6, pandas 3.1.1,
scikit-learn 1.9.1, Matplotlib 3.11.2, Plotly 6.9.0, Pillow 12.3.0 and NetworkX
3.6.1. The fixture contains 72 customers, 56 study days, 12,592 synthetic
transactions, 12,107 observed transactions, 16,272 feature records across two
versions and 3,600 prediction requests. The gallery requested 20 frames at
8 fps and 90 dpi. The local report preserves experiment questions,
configurations, full results, candidate interpretations and file
hashes. The [reproduction guide](VISUAL_LAB.md) defines each denominator and cutoff.

## Observations and interpretations to review

| Hypothesis | Configuration and observed result | Interpretation candidate and limitation |
|---|---|---|
| The historical and online paths expose different data shapes. | At Jan 7 00:00 UTC, 4,937 source observations were known, 802 v1 records had been published to history and 144 requests were available for the historical path. A materialization wrote 72 entity keys. | An online layout can collapse history into one value per entity for a given definition. Counts describe only this in-memory fixture. |
| Joining the latest row by entity can expose future features. | At the Jan 5 16:40 UTC anchor with TTL 48 h, point-in-time counts for C000/C001/C002 were 14/8/18. The globally latest counts were 21/12/15, dated Feb 25–26. | Leakage concerns when a value became knowable. Its value can be lower or higher than the valid history. Three illustrated customers do not estimate prevalence. |
| Ingestion lag reduces raw coverage and can change historical features. | At Jan 4 12:00 UTC, shared events with delay multipliers 0 and 4 had 102/110 and 75/110 past observations available. The selected 24-hour count for C000 was 5 in both cases. | Raw coverage can change while the chosen snapshot's value stays constant. The raw sample and the customer-level metric cover different populations. |
| Aligned comparisons reveal skew that marginal distributions cannot explain. | Across 1,200 aligned requests, the control matched exactly. Seven-day versus three-day counts had MAE 7.903. Masking the amount field and zero-filling only in serving yielded 12.0% missingness mismatch with paired-present MAE 0. Same-transform activity cohorts had mean seven-day counts of 8.86 and 18.04. | Check error and missingness denominators separately. The difference between synthetic cohorts illustrates population shift without diagnosing a deployed system. |
| Publication delay and failures increase observed age beyond the ideal mean. | In 1,440 reads with a 75 min source delay and 150 min limit, 120 min batch refresh had mean age 149.5 min and 49.17% stale among present reads. The failed-job path had 171.32 min mean age, 58.41% stale and two failed attempts. The ideal mean was 60 min continuous and 59.5 min in the one-minute replay. | Delays, an irregular publication history and the sampling clock explain different parts of the gap. One simulated day supplies no reliability estimate for a real service. |
| The tolerated interval depends on ingestion delay. | In the 100-cell grid with a 120 min threshold and 0.10 job-failure probability, a 120 min schedule yielded 8.26% stale with zero ingestion delay and 76.52% stale with 80 min ingestion delay. | The same refresh schedule can satisfy different freshness budgets depending on inputs. Scheduled jobs per day is an operational proxy without monetary units. |
| Future snapshots can inflate offline model scores and serving skew can alter valid predictions. | The same 1,008 held-out requests were evaluated under four paths. The model table below includes the future fit and its valid replay. | Interpret offline scores only after verifying feature visibility. A fixed threshold and one synthetic split limit conclusions about decision quality. |
| Short TTL lowers coverage. | Across 198 requests at a 24 h freshness target, TTLs of 1 h and 48 h yielded 8.59% and 94.95% valid coverage. Expiration was 81.82% and 0.00%, respectively. | Strict expiry may improve served ages while removing usable predictions. The request grid and failure draws are constructed. |
| Breaking a reused contract has transitive impact. | The activity v1 definition fed two groups and four consumers. A breaking edit affected all four. A versioned migration switched only Recommendations to v2 while three consumers retained v1. | A version boundary can narrow impact when dependencies are declared and consumers pin versions. The graph contains illustrative dependencies. |
| Serving and recomputation can inspect different inputs and return different values. | C000's Jan 7 retrieval narrowed 113 entity-version rows to 13 effective, 12 available and 4 within TTL. One online dictionary probe returned 12 transactions, matching the selected history. Raw recomputation checked 12,592 rows for the entity and returned 14 transactions from its 245-event history. | Batch snapshot and raw recompute can use different effective cutoffs. These are counts and probes, with no measured latency. |

## Held-out model metrics

The run fitted on 2,520 requests through Feb 9 UTC. The last training label
window ended Feb 10 at 00:00 UTC, before the first Feb 11 test request. There
were 166 positives among 1,008 test requests. The intentionally invalid arm
selected a record effective after prediction in 1,006 test rows.

| Feature path | ROC-AUC | Average precision | Precision at 0.50 | Recall at 0.50 | F1 at 0.50 | Brier | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---|
| A · Correct | 0.534 | 0.182 | 0.000 | 0.000 | 0.000 | 0.138 | 842 / 0 / 166 / 0 |
| B · Future offline | 0.895 | 0.838 | 1.000 | 0.753 | 0.859 | 0.039 | 842 / 0 / 41 / 125 |
| B · Valid replay | 0.554 | 0.192 | 0.224 | 0.169 | 0.192 | 0.214 | 745 / 97 / 138 / 28 |
| C · Skewed serving | 0.484 | 0.155 | 0.000 | 0.000 | 0.000 | 0.141 | 842 / 0 / 166 / 0 |

A and C predicted no positives at the fixed threshold. B's valid replay
ranked rows slightly better than A here and had a worse Brier score. These
observations use one synthetic seed and one split, with no threshold search
or business-cost model. The effect of a changed serving contract also depends
on which inputs the model uses. The interpretation and policy choices remain
**pending author review**.

## Local browser verification

The focused repository runner passed 52 tests across the analytical store,
numerical visual simulations, Streamlit interactions and a real export smoke
test. The standard-library example also ran independently.

Chrome 158.0.8127.108 on Windows completed 49 checks through Playwright using
software rendering. The audit opened the eight HTML pages both directly from
disk and through a local server. It exercised offline lookup controls, freshness
thresholds, surface rotation and zoom, TTL and migration controls, the ten
Streamlit sections, the explicit model action and its CSV download. The pages
made zero observed external requests and reported zero JavaScript errors.
Chrome emitted six Canvas2D or WebGL performance warnings. This is local
desktop evidence with no cross-browser, mobile, accessibility or GPU benchmark.

## Preview candidates

The complete gallery contains 12 PNGs, 9 GIFs and 8 HTML pages, plus three
CSV files and a run report. The artifact audit verified all 32 checksums
listed in the report, decoded each GIF frame and verified every PNG. All
outputs are local and ignored. The four
candidates below were inspected in the selected run and await authorization to
be copied into a public preview directory.

| Candidate | Bytes | What it answers |
|---|---:|---|
| `01_feature_store_architecture.png` | 34,855 | Where do historical reads and online publication diverge? |
| `02_point_in_time_join.gif` | 318,924 | How does the eligible revision change as the prediction cutoff moves? |
| `06_freshness_tradeoff_surface.png` | 84,108 | Which combinations of cadence and lag meet the displayed age limit? |
| `07_temporal_leakage_model_comparison.png` | 34,175 | How do the valid and intentionally invalid feature paths score on the same held-out requests? |
