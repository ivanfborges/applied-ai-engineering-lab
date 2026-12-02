# Production RAG visual laboratory

This offline extension asks which optimizations preserve **useful answers** when
sources, traffic and dependencies change. All requests, vectors, service times,
failures, quality labels and prices are synthetic. Only local Python replay/export
timings are measured. No model, embedding service or database is contacted.

The original [analytical study](README.md) and its dated [notes](notes.md) remain
separate experiments. This lab extends their cache mechanism, rather than
relabeling the original execution as a new benchmark. Interpretation and preview
publication require author review.

The fictional shop categories are refund, shipping, payment, support, account
and unsupported requests. Tenant and permission fingerprints partition reuse;
the global knowledge update changes the refund fact from 30 to 15. Other facts
can remain textually correct while their cached provenance is obsolete.

## Install and run

From the repository root, use Python 3.11+ and the canonical dependency contract:

```powershell
python -m pip install -r requirements.txt
# Smaller alternative: all visual/app dependencies are already in this extra.
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/88-rag-in-production/visualize.py
python 06-rag-semantic-search/88-rag-in-production/visualize.py --all --quick
python 06-rag-semantic-search/88-rag-in-production/visualize.py --all --seed 42 --requests 5000
python 06-rag-semantic-search/88-rag-in-production/visualize.py --visualization semantic-cache --no-gif
python 06-rag-semantic-search/88-rag-in-production/visualize.py --visualization fallback --visualization monitoring --show
```

The default generates all thirteen groups using 1,500 requests; quick mode uses
250 requests, 16 grid configurations and 100 golden requests. Full mode uses 96
grid configurations and 240 golden requests. `--requests` accepts 5–10,000;
the optional UI accepts 100–10,000. `--out` must name a new directory. Existing
records are never overwritten. `--show` opens only the index.

Open the printed `outputs/<run>/index.html` locally. Plotly JavaScript is embedded
in each HTML; GIFs use Matplotlib/Pillow, without FFmpeg. The index links every
visual and the raw results. Full galleries, CSVs, JSONs and browser diagnostics
remain ignored. Only the selected README previews are Git candidates.

For arbitrary parameter combinations, launch the optional local app:

```powershell
python -m streamlit run 06-rag-semantic-search/88-rag-in-production/playground.py --server.address=127.0.0.1 --server.fileWatcherType=none --browser.gatherUsageStats=false
```

The exported playground HTML shows recorded presets. The Streamlit app reruns
the same Python core; it does not pretend that a static HTML page executes Python.
Controls cover workload/repetition/popularity, TTL and threshold, version keys,
top-k, retrieval quality, context, model routing, prices, failure probabilities,
global deadline, resilience policy, window size and SLO. Sampled correlation IDs
expose per-stage traces. Changing only prices preserves the request outcomes.

## Shared serving model

[production_rag_simulator.py](production_rag_simulator.py) implements a numeric
single-worker FIFO queue, authorization, response-cache lookup, cold start,
embedding, retrieval, optional reranking, context assembly, generation, bounded
retry/fallback, sampled validation, cache write and response. An offline evaluator
then charges its own hypothetical cost. It adds no serving latency. There are no
simulation sleeps. Global deadlines include queue time; expired waiting requests
leave without consuming more worker time. The fixed-stage control deliberately
allows end-to-end deadline overruns.

Every configuration receives the same immutable request events and potential
failure/quality draws. Different policies can change queueing and cache history;
their realized latencies need not match. Primary retries have at most three
attempts with seeded exponential jitter. A breaker allows a HALF_OPEN probe after
its reset interval. The same shared-dependency draw can fail both models.

The cache reuses [from_scratch.py](from_scratch.py): bounded FIFO capacity 128,
absolute TTL in elapsed milliseconds, exact SHA256 keys and exhaustive cosine
search among eligible entries. Tenant, permission revision, knowledge version,
prompt/model/embedding/conversation scope are part of the key. Authentication and
effective-permission resolution are trusted inputs, not implemented security.
Version partitioning uses the **known index version**: it cannot guarantee that
source ingestion is complete. Snapshot truth is defined at request arrival.

Retrieval samples one relevant document's rank from a configured geometric model;
noise documents fill the remaining positions. Reranking promotes a present
relevant document. Each retained document needs 250 context tokens. There is no
text search engine or semantic entailment model. Generation uses configurable
small/large accuracy and duration assumptions. An imperfect sampled validator
can reject correct answers or accept unsupported ones. These deliberate controls
make error propagation visible without presenting a real RAG implementation.

## Metrics and equations

For valid cache-hit probability $H$, the marginal expectation is

$$E[T]=H E[T\mid\mathrm{hit}]+(1-H)E[T\mid\mathrm{miss}].$$

Group 02 constructs nested hit/miss masks from executed paths. It assumes valid
hits, ignores queue feedback and is distinct from actual serving-cache results.
Finite-sample means can differ from the marginal expectation. Percentiles are
computed on complete latency arrays; percentile averages are never used.

For unit vectors, cosine acceptance is $q^\top c\geq\tau$. The 3D boundary
$q^\top c_0=\tau$ lies on the unit sphere and has angular radius
$\arccos(\tau)$. Each labeled pair has its own cached vector; the displayed ring
is one reference pair's boundary. No embedding model is calibrated here.

Sequential time sums dependent stages. Parallel branch time is their maximum,
plus synchronization and all dependent stages. A dedicated explicit DAG model
adds queueing and contention; the serving simulator itself remains single-worker.

$$C_{\mathrm{tokens}}=\frac{N_{\mathrm{in}}p_{\mathrm{in}}+N_{\mathrm{out}}p_{\mathrm{out}}}{10^6}.$$

Base hypothetical prices are USD 1.50/6 per million input/output tokens. Small and
large primary models scale these by 0.6 and 2; fallback scales by 0.45. Every
attempt charges input; output is prorated by the allowed duration. Rate-limited
attempts produce zero output. Other stages have explicit small fixed charges.
This is assumed billing, including failed attempts, not a vendor invoice.
Infrastructure, cache storage, human review and streaming/TTFT are excluded.

$$P(S)=P(S_1)+(1-P(S_1))P(S_2\mid\neg S_1).$$

The execution-success identity uses generation-eligible requests. Unavailable or
ineligible fallback counts as non-success in the conditional term; independence
is not assumed. Fallback **attempted/executed** means a call was started, while
**completed** means it returned a candidate successfully. Correct fallback also
requires current supporting evidence, before final validation/delivery.

| Metric | Population / definition |
|---|---|
| Technical availability | Controlled delivery, including denials and validation abstention, divided by all requests; dependency failures and late responses fail |
| Correctness | Exact synthetic current-reference equality / all requests; `correct_per_answer` instead uses answered requests |
| Faithfulness proxy | Answer agrees with its recorded source fact for this question / answered requests |
| Useful rate | Correct, supported, fresh, authorized and within deadline / all requests |
| Task success | Useful answer for answerable authorized questions; abstention/denial for unsupported/unauthorized questions |
| Cache false-hit rate | Incorrect cache answers / cache hits, not an isolated equivalence-classifier error rate |
| Stale rate | Delivered answer's source version differs from current snapshot / all requests |
| Recall@k / MRR | Actual retrieval observations for answerable questions; cache bypass and failed retrieval are absent, not perfect scores |
| Citation validity proxy | Recorded `doc-` identifier / answered requests; an existing ID does not establish entailment |
| Cost per useful outcome | Total attempted operating cost / useful answers; null when none |
| P50/P95/P99 | Full completion distribution, including denials, errors and abstentions |

Rolling throughput is the number of arrivals divided by the window's arrival-time
span, not measured production completion capacity. Ingestion flags represent the
injected incident, not observed connector failures. Zero denominators are null.

## What each group teaches

The filenames below identify exports inside a generated gallery. They are not
public links to ignored assets. Each HTML includes assumptions near its chart.

| Group and exports | Variables / concept | Executed behavior and interpretation candidate | Boundary |
|---|---|---|---|
| 01 `01_rag_request_lifecycle.gif` | Five controlled requests, active stage/edge, tokens, cost and remaining time | Hit skips generation; primary failure reaches fallback; retrieval failure abstains; unsafe fixed caps overrun | Trace-driven paths, not a network implementation |
| 02 `02_cache_hit_rate_tradeoff.gif`, `02_cache_performance_dashboard.html` | Valid hit fraction, conditional expectation, full-distribution tails/cost | Mean falls while a miss tail can remain; assess tails separately | Counterfactual mixture, without cache-induced queue feedback |
| 03 `03_semantic_cache_threshold.gif`, `03_semantic_cache_3d.html`, `03_semantic_cache_precision_recall.png` | Cosine threshold, angular cap, pair labels and scope | Hard negatives survive common thresholds; larger threshold is not automatically a safe classifier | Constructed 3D vectors, no real embedding calibration |
| 04 `04_cache_invalidation.gif`, `04_ttl_freshness_tradeoff.html` | No expiry, short/long TTL, versioned keys, disabled cache on a clean paired workload | No-expiry reuse retains obsolete provenance after the update; known version partition avoids it | Source-ingestion lag is evaluated separately; TTL alone is no change notification |
| 05 `05_sequential_vs_parallel.gif`, `05_pipeline_waterfall.html` | Scheduling mode, independent branches, synchronization, contention/queue | Parallelism shortens the no-contention critical path; contention or waiting consumes the gain | Explicit DAG arithmetic, no measured concurrent implementation |
| 06 `06_tail_latency.gif`, `06_latency_distribution_dashboard.html` | Histograms, boxes, ECDF, quantiles, windows; seeded equal-mean slow paths | Equal means conceal different tails; request deadlines truncate observed completion | GIF is a labeled distribution construction; HTML uses actual simulated serving rows |
| 07 `07_cumulative_operating_cost.gif`, `07_token_cost_surface.html`, `07_cost_breakdown.html` | Input/output tokens, stage charges, attempted work and cumulative cost | Retry control costs more here; cache can reduce cost while repeating errors | Token surface is arithmetic, with hypothetical prices |
| 08 `08_failure_injection.gif`, `08_circuit_breaker.gif`, `08_resilience_dashboard.html` | Outage phase, retries, fallback, correlated dependency and breaker state | Breaker records CLOSED/OPEN/HALF_OPEN; shared outage degrades both-model resilience | Failure and recovery distributions are prescribed |
| 09 `09_deadline_budget.gif`, `09_timeout_policy_comparison.html` | Primary cap and fixed/global/reserved/adaptive allocation | Fixed caps can overrun globally; a reserved budget enables some fallback | Cancellation is numeric, not a network cancellation guarantee |
| 10 `10_pareto_frontier.gif`, `10_rag_pareto_frontier_3d.html` | 96 cost/P95/useful objectives, quality/latency/availability/staleness constraints | Dominated points are computed; infeasible points cannot win the feasible frontier | Grid couples TTL/context/threshold to other parameters; no isolated causal claims or optimum outside the grid |
| 11 `11_monitoring_incidents.gif`, `11_production_monitoring_dashboard.html` | 24 metrics, windows 20/50/100, adjustable P95 SLO | Availability, source age and useful outcomes can diverge during incidents | Synthetic telemetry, no certified production SLO |
| 12 `12_continuous_evaluation.gif`, `12_quality_regression_dashboard.html` | Five versions, fixed golden labels, separate calibration, nominal Wilson intervals and gates | Short-context version retains technical availability while losing all useful answers; gate rejects it | Repeated query families are not independent Bernoulli observations; intervals are diagnostics |
| 13 `13_production_playground.html`, optional `playground.py` | Recorded presets versus arbitrary shared-core reruns | Actual replay recomputes outcomes and cost for controls; traces show stage consequences | Static HTML has no arbitrary recomputation; Python app required |

The useful-quality/cost/P95 frontier minimizes the first two objectives and
maximizes useful rate. A point dominates another only if it is at least as good
in all three and strictly better in one; ties remain non-dominated. Hard
constraints filter before recomputing dominance. No smooth empirical surface is
fitted to sparse measured points.

## Executed record — 2026-12-02

**Hypothesis:** reuse, resilience and parallelism can save attempted work while
trading freshness, supported correctness, queueing and deadlines. Healthy delivery
can mask semantic regression.

**Configuration:** `--all --seed 42 --requests 1500`; 12 named paired serving
configurations, 96 grid cells, 16 deadline policies, five clean freshness controls,
five lifecycle requests, 240 held-out constructed semantic pairs; 120 independent
calibration pairs and a separate 240-request golden workload for five versions.
Python 3.11.14, NumPy 2.4.6, pandas 3.1.1, Matplotlib 3.11.2, Pillow 12.3.0,
Plotly 6.9.0. Local record: `outputs/visual-full-reviewed-20261202/manifest.json`.

| Paired serving configuration | Technical availability | Useful/request | P95 modeled ms | Total hypothetical USD |
|---|---:|---:|---:|---:|
| No resilience | 56.20% | 44.80% | 1,579 | 5.81346 |
| Bounded retry | 60.33% | 48.00% | 1,600 | 7.93231 |
| Deadline fallback | 87.20% | 68.47% | 1,579 | 6.44875 |
| Versioned exact + fallback | 88.07% | 70.33% | 1,579 | 5.67790 |
| Semantic cache, threshold 0.97 | 94.20% | 61.47% | 1,402.49 | 4.36034 |
| Breaker + fallback | 86.93% | 68.60% | 1,579 | 5.20079 |
| Shared dependency outage | 74.33% | 57.87% | 1,579 | 4.80109 |

**Results:** exact versioned hits were 11.73%; semantic hits were 34.07%, with
lower useful rate despite better delivery and cost. Unversioned no-expiry serving
had 5.13% stale responses. The separate ingestion-lag control had 1.00% stale
responses despite versioned keys. On the golden workload, baseline useful rate
was 73.75%; the short-context version was 0% with unchanged 95.42% technical
availability and conditional Recall@k of 1.0. Its useful Wilson diagnostic was
approximately [0%, 1.58%]. Calibration found no threshold meeting precision
at least 0.95 with five accepted pairs, so the corrected version disabled semantic
reuse and used exact cache. The aggressive-cache version still passed the loose
illustrative release gates; passing these gates does not establish cache safety.

**Interpretation candidate — author review required:** inspect useful outcomes,
source provenance and conditional metric denominators alongside hits and delivery.
This fixture demonstrates why a cheap/available path can be unsuitable. The
no-expiry cache can nevertheless improve aggregate useful rate here by avoiding
failures on unchanged query families; aggregate gains do not excuse stale answers.

**Limitations:** one seed and designed incidents, synthetic quality labels,
geometric-rank retrieval, invented model behavior, idealized permissions,
single-worker queue, no real semantic judge or production prices. The grid is
bounded and partially coupled. Nominal Wilson intervals ignore repeated-family
dependence. No ranking here establishes which production architecture is best.

`manifest.json` records source/dependency versions, artifact hashes, configurations,
provenance, hypotheses and interpretation status. Request results and sampled
traces include separate local Python timings. Mechanical/trace/grid digests omit
those nondeterministic timings; rendered bytes may depend on library versions.
The initial quick/full runs remain separate historical records. The reviewed
edition corrects the monitoring menu's initial window label and bounds the
incident-animation frame count; the numerical serving workload is unchanged.
The dated original analytical record was not overwritten.

## Verification and review

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/88-rag-in-production
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
node --check 06-rag-semantic-search/88-rag-in-production/pareto_controls.js
git diff --check
```

[Core tests](tests/test_visual_core.py) check scope/TTL/version isolation,
correctness/support, deadlines, charged attempts, breaker transitions, shared
failures, metric arithmetic, cosine, dependency scheduling, dominance and seeded
reproducibility. [Export tests](tests/test_visual_exports.py) render real temporary
Pillow/HTML outputs. [AppTest](tests/test_playground.py) verifies parameter-driven
reruns. These complement the original [cache/serving tests](tests/test_production.py).

Executed local verification: 85 topic cases passed; the two export cases were
then rerun successfully with an added monitoring-menu regression assertion.
Repository parsing covered 680 Python files; internal links covered 2,602 links
in 404 Markdown files; offline dependency checking found 103 compatible packages.
JavaScript syntax and whitespace checks passed. All 27 visual artifacts were
nonempty and hash-checked, every GIF frame decoded, and a second numerical replay
matched mechanics, trace and grid digests. Four selected previews are byte-identical
to the visually inspected full-run candidates.

Offline headless Chrome completed 34 checks over all 13 HTML pages, including 3D
rotation/threshold geometry, numeric cost/dominance oracles, infeasible constraints,
window selection and SLO recomputation: zero JavaScript errors or HTTP requests.
Six Canvas2D/WebGL performance warnings were recorded with software rendering.
The running Streamlit agent API returned four ready snapshots; a browser price
change updated cost across 12 metric cards, with no exception or horizontal
overflow. Five Vega initialization/domain warnings were observed; the inspected
charts rendered. These checks do not establish mobile/accessibility coverage,
native GPU behavior, GitHub rendering, clean installation, CI or production safety.

Before publishing, review pair/golden labels, source-age policy, model assumptions,
hypothetical fees, metric denominators, calibration constraints, release gates and
selected previews. Root EN/PT progress and the module index are deliberately
unchanged during this visual-review phase, as requested. Suggested future work,
not executed: multiple seeds with paired uncertainty, realistic multi-worker
arrival/service models, independently judged text answers and a real retrieval
corpus with permission changes.
