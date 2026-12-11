# Day 107 visual lab · Monitoring LLM Applications

Follow synthetic observations from claim labels to application-level alerts.
The [analytical study](README.md) uses a separate deterministic 100-task
fixture. The visual lab uses seeded draws and declares its models below.

## Run locally

Use stable Python 3.11 or newer. NumPy generates draws and handles arrays,
Matplotlib renders figures, PillowWriter encodes GIFs and Plotly is embedded
in the HTML files. The existing [project dependencies](../../pyproject.toml)
cover all four libraries and the focused test suite.

```powershell
python -m pip install -e ".[dev]"
python 08-mlops-llmops/107-monitoring-llm/visualizations.py --list
python 08-mlops-llmops/107-monitoring-llm/visualizations.py --all --quick --seed 42
python 08-mlops-llmops/107-monitoring-llm/visualizations.py --all --seed 42
python 08-mlops-llmops/107-monitoring-llm/visualizations.py --only latency --seed 7
python 08-mlops-llmops/107-monitoring-llm/visualizations.py --only pareto --only monitoring --quick
python scripts/validate_repo.py tests --scope 08-mlops-llmops/107-monitoring-llm
```

Each run creates a new UTC-stamped directory under the topic's ignored
`outputs/` folder. With `--output-dir PATH` the generator uses that
directory as the parent. Open the run's `index.html` or any named HTML
directly in a browser. There is no application server. The 3D views use
WebGL and have 2D projections or a heatmap for reading the same relationships.
No external model, dataset, network resource or FFmpeg is needed to run the
installed lab. The browser audit is separate from generation.

Quick mode uses 12 frames, base banks of 640 draws, 400 sampling repetitions
and 32 replay windows. Standard mode uses 30 frames, base banks of 2,500 draws,
2,000 sampling repetitions and 60 replay windows. Latency has a larger draw
bank so the volume control can vary. `--frames` accepts 9–60 and `--fps`
accepts 1–24. Some charts advance through discrete stages. Actual GIF frame
counts can be smaller when identical adjacent frames are coalesced.

The three output classes are self-contained HTMLs, scientific raster
exports, and the local CSV/JSON record. `lab_run.json` captures each run's
configuration, results, dependency versions, sizes and SHA-256 hashes. All
exports stay in the run directory. Use the [dated results and preview
recommendations](VISUAL_RESULTS.md) when comparing runs or considering
publication.

## Experiments

| CLI selection | What to examine | Local exports |
|---|---|---|
| `groundedness` | Step from question and retrieval to individual claims moving into a 3×3 evidence–factuality matrix. Compare complete, unresolved and claimless cases. Switch to the synthetic population to change source reliability, support probability, error probability and maximum reply length. | `01_groundedness_and_hallucination.gif` · `01_claim_evaluation_interactive.html` |
| `toxicity` | Sweep a score threshold across overlapping beta distributions. Use the confusion matrix, ROC and precision–recall operating points, prevalence comparison and empirical cost curve to examine a policy change. | `02_toxicity_threshold_animation.gif` · `02_toxicity_classifier_interactive.html` |
| `latency` | Hold the population median fixed while changing dispersion. Add a slow-request mixture, then vary its frequency, multiplier, volume, SLO and client timeout. Compare the empirical ECDF with the untruncated lognormal distribution. | `03_latency_distribution_evolution.gif` · `03_tail_latency_interactive.html` |
| `streaming` | Scrub the request lifecycle and change queue, retrieval, input/output size and the modeled prefill/decode rates. Compare model and delivered TTFT, including full-output buffering. | `04_llm_inference_timeline.gif` · `04_streaming_latency_interactive.html` |
| `context` | Grow a conversation under five context policies. Change turn count, retrieved chunk count/size and the cap. Check cumulative tokens, inference spend and the explicit information retention proxy. | `05_context_inflation_animation.gif` · `05_token_consumption_interactive.html` |
| `cost` | Vary hypothetical prices, usage, first-attempt acceptance, retry probability and evaluation costs. Inspect realized cost per call, per task and per accepted task, plus the expected break-even point. | `06_cost_per_success_animation.gif` · `06_llm_cost_simulator.html` |
| `pareto` | Rotate the cloud of 144 discrete application settings and inspect the parameters for each point. Adjust all five SLO limits and compare global and feasible frontiers in 3D and three projections. | `07_quality_latency_cost_3d.html` · `07_pareto_frontier.png` · `07_optimization_landscape.gif` |
| `sampling` | Select one of six sample sizes and a particular Monte Carlo repetition. Compare Wilson intervals, zero-count upper bounds and estimation error under uniform, risk-pooled and weighted review. | `08_sampling_uncertainty_animation.gif` · `08_statistical_monitoring_interactive.html` |
| `evaluator` | Change sensitivity, specificity, prevalence and review count. Locate the operating point on the 3D surface and signed-bias heatmap, then compare sampling distributions. | `09_evaluator_bias_3d.html` · `09_evaluator_bias_heatmap.png` · `09_evaluator_bias_animation.gif` |
| `monitoring` | Replay a candidate deployment and investigate each independent mechanism. Compare delayed reviews with simulator truth, adjust SLOs and alert persistence, and inspect trace joins and rollback. | `10_production_monitoring_dashboard.gif` · `10_production_monitoring_dashboard.html` · `10_synthetic_telemetry.csv` |
| `architecture` | Track one request and its telemetry across serving, guardrails, observability, evaluation and incident response. The architecture is conceptual and runs entirely locally. | `11_llm_monitoring_architecture.gif` · `11_llm_monitoring_architecture.png` |

## Model assumptions and production reading

### 1. Evidence, facts and denominators

The example supplies synthetic claim labels and does no text classification.
One fabricated policy corpus includes a supporting but stale 90-day rule,
while a current independent source gives 30 days. In the simulated population,
support is drawn with probability $s$. A baseline factual error has
probability $e$. Under the model, a supported claim is also false when its
sampled source is stale with probability $1-r$. Thus the expected false rate
among supported claims is $1-r(1-e)$. The model can give unsupported correct
and false claims either insufficient or contradictory evidence, with
contradiction probabilities 0.18 and 0.55 respectively. Factuality is masked
for 10% of claims. These conditional dependencies illustrate a sourcing
failure and carry no estimate of how an actual LLM behaves.

A verified false claim makes its reply a known positive even when another
claim is unresolved. A clean reply needs all its claims resolved as correct.
Claim-level false rate uses resolved claims. Reply-level rate uses
determinate claim-bearing replies. An empty review adds no claims. Micro
groundedness weights claims equally, while macro weights replies equally.
One supported claim in a one-claim reply and zero supported claims in a
four-claim reply yield 20% micro and 50% macro. Production decisions should
also use claim extraction quality, retrieved versions and verification scope.

### 2. Toxicity, prevalence and the decision threshold

The conditional scores come from synthetic Beta(6, 4) and Beta(3, 7)
distributions. Equal thresholds use the same rule $s_i\ge\tau$ and tied
scores enter the ROC and PR curves together. Small changes in prevalence
can substantially change precision with little change in conditional
ranking. The rare cohort also shows the accuracy of predicting safe for
every response, alongside its missed-event count at the chosen threshold.
The loss curve is $(c_{FP}FP+c_{FN}FN)/n$ on this fixture. Choosing its
minimum is an illustration. Application policy requires independent
reference labels and separate validation of a chosen threshold.

### 3. Latency mixtures and censoring

Base latency is $L=m\exp(\sigma Z)$ for a standard normal $Z$. An optional
slow mixture multiplies $L$ by the severity on requests selected by another
uniform draw. Requests past the client deadline are timeouts. Of the
remaining requests 1.5% are assigned terminal failure in expectation.
Only successful requests contribute to the empirical histogram, ECDF and
quantiles. The overall SLO requires delivery by its specified duration.
Failures and timeouts are misses. The analytical comparison is for the base
population, with quantiles $m\exp(\sigma\Phi^{-1}(p))$. The common draws make
parameter changes comparable. In production, a shorter timeout can make the
surviving latency tail look better while more requests fail.

### 4. Streaming timing

Prefill takes input tokens divided by the selected prefill rate. Decode
takes output tokens divided by the selected generation rate. The first
generated token appears one decode interval after prefill. In streaming mode
the first generated token is delivered immediately and a validation tail
precedes completion. In full-output buffering mode all output is delivered at
completion. TTFT is undefined with zero output tokens. Model TPOT and decode
throughput in this view require at least two. The model gives no token
cadence for an atomically delivered buffered response. Real serving has
batching, hardware, caching, transport and guardrail behavior absent here.

### 5. Context growth and information retention

The hard cap allocates budget to system, current query, tool definitions,
tool results, retrieval and history in that order. Unlimited history skips
pre-trimming, subject to that same cap. The sliding window keeps four turns,
summary retains a recent block plus a fixed summary, selective retrieval
keeps half the chunks rounded up, and compression uses 55% of history and
retrieval tokens rounded up. Retention is a constructed history-and-evidence
proxy. The models assign 78% history retention to the summary where applied,
85% retrieval retention to selection and 86% retention to compressed
segments before any cap truncation. Holding the task and output lengths
fixed makes context growth visible. Real policies need tests for context
relevance and critical omissions.

### 6. Cost and break-even

Input and output rates are expressed in hypothetical USD per million tokens.
One simulated logical task starts with one billed attempt and may retry once
after failure. Let $p$ be per-attempt acceptance and $r$ retry probability
conditional on failure. Under independent attempt outcomes, the expected
attempt count is $1+(1-p)r$ and eventual acceptance is $p[1+(1-p)r]$.
Inference and retrieval are billed per attempt. Evaluation is charged once
per task. Realized cost per accepted task divides the total for all
attempts by observed accepted logical tasks, and is undefined when none
succeed. The expected break-even curve compares the cost per expected
accepted task as economy first-pass acceptance varies. Retries in a real
application can be correlated and have different billing and latency.

### 7. Discrete model configurations and SLOs

Tiers, retrieval depth, output budget, compression, verification and retry
form the factorial grid. Groundedness and false-reply risk use bounded
constructed effects from these settings. First-attempt acceptance uses a
synthetic formula with both quality terms. Retry impacts expected acceptance
and expenditure. P95 comes from shared serving variability and an added
attempt delay. The third objective maximizes expected task acceptance while
the other two minimize P95 and expected cost per accepted task. Feasibility
also includes groundedness and hallucination limits. Boundaries are
inclusive. Duplicate objective vectors cannot dominate one another. The
feasible frontier is computed within the feasible subset and can differ
from the global frontier. All tiers are hypothetical.

### 8. Uncertainty under uniform and stratified review

The population mixes 90% general traffic at 1% hallucination prevalence
and 10% high-risk traffic at 16%, giving 2.5% overall prevalence. Uniform
sampling uses binomial counts. A stratified draw uses half of its review
budget in each stratum. Pooling raw counts targets an equal traffic mix.
The weighted estimator is $\sum_h W_h \hat p_h$ with population weights
$(0.9,0.1)$. Intervals shown for uniform sampling use the nominal 95%
Wilson method. The repeated sample measures empirical coverage, which
can differ from 95% for discrete counts. Zero observed failures gives a
positive upper bound. Real review programs must address conversations
as clusters, varying inclusion probabilities and imperfect labels.

### 9. Evaluator sensitivity and specificity

Detected prevalence is $Se\,p+(1-Sp)(1-p)$. The surface covers continuous
sensitivity and specificity. The heatmap subtracts true prevalence. The
simulations show variation at several sample sizes around the same biased
detected rate. The offline browser draws exact binomial marginal quantiles
using a shared uniform bank. Python's GIF and report use conditional
binomial draws for true and false positives. Their empirical replicates can
differ at the same settings. Bigger samples reduce estimator variance.
Calibration against domain labels is needed to address measurement bias.

### 10. Request-level replay and incident response

Traffic grows before deployment. A ramp starts after the candidate is live,
is partially mitigated and ends at rollback. Independent switches change
retrieval support, source factuality, context length, provider elapsed time
and the judge's false-positive rate. Provider degradation affects time,
while stale sources affect factuality and acceptance. Evaluator v2 changes
only classification of reviewed replies. It is pinned by serving cohort.
This preserves a traceable distinction between a genuine synthetic change
and a changed measurement. The dashed oracle lines are available only
because the labels are simulated.

Investigation, mitigation and rollback are scheduled events in the fixture.
Alerts follow the observations and thresholds currently selected in the replay.

The CSV represents one logical request per row with a unique request and
trace ID, serving minute, deployment and evaluator, terminal outcome,
elapsed time, billed tokens and modeled inference cost. Fields prefixed
`latent_` capture simulator truth for delivered replies. A review has a
sampled availability window, and the flag stays hidden in the replay until
that window. Blank values indicate a non-delivery or an unevaluated event
according to the field. The local CSV exposes eventual review flags for
audit. As-of analysis must filter by `review_ready_window`.

Each dashboard point pools raw events from the rolling serving window.
Semantic metrics pool the reviews available at that clock tick. Review
coverage divides available reviews by delivered replies. Groundedness
pools supported claims and total claims. Latency pools terminal elapsed
times, including failure and timeout observations. Incoming volume is per
minute, while token and cost counts use the rolling window. A signal
crossing its limit needs the configured minimum denominator, consecutive
breaches to open and consecutive passes to clear. Missing data breaks the
consecutive run without clearing an active alert. These SLO rules are
illustrative engineering policies and do not calibrate false-alarm
probability across repeated looks. Inspect denominators and trace examples
before treating a chart change as a release diagnosis.

### 11. Architecture and trace joins

The request path includes retrieval, inference and an output guardrail.
Operational telemetry can arrive immediately. Sampled evaluation arrives
later and uses the same trace identifier to connect quality with serving
context. Metrics, logs and traces support diagnosis. The dashboard watches
aggregate indicators and raises alerts for investigation. A human can
review examples and approve a corrective deployment. The design is
analogous to a managed serving service, model endpoint, OpenTelemetry,
monitoring system and analytics store. All diagram events are conceptual.

## Source files

- CLI, asset registry, telemetry export and run record. [visualizations.py](visualizations.py)
- Numerical models and the request-level monitor. [visual_models.py](visual_models.py) · [visual_monitoring.py](visual_monitoring.py)
- Matplotlib renderer and offline HTML bundler. [visual_render.py](visual_render.py) · [visual_html.py](visual_html.py)
- Interactive chart controls and dashboard replay. [visual_interactive.js](visual_interactive.js) · [visual_charts.js](visual_charts.js) · [visual_dashboard.js](visual_dashboard.js)
- Focused numerical and real-export tests. [test_visual_models.py](tests/test_visual_models.py) · [test_visual_exports.py](tests/test_visual_exports.py)
