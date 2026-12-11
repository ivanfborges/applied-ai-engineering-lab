# Visual lab for inference APIs

[Day 105 overview](README.md) · [Technical notes](notes.md) · [Dated results](VISUAL_RESULTS.md)

Trace when a request reaches inference, see how work accumulates around a
queue, and compare recovery policies using the same synthetic scenario. For a
first pass, run the validation, queueing and retries topics.

## Reproduce locally

Install the canonical dependencies in an isolated Python 3.11+ environment.
The lab uses the repository's NumPy, Matplotlib, Pillow and Plotly dependencies.
The `mlops` extra supplies FastAPI, Pydantic and HTTPX. The `dev` extra supplies
pytest. A browser with WebGL displays the 3D HTML surfaces. Plotly is bundled
into the exports for local opening.

From this topic directory:

```powershell
python visualizations.py --list
python visualizations.py --all --quick --seed 42
python visualizations.py --all --seed 42
python visualizations.py --topic queueing --topic concurrency --topic retries --topic inference --quick
python visualizations.py --all --show
python visualizations.py --topic dashboard --quick --output-dir ./outputs/custom
```

The runner prints the new UTC-dated directory under `outputs/api-visual-lab/`
or your custom parent. Open the HTML from its `interactive/` directory.
`--show` opens a local gallery of links to the files. Save-only mode uses the
Agg backend. `--quick` reduces frame counts, arrival counts, sampled workloads
and grid resolution. Each completed run retains its configuration, recorded
observations and versions in `run.json`. The seed controls the synthetic
inputs. Clock readings and generated request IDs vary across runs.

[Entry point](visualizations.py) · [Data and experiments](visual_data.py) ·
[Architecture animations](visual_flow.py) · [Plots and surfaces](visual_plots.py) ·
[Dashboard source](api_dashboard.html) · [Focused tests](tests/test_visualizations.py)

## Export catalog

File names below refer to generated outputs. The HTTP evidence is local ASGI
execution via the existing Day 105 app. The execution comparison uses small
ASGI endpoints of its own.

| Topic | Exports | What to look for |
|---|---|---|
| `lifecycle` | `api_request_lifecycle.gif` | The request highlights each gate and takes an early return on invalid input or model unavailability. Authentication, preprocessing and elapsed times are illustrative. |
| `validation` | `request_validation.gif`, `contract_test_matrix.png` | Compare six authored JSON inputs, expected and returned HTTP status, and whether the scorer ran. A direct Pydantic coercion check accepts some inputs the strict HTTP route rejects. |
| `concurrency` | `async_concurrency.gif`, `execution_timeline.png`, `concurrency_results.csv` | Orange shows time before a work slot starts, blue shows the work interval containing an artificial I/O wait, and diamonds mark handler completion. Follow the active, waiting and done counts. |
| `queueing` | `queueing_latency.png`, `queueing_waiting_vs_service.png`, `queueing_surface_3d.html`, `queue_saturation.gif`, `queueing_results.csv` | Mean execution time is constant at a fixed service rate. A longer queue drives the response-time curve. The 3D floor markers flag configurations with undefined stationary means. |
| `little-law` | `little_law_surface_3d.html`, `little_law_heatmap.png` | Hover over operating points. 10 req/s at 0.1 s, 100 at 0.4 s and 200 at 1 s yield 1, 40 and 200 average requests in flight. |
| `latency` | `latency_decomposition.png`, `latency_distribution.png`, `latency_ecdf.png`, `latency_percentiles.png`, `latency_observations.csv` | Compare stage means, shared-bin histograms, the upper empirical CDF and boxplots. The slower-model and cold-start scenarios can have similar means and visibly different tails. |
| `retries` | `retry_strategies.gif`, `exponential_backoff.png`, `retry_traffic_comparison.png`, `retry_results.csv`, `retry_attempts.csv` | Compare attempt times by client and count retries in 100 ms bins. Crosses mark failed attempts and diamonds mark success. Watch how a synchronized first batch, a budget and a fixed recovery time shape retries together. |
| `protocols` | `rest_vs_grpc.gif`, `grpc_streaming_patterns.gif` | Compare JSON and native gRPC message boundaries, then follow the direction of messages in unary, client-streaming, server-streaming and bidirectional calls. |
| `failures` | `api_failure_propagation.gif`, `http_error_decision_matrix.png` | Use the error origin and evidence label with the HTTP status. 200, 422, 500 and 503 are actual local responses. Gateway 429 and 504 are conceptual and their codes are illustrative. |
| `inference` | `inference_surface_3d.html`, `inference_decision_regions.png`, `inference_contour.png`, `inference_sigmoid.png`, `inference_boundary_animation.gif` | Move the income slider and study the 0.5 threshold plane. Every plotted grid point is evaluated with the Day 105 request schema and scorer. |
| `jobs` | `async_ai_job_processing.gif`, `job_state_transitions.png`, `job_processing_timeline.png` | Follow two workers, queued work and terminal outcomes. The dots in the timeline indicate a conceptual HTTP 202, and the diamonds show when a synchronous client could receive a terminal result. |
| `production` | `api_versioning.gif`, `idempotency.gif`, `liveness_vs_readiness.gif` | Compare both directions of contract evolution and retry after a lost response. Readiness and liveness are observed on two local app fixtures. Persisted deduplication and version evolution are conceptual. |
| `dashboard` | `api_system_dashboard.html` | Change demand, per-worker capacity, mean inference floor, network delay, concurrency, dependency failure probability and retry settings. Compare the finite simulation with a separate analytical reference. |

## Models and scope

**Contracts.** The validation visual uses the strict endpoint for HTTP outcomes,
then calls Pydantic separately with `strict=False` while keeping the same schema.
An instrumented scorer records whether validation allowed it to run. Wrong
units, provenance or time of availability can pass JSON validation. The scoring
coefficients and 0.5 threshold are educational and uncalibrated.
[Day 105 score and feature bounds](notes.md)

**Measured concurrency.** Each mode admits a batch of requests to local
ASGI handlers. A blocking sleep occupies the event loop in the blocking mode.
An asynchronous sleep yields control. The other modes allow two worker threads
or two concurrent coroutines. All work start and end offsets use one
`perf_counter()` origin per mode. The display reports completion throughput
through the final work timestamp. Application setup and effects after the last
handler work interval are outside the measurement. This probes artificial I/O
wait and scheduling in one runtime. It gives no CPU/GPU speedup or network SLO.
[Python asyncio tasks](https://docs.python.org/3.11/library/asyncio-task.html)

**Queueing.** For arrival rate $\lambda$ and service rate $\mu$,

$$
\rho = \lambda/\mu,\qquad
W = \frac{1}{\mu-\lambda},\qquad
W_q = \frac{\rho}{\mu-\lambda},\qquad
L = \lambda W.
$$

The formulas require $0 \le \lambda < \mu$. In the simulation, a single initially
empty FCFS server has an unbounded buffer, exponential interarrival and service
draws, and no cancellation. Arrival rates are 4, 8 and 12 req/s against a service
rate of 10 req/s. The default run samples 40,000 arrivals per case and discards
the first 4,000 as warm-up. Quick mode uses 5,000 and 500. The observed cohort
runs from the first post-warm-up arrival through the last arrival and drains to
the last departure, so no observed requests are censored. The animation
replays a shorter independent window from time zero using the same seeded
generator. It reports arrival, queue, service and departure counts at each
panel's own simulated time. The overloaded panel and its CSV summary describe
a finite trajectory. Little's Law relates steady-state averages at a common
boundary. The in-flight count includes work waiting and executing.

**Latency.** The five synthetic workloads share the same lognormal stage draws.
The slower scorer adds 25 ms to inference. Saturation adds an exponential queue
delay, cold starts add 550 ms to infrequent inference samples, and the slow
dependency adds remote I/O wait to selected network samples. Quick mode uses
500 rows per scenario, the default 3,000. The histogram uses shared bins and the
ECDF uses ranks from each workload. p50, p90, p95 and p99 use NumPy's linear
interpolation on total latency, with rank $h=(n-1)q$ for quantile fraction $q$.
[NumPy percentile methods](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html)

**Retries.** The first retry uses $k=0$. The exponential delay is
$\min(d_{\max},d_0 2^k)$ and full jitter samples uniformly between zero and
that bound. Initial calls occur together at time zero. The outage recovers at
0.52 s, the deadline is 2.2 s, and each client gets at most six retries.
Immediate retry uses a positive 75 ms interval, and exponential policies use a
150 ms initial delay and 700 ms cap. Calls before recovery fail before model
execution in this simulation. `additional_request_attempts` counts calls after
initial submission. `additional_inference_executions` is zero because each client
stops on the first success and the unavailable service executes no inference.
A timeout after an effect is a different case and needs an operation-level
idempotency policy.

**Jobs and deployment.** A two-worker model queues seven synthetic document
jobs, including a scripted cancellation before work starts and a failure in
the dependency path. Workers, OCR, LLMs, result storage, polling and optional
webhooks are illustrated. The job model uses seeded artificial durations and
no queue broker or provider. A RAG service can stream partial responses while
tracking a separate retrieval and generation deadline. An agent job can use a
durable receipt for a side effect so callers can reconcile a timeout without
repeating the effect. Those are design applications of the contracts.

**Dashboard.** The interactive page uses a distinct finite discrete-event
simulation. Seeded Poisson arrivals and exponential work have mean service
time equal to the greater of the configured inference floor and the inverse
per-worker service capacity. An operation waits through half the round-trip
network delay on each side. Jobs can fail at a synthetic dependency and retry
with full jitter within a 2.5 s client deadline. Queued work is removed on
deadline and active work drains. Occupancy and queue size use time integrals
over the simulated window. Percentiles describe successful operations. The
analytical card uses the same nominal service mean with one worker and omits
network, abandonments and retries. Unstable analytical controls suppress
the stationary means. The dashboard contains neither the timing experiment's
measurements nor a capacity recommendation.

## Preview review

The complete runs stay under ignored `outputs/`. The following candidates
answer distinct questions and await author publication review.

| Candidate | How to read it |
|---|---|
| `request_validation.gif` | Follow the first rejected field and the eventual status. The numeric-string fixture also shows that direct Pydantic coercion can accept the object the strict HTTP endpoint rejected. |
| `execution_timeline.png` | Compare waiting and work intervals at a common elapsed-time scale. The candidate uses five requests with 25 ms artificial waits from a separate quick run. |
| `queue_saturation.gif` | Compare equal finite arrival counts at three rates and read each panel's simulated clock. The unstable panel illustrates backlog growth over its own observation window. |
| `retry_traffic_comparison.png` | Read individual attempt clusters next to the fixed-width aggregate bins. The recovery line helps explain why the immediate policy fails in this particular setup. |

These candidate names refer to local assets. The workflow and budgets are
described in the [repository's visual curation policy](../../docs/visual-assets.md).
