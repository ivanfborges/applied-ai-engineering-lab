# Day 104 visual lab

[Study overview](README.md) · [Technical notes](notes.md) · [Dated experiment results](VISUAL_RESULTS.md)

Explore the clock of a synthetic model service. Compare delivery contracts
under one workload, see where queues accumulate, and vary the inputs to
capacity and latency models. All durations are simulated or analytical.
The cost inputs are hypothetical monetary units.

## Run locally

Use Python 3.11 or newer. From the repository root:

~~~powershell
python -m pip install -e ".[dev]"
python 08-mlops-llmops/104-model-serving-patterns/visualize_model_serving.py --quick
python 08-mlops-llmops/104-model-serving-patterns/visualize_model_serving.py --all
python 08-mlops-llmops/104-model-serving-patterns/visualize_model_serving.py --experiment queueing --seed 42
python scripts/validate_repo.py tests --scope 08-mlops-llmops/104-model-serving-patterns
~~~

Open the printed `index.html` as a local file. The index links to a new run
under the topic's ignored `outputs/` directory. Each chart includes Plotly
locally. Replay pages also use relative links to the GIFs in the same run.
Keep the run directory together when moving it. The GIF writer uses Pillow,
and figure export uses Matplotlib's noninteractive Agg backend.
[Plotly HTML export](https://plotly.com/python/interactive-html-export/)

- `--quick` includes the eight core experiments, 26 replay frames plus a
  final hold and 4 M/M/1 replicates. The full mode covers all twelve,
  44 replay frames plus a hold and 6 queue replicates. With
  `--experiment NAME --quick`, only the named experiment uses the quick profile.
- `--help` lists experiments and settings for rate, service capacity,
  simulated duration, traffic, workers, concurrency, queue, batch limits
  and delay, failures, retry policy, deadline, initialization, scaling and
  cost. `--output-dir PATH` chooses the parent of a new run. `--show` opens
  the resulting index in the local browser.
- Compare queue behavior with `--experiment saturation --arrival-rate 9
  --service-rate 10 --queue-capacity 3 --deadline 2 --traffic bursty`.
  Try `--experiment batching --batch-size 6 --batch-delay 0.2` or
  `--experiment streaming --tokens 1` for the single-token case.
- All time parameters on the command line use seconds. The generator records
  effective configuration, library versions, per-experiment metrics and the
  artifact inventory under `metrics/`. Some experiments use fixed,
  documented scenario fixtures to make comparisons readable.

## Experiments

| Experiment | Read or change the replay | Engineering question |
|---|---|---|
| Serving patterns | Scrub four panels on the shared clock. The offline snapshot releases at 3.4 s and persists scores, online returns after execution, output streaming delivers early, and async returns a receipt then persists the result. | Which deadline applies to acceptance, partial response, final response or data freshness? |
| Saturation and backpressure | Watch queue markers, busy slots, completed and rejected requests as offered load grows. Compare the same overload input with unbounded buffering, bounded rejection and one external deferral. | How can a latency percentile hide the requests that were dropped or still waiting? |
| Stationary M/M/1 | Move arrival and service capacity. Read analytical versus empirical mean, p50, p95, p99 and queue length, with replicate spread and response distributions. | Why does a stable stationary model require $\lambda<\mu$? |
| Quantitative 3D surfaces | Rotate and zoom. Change the range, operating point or logarithmic transform. The diagonal separates finite stationary values from masked configurations. | How quickly does the tail-sensitive operating margin change as $\mu-\lambda$ shrinks? |
| Batching | Follow batch IDs and slot turnover. Change timeout, overhead and displayed batch-size range. Compare $T(B)=a+bB$ with end-to-end p95 and a hypothetical memory model. | When does a throughput gain coexist with a worse client deadline? |
| Latency decomposition | Choose a network, queue, preprocessing, inference or cold-start preset. Change the serial stage inputs or inference speedup. | Why can accelerating a model have little effect on the critical path? |
| Token streaming | Scrub one token schedule and compare bytes represented as token counts delivered progressively versus all at completion. | Which metric changes when delivery begins earlier? TTFT, TPOT and completion answer different questions. |
| Async jobs | Follow acceptance, running, backoff, duplicate suppression and terminal states. Look at acceptance latency, queueing, retries and completion metrics. | How do durable admission and idempotency protect callers and workers across retries? |
| Cold starts and scaling | Compare scale-to-zero, warm floor, fixed capacity and autoscaled containers. Replay startup and model loading, and inspect warm/cold completion distributions. | A warm floor delays scale-to-zero and adds idle cost. Which traffic gaps or spikes make it worthwhile? |
| Container lifecycle | Follow image contents, readiness and health gates. Watch synthetic requests route during a 25% target canary and after rollback. | Why must packaging, readiness, desired traffic allocation and observations be tracked independently? |
| Cost and capacity | Filter p95, completion fraction and budget. Inspect the feasible cost–latency frontier on shared offered traffic and a fixed-capacity surface. | A low cost per success can coexist with poor coverage. Which constraint excludes the candidate? |
| Enterprise architecture | Follow documents, questions and rebuilds concurrently. Scrub the point where a validated index switches from v1 to v2. | Why can one application need durable ingestion, online retrieval, streaming delivery and scheduled maintenance? |

## Generated gallery

Paths below are relative to the printed run directory. The index links to
the GIFs, standalone HTML charts, figures, tables and per-experiment JSON.
The bulk exports are regenerable local files.

| Experiment | GIFs under `animations/` | HTML under `interactive/` | PNG under `figures/` and CSV under `metrics/` |
|---|---|---|---|
| Serving patterns | `serving_patterns_comparison.gif` | `serving_patterns_comparison.html` | |
| Saturation | `inference_queue_dynamics.gif`, `backpressure_comparison.gif` | | `queue_depth_over_time.png` |
| Queueing | | `queueing_theory_interactive.html` | `utilization_vs_latency.png`, `latency_distribution.png`, `analytical_vs_simulated.csv` |
| Surfaces | | `latency_surface_3d.html`, `queue_length_surface_3d.html` | `latency_capacity_heatmap.png` |
| Batching | `dynamic_batching.gif`, `continuous_batching.gif` | `batching_tradeoffs.html`, `batching_latency_surface_3d.html` | |
| Decomposition | | `latency_decomposition.html` | `latency_optimization_comparison.png` |
| Streaming | `llm_streaming_comparison.gif` | `token_generation_timeline.html` | `streaming_metrics.png` |
| Async | `asynchronous_job_lifecycle.gif`, `retry_and_idempotency.gif` | `asynchronous_metrics.html` | |
| Scaling | `serverless_autoscaling.gif`, `cold_start_comparison.gif` | `instance_scaling_timeline.html` | `cold_vs_warm_latency.png` |
| Containers | `containerized_serving_lifecycle.gif`, `model_version_rollout.gif` | | |
| Cost | | `serving_cost_analysis.html`, `cost_latency_pareto_frontier.html`, `serving_cost_surface_3d.html` | `configuration_comparison.csv` |
| Enterprise | `hybrid_enterprise_ai_architecture.gif` | `rag_serving_architecture.html` | |

## Simulation boundaries

- [Simulation engine](serving_simulation.py) uses FIFO event schedules,
  explicit attempt and replica identities, simulated failure and in-memory
  state. Successful completions at the deadline take precedence over expiry.
  A timed-out execution may retain its slot until its scheduled finish.
  An external deferral has one readmission attempt and consumes no server queue
  slots while waiting. Completed, rejected, expired, failed, dead-lettered
  and unfinished rows reconcile to submitted requests.
- In the batch scenarios, each slot handles one whole batch. A free slot
  flushes on size or oldest pending age. A busy slot can extend the wait
  beyond the collection deadline. Parallel slots have independent capacity
  with no shared accelerator contention. The continuous model generates one
  token per occupied slot and iteration and does not simulate KV cache or
  GPU scheduling.
- M/M/1 uses the study's existing FCFS recurrence. For $\rho=\lambda/\mu$,
  $L=\lambda E[R]$ and $L_q=\rho^2/(1-\rho)$. Simulated $L_q$ is estimated
  with $\lambda$ times mean wait. The reported standard deviation is
  between independent trials at each load. Queue delays within a trial are
  dependent, and near-saturation estimates benefit from longer runs.
  Missing stationary surface cells indicate instability, with no imposed
  maximum latency.
- The capacity model checks queue pressure at fixed intervals, ramps one
  instance per check up to a configured limit and removes idle replicas after
  a cooldown. It illustrates a policy with model load, startup and readiness.
  Providers use their own scaling, billing and concurrency semantics.
- The end-to-end and cost experiments use explicitly modeled terms. Compare
  completions, rejections and unfinished work alongside p95. The displayed
  latency and cost figures support interpretation of these scenarios.
- The enterprise diagram models application responsibilities. A cloud design
  could place files in Cloud Storage, dispatch ingestion with Pub/Sub or Cloud
  Tasks, execute services on Cloud Run, host predictions on Vertex AI, store
  operational tables in BigQuery, and query a vector index. The gallery
  executes these conceptual paths locally as scripted events.

The [generator](visualize_model_serving.py) builds the gallery.
[Core experiments](serving_experiments.py),
[delivery experiments](serving_delivery.py),
[infrastructure experiments](serving_infrastructure.py) and
[rendering](serving_render.py) share the offline export conventions.
[Behavior and export tests](tests/test_visual_serving.py) exercise the
reusable logic and a small real GIF/HTML export.
