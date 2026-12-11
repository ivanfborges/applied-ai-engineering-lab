# Visual lab results — December 11, 2026

[Reproduction and assumptions](VISUAL_LAB.md) · [Day 105](README.md)

The default sweep used seed 42 on Windows with Python 3.11.14, NumPy 2.4.6,
Matplotlib 3.11.2, Pillow 12.3.0, Plotly 6.9.0, FastAPI 0.166.0, Starlette 1.10.0,
Pydantic 2.14.4 and HTTPX 0.28.1. Run `run-20261211T100137207123Z` of
`python visualizations.py --all --seed 42` generated 13 GIFs, 17 PNGs, four
offline HTML files and five CSVs, plus the dated `run.json`. The separate
quick run `run-20261211T095922417332Z` exported the same catalog with its
smaller sample sizes. These are local, ignored records. The results below
refer to the default sweep.

## Observed local execution

**Contract hypothesis.** Strict structure checks should reject invalid
requests before scoring. A missing predictor should leave liveness intact.

The six synthetic validation fixtures returned their expected HTTP statuses.
The valid fixture invoked the scorer and returned 200. The other five
returned 422 before scoring. Direct Pydantic coercion accepted the
numeric-string fixture under `strict=False`. In the app with an absent
predictor, liveness returned 200 and readiness and valid prediction returned
503. An injected predictor exception returned 500. The 429 and 504 paths in
the failure visual are illustrations.

**Scheduling hypothesis.** Blocking waits on one event loop should serialize
handler work. Awaitable waits should overlap until a capacity limit is reached.

Eight ASGI requests exercised each mode with a 40 ms artificial wait and a
limit of two in bounded modes. Throughput divides eight by the elapsed time
from admission to the last measured work completion.

| Execution mode | Last work completion (ms) | Observed completions/s |
|---|---:|---:|
| Blocking in an async handler | 323.7 | 24.7 |
| Nonblocking async | 45.1 | 177.6 |
| Bounded thread pool | 163.3 | 49.0 |
| Bounded async | 198.3 | 40.3 |

**Interpretation candidate for author review.** In these cases, the validation
and health contracts exposed useful failure boundaries, and async waits
overlapped until constrained by the selected capacity. The measured ordering
between bounded modes can depend on OS timers, event loop and thread
scheduling, and request overhead. This is one batch per mode with artificial
I/O in one Windows environment. The figures do not characterize real model,
transport, CPU or GPU performance.

## Analytical and simulated queueing

**Hypothesis.** In the stable region, a sufficiently long synthetic FCFS
arrival cohort should yield mean response and wait near stationary M/M/1
values. The overload configuration should accumulate work during its finite run.

The server rate was 10 req/s. Each configuration admitted 40,000 synthetic
requests, excluded the first 4,000 arrivals as warm-up and drained the observed
cohort. The last-arrival and final-departure times are recorded in the CSV.

| Arrival rate (req/s) | Mean response, simulation (s) | Mean response, theory (s) | Mean wait, simulation (s) | Mean wait, theory (s) |
|---:|---:|---:|---:|---:|
| 4 | 0.1679 | 0.1667 | 0.0676 | 0.0667 |
| 8 | 0.5040 | 0.5000 | 0.4037 | 0.4000 |
| 12 | 370.8984 | Undefined | 370.7981 | Undefined |

**Interpretation candidate for author review.** The stable means are close
for this seed and setup. The overload mean is specific to the finite arrival
window and drain. It varies with run length. There is no finite steady-state
mean in that case. The simulation omits finite buffers, batching, autoscaling
and realistic service-time distributions.

## Synthetic latency and retries

**Latency hypothesis.** A rare 550 ms delay can substantially increase the
tail while leaving the mean close to that of a smaller delay applied to every
request. Five paired scenarios each used 3,000 observations.

| Workload | Mean (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|
| Normal | 157.9 | 192.0 | 209.1 |
| Slower inference | 182.9 | 217.0 | 234.1 |
| Queue saturation | 248.3 | 427.8 | 586.0 |
| Cold starts | 185.2 | 232.7 | 723.8 |
| Slow upstream | 177.1 | 347.3 | 493.6 |

**Retry hypothesis.** Jitter can spread client attempts across time bins, and
the same retry budget can interact differently with a fixed outage under
different schedules. The run used 48 clients, six retries, a 2.2 s deadline,
a 0.52 s recovery and 100 ms bins.

| Policy | Total calls | Completed | Peak retries per bin | Mean completion for successes (s) |
|---|---:|---:|---:|---:|
| Immediate | 336 | 0/48 | 96 | — |
| Exponential | 192 | 48/48 | 48 | 1.050 |
| Full jitter | 220 | 48/48 | 40 | 0.713 |

**Interpretation candidates for author review.** Slower inference and cold
starts had similar means in this run, while their p99s differed markedly.
Full jitter reduced the observed retry peak under this seed and fixed recovery,
with more total calls than the synchronized exponential policy. The immediate
policy spent its retry budget before recovery. Both patterns depend on the
constructed distributions, deadline and outage behavior. There is no measured
production traffic, load-dependent recovery or evidence of universally better
retry behavior here.
