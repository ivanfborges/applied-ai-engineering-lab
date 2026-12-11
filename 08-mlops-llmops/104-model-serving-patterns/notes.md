# Model serving design notes

## Choose the contract and the runtime

- **Offline batch** takes a bounded input snapshot and materializes predictions.
  Specify an input cutoff, freshness objective, and versioned destination.
  For a rerunnable job, stage the outputs and publish them after validation.
  Partitioning and vectorized inference can improve throughput when the model
  and hardware support them.
- **Online inference** returns a decision on demand. Budget the entire user
  path, including feature access and serialization. Load the pinned artifact
  before declaring the process ready. Carry the feature and model versions
  into logs and score records to investigate skew and rollbacks.
- **Output streaming** exposes a sequence of frames during an open request.
  Frame records explicitly, propagate client cancellation, and decide how the
  client detects a truncated stream. A proxy or client can buffer frames.
  **Event-stream inference** consumes events continuously and needs a separate
  design for delivery, ordering, offsets, replay and late events.
- **Asynchronous jobs** return an acceptance receipt and let a worker finish
  later. An HTTP interface can use `202 Accepted` with a status resource.
  Persist acceptance before returning the receipt and make deduplication
  atomic with job creation. Bind the idempotency key to a caller and payload,
  and commit terminal results before acknowledging a queue message. Track age
  and state through retries, with finite retry budgets. [RFC 9110 §15.3.3](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.3.3)
- **Serverless and containerized** describe different choices. An image packages
  the application and its dependencies. Managed platforms can run that image
  behind a service for requests or as a finite job. Compare readiness and cold
  starts, resource limits, concurrency, idle capacity and billing against the
  workload's SLO. For example, Cloud Run services listen on the injected port
  and Cloud Run jobs signal completion through their exit status.
  [Cloud Run container runtime contract](https://docs.cloud.google.com/run/docs/container-contract)

A document intelligence system can accept OCR and indexing jobs asynchronously,
serve interactive retrieval online, stream generated answers, and rebuild an
index periodically with batch processing. Publish a completed index version
before switching reads to it so queries see a coherent corpus.

Request-level batching returns multiple predictions in a single response.
Dynamic batching groups requests across clients up to a size or collection
deadline. Continuous batching adds and removes sequences between decoding
iterations in a generation engine. The local example loops over rows and
isolates delivery semantics. Runtime batching also changes memory pressure and
time spent waiting for the batch to form.

## Define what the latency and cost include

For a serial path, end-to-end latency adds network, queue wait, preprocessing,
inference, and postprocessing. Cold initialization can add another term.
For parallel work, follow the critical path. Break out errors, rejections,
and timeouts alongside completed-request latency so overload remains visible.
Measure throughput as completed predictions, requests or tokens per unit time
and specify the unit. Cost per successful prediction divides serving costs
for an interval by successful predictions in that interval. Count spending
on idle capacity, retries and failed work where applicable.

For a simple batch service model with fixed cost $a$ and marginal cost $b$,
batch size $B$ gives service time $T(B)=a+bB$, average compute time per item
$a/B+b$, and ideal compute throughput $B/(a+bB)$. A request can still wait for
batch formation, a busy worker and the whole batch's service time. A shorter
average compute time per item can therefore coexist with a longer request p95.

For a streamed token sequence with client submission time $t_0$, first token
time $t_1$ and final token time $t_n$, time to first token is $t_1-t_0$ and
average time per output token after the first is
$(t_n-t_1)/(n-1)$ for $n>1$. For arbitrary JSON records, report time to first
usable record. For token metrics, a transport chunk can carry multiple tokens,
and first-token time may include retrieval, queueing and prompt processing.

## Single-worker queue

Assume independent exponential interarrival and service times, rates
$0<\lambda<\mu$, a single first-come, first-served worker and an unbounded queue.
For each arrival with gap $g_i$ since the previous arrival and service time
$d_i$, the recursion uses the previous wait and service time:

$$
q_i=\max(0,q_{i-1}+d_{i-1}-g_i),
\qquad
r_i=q_i+d_i.
$$

In stationarity with utilization $\rho=\lambda/\mu$, the mean response time
$E[R]$ includes both queue and service. The queue wait $E[Q]$ excludes service.
Under the same FCFS M/M/1 assumptions, stationary response time is exponential
with rate $\mu-\lambda$. [MIT queueing notes](https://ocw.mit.edu/courses/15-763j-manufacturing-system-and-supply-chain-design-spring-2005/22f4805864deb06eee85acc1601463ba_queueing_note.pdf)

$$
E[R]=\frac{1}{\mu-\lambda},
\qquad E[Q]=\frac{\rho}{\mu-\lambda},
\qquad R_{0.95}=\frac{-\log(0.05)}{\mu-\lambda}.
$$

With a stable long-run flow, Little's law relates the mean number in the
system to throughput times mean response time. Both counts must use the same
system boundary. A bursty source, finite buffer, GPU scheduler, retries or
multiple workers changes the model. At or above capacity the stationary
formulas are undefined. Evaluate overload over a finite horizon and measure
drops and recovery as well as wait. In a real service, bounded admission and
backpressure keep a traffic spike from creating unlimited queue growth.

## Experiment and follow-up

The simulation is independent of the classifier. Its service and arrival
times come from synthetic draws, with no wall-clock latency measurement.
The local prediction example has no shared durable state, concurrency,
automatic retries or HTTP transport. The idempotency example applies only
within the lifetime of one job store. Production retries must also account
for duplicate messages and duplicate publication.
[Pub/Sub delivery troubleshooting](https://docs.cloud.google.com/pubsub/docs/pull-troubleshooting)

### Executed on 2026-12-10

- **Hypothesis.** With a fixed service rate and stationary M/M/1 assumptions,
  increasing utilization raises the simulated response p95. The analytical
  formulas provide a comparison for the finite run.
- **Configuration.** Python 3.11.14 standard library, FCFS single worker,
  empty initial queue, service rate 100 requests/s, 105,000 arrivals per
  setting, first 5,000 discarded. Each scenario restarts `Random(42)` and uses
  the same underlying random draws. The sample p95 uses the nearest-rank
  definition. Run [the simulator](from_scratch.py) with its defaults.
- **Result.** Durations below are milliseconds in simulated time. Each pair
  shows the simulation followed by the stationary analytical value.

| Arrival rate (req/s) | Utilization | Mean queue wait (sim / theory) | Mean response (sim / theory) | Response p95 (sim / theory) |
|---:|---:|---:|---:|---:|
| 50 | 50% | 10.37 / 10.00 | 20.41 / 20.00 | 61.35 / 59.91 |
| 80 | 80% | 42.14 / 40.00 | 52.18 / 50.00 | 156.35 / 149.79 |
| 95 | 95% | 210.86 / 190.00 | 220.90 / 200.00 | 650.85 / 599.15 |

- **Interpretation candidate, author review required.** The modeled tail
  becomes much more sensitive as spare capacity shrinks. At 95% utilization
  the sample p95 is 51.70 ms above the analytical p95. Review how to communicate
  the finite-run discrepancy and which workload assumptions would need to
  hold before using this reasoning for capacity planning.
- **Limit.** There is one seeded realization per setting with common random
  draws and serially dependent waits. The run provides no uncertainty interval
  or production capacity estimate. It omits transport, batching, restarts,
  admission limits and autoscaling.

**Proposed follow-ups.** Compare p95 and rejection rate with a bounded queue
under bursts. Test first-record and completion time through a real proxy with
and without response buffering. Hold the model and offered workload fixed
while varying dynamic batch limits, and account for timeouts and memory.
