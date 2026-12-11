# Day 104 — Model Serving Patterns

The same prediction can be precomputed, returned in an interactive request,
delivered incrementally, or retrieved later by job ID. Each contract changes
what the consumer waits for and where the system absorbs backpressure.
Containerization packages the runtime. Serverless describes who manages its
capacity and lifecycle. A serverless container can serve any of these contracts
when the platform supports the workload.

| Pattern | Example | What to monitor |
|---|---|---|
| Offline batch | Refresh next-day churn scores | Job deadline, score freshness, throughput |
| Online request-response | Score a transaction before authorization | End-to-end p95/p99, deadline misses, errors |
| Output streaming | Deliver a RAG answer progressively | Time to first useful output, total duration, interruptions |
| Event-stream inference | Score each incoming sensor event | Event-to-prediction lag, consumer lag, duplicate events |
| Asynchronous jobs | OCR a document after acknowledging submission | Queue age, completion time, retries and terminal failures |

## Run locally

From the repository root with Python 3.11 or later:

```powershell
python 08-mlops-llmops/104-model-serving-patterns/example.py
python 08-mlops-llmops/104-model-serving-patterns/from_scratch.py
python scripts/validate_repo.py tests --scope 08-mlops-llmops/104-model-serving-patterns
```

The examples use Python's standard library. The test command uses the
repository's `.[dev]` extra.

- [Serving example](example.py) runs a fixed-coefficient synthetic logistic
  classifier through an online-style call, a buffered request-level batch,
  an incremental JSON Lines iterator, an in-memory job store and offline batch
  processing. The worker runs in an explicit step after submission.
- [Queue simulation](from_scratch.py) compares simulated and analytical mean
  queue wait, mean response time and p95 response time for a single FCFS worker.
- [Technical notes](notes.md) cover the architecture, assumptions, formulas
  and dated simulation results.
- [Behavior tests](tests/test_serving.py) cover scoring parity, lazy streaming,
  input errors, job state and queue calculations.

To score a local JSON Lines file, pass `--input <path>` to `example.py`.
Each nonblank input line must contain exactly `x1` and `x2`, with both values
numeric and within `[-10, 10]`. For example, use `{"x1": 2, "x2": 1}` as
one line. Predictions go to stdout in input order. A malformed record produces
a line-numbered error and a nonzero exit status. Consumers should check the
exit status before accepting the output because earlier predictions may already
have been emitted.

## Interactive visual lab

The [visual lab](VISUAL_LAB.md) turns the serving contracts into timed
replays and compares queues, batching, token delivery, retries, autoscaling
and capacity costs. Run the [offline generator](visualize_model_serving.py)
and open the printed local gallery. [Visual lab tests](tests/test_visual_serving.py)
cover the simulator and a small export. Generated artifacts remain local
during review.

## Evidence and limits

Inputs and arrivals are synthetic. The serving example executes in one process
without a network listener, external broker, trained model or deployment.
Streaming demonstrates incremental record generation. Event-stream processing,
serverless and container operation are covered in the notes. The queue example
reports durations in simulated time. Local automated validation and author
review are separate, and the experiment interpretation awaits author review.

Start with freshness, latency and completion deadlines. Measure queueing and
tail behavior as part of the service, and track first output separately from
completion when results are streamed. [Technical notes](notes.md)
