# Reading an execution without confusing its metrics

These notes describe the standard-library analytical tracer and its original
five-scenario record. The separate [visual laboratory](VISUAL_LAB.md) adds a
virtual-time simulator and [local OpenTelemetry SDK demonstration](otel_demo.py).
The latter creates actual SDK spans and exports to memory; neither phase runs
a distributed service, real LLM or provider-billing experiment.

## Evidence, evaluation and control

A trace describes what an instrumented execution did. A span describes one
operation; an event records a noteworthy point within it. Structured logs can
carry the same trace/span identifiers to connect detailed records to the trace.
Metrics aggregate a population over time. Evaluation applies an independent
criterion to the answer or action; authorization decides what may execute.
None of these roles substitutes for the others.

For example, a tool timeout can be caught and retried. Its span remains `ERROR`,
while its parent task finishes `OK`. Conversely, a task may finish `OK` and
receive `task_success=False` from an evaluator. This study makes both cases
explicit. The evaluator is a scripted fixture label, not a semantic model or
human judgment. A missing label is `None`, not an implicit pass or failure.

In an application, define success before reporting it: supported citations,
valid calculation, authorized effect, user acceptance or another task-specific
criterion. Record evaluator/version and coverage. Human review can arrive later
than the execution trace; join it by a task identifier and preserve revision
history instead of rewriting a historical decision invisibly.

## A minimal tracer's lifecycle

On entry, read the active context, create an operation ID and inherit the
parent trace ID. On exit, finalize the interval, retain the span and restore the
previous context. The `finally` block performs cleanup even when an exception
propagates. Catching a child exception outside its span preserves its failure.

The module-level `ContextVar` isolates active parents between interleaved
async tasks. The finished collection belongs to a tracer instance, avoiding
a global list shared across runs. The tests exercise actual async interleaving
and cancellation. Context isolation alone does not provide distributed tracing,
thread-safe storage or durable export. A parent must stay open until all its
children finish; inherited context pointing to a closed parent is rejected.

IDs are repeatable local counters, useful for a reproducible teaching example.
They collide across tracer instances and must not be merged. Real systems use
appropriate trace/span ID generation and SDK-supported context propagation,
including W3C `traceparent` across supported HTTP boundaries. Queues, fan-in and
delayed work may require span links as well as parent relationships. They are
outside the implementation here.

The schema uses local `task`, `model`, `tool` and `internal` categories, not
OpenTelemetry SpanKind values. Its default `OK` also differs from the SDK's
default `Unset` status. The separate local SDK demo uses actual SDK statuses;
a production integration would also need a managed exporter and a pinned
convention version. The
[GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai)
are maintained separately; this example does not claim conformance to them.

## Latency is an interval, not a recursive sum

For task $i$:

$$
L_i = t_i^{\mathrm{end}} - t_i^{\mathrm{start}}.
$$

Measure elapsed local time with a monotonic clock. Wall-clock timestamps are
useful for correlation, but clock adjustments and skew complicate elapsed-time
calculations and cross-service comparisons. This tracer stores monotonic local
nanoseconds only; they are not epoch timestamps suitable for distributed export.

Nested spans overlap their parents. Concurrent siblings overlap one another.
Thus summing all span durations double counts time. Summed leaf durations can
describe aggregate work, while root duration describes elapsed task time.
Even leaf work is not CPU time: an operation may mostly wait for I/O.

For independent tools starting together, negligible overhead and no contention,
parallel latency is approximately $\max_j d_j$; sequential latency is
$\sum_j d_j$. More general critical-path analysis needs dependencies and waits.
The implementation measures root intervals rather than estimating a critical
path from nesting. An explicit test constructs overlapping children with total
duration 16 ns inside a 10 ns root; this is an interval identity, not a parallel
performance experiment.

For sorted observations $L_{(1)},\ldots,L_{(N)}$, this study uses nearest rank:

$$
\widehat{Q}_p = L_{(\lceil pN\rceil)}, \qquad 0 < p \leq 1.
$$

Other tools interpolate. An empty population returns `None`. With five tasks,
nearest-rank P95 equals the maximum; it offers no reliable production-tail
estimate. Include sample size, time window, versions and cohort when reporting
real latency percentiles. For human-in-the-loop work, distinguish user waiting
from active processing rather than discarding the wait.

## Token and cost accounting

Record usage per model call, including planning, retries and partial failed
calls when provider usage is available. Characters and whitespace-delimited
words are not token counts. Missing usage must be explicitly unknown in a real
system; this fixture assumes all usage and direct charges are known.

With hypothetical USD prices per million tokens:

$$
C_j^{\mathrm{model}} =
\frac{T_j^{\mathrm{in}} P^{\mathrm{in}} + T_j^{\mathrm{out}} P^{\mathrm{out}}}{10^6}.
$$

The example uses $P^{\mathrm{in}}=2$, $P^{\mathrm{out}}=8$ and USD 0.002
per tool attempt, including failed attempts. Decimal arithmetic avoids binary
floating-point rounding in these small currency calculations. It is still an
estimate under the declared price model, not an invoice. Cached/reasoning tokens,
multimodal units, tiers, taxes, infrastructure, observability and human time
would require additional accounting terms. The separate visual lab adds fixed
synthetic infrastructure/observability and optional human charges; the original
analytical example keeps only its declared model/tool costs.

In the analytical example, only model/tool spans carry **direct** cost. Task/internal spans carry zero;
root rollups are computed, never added back into the same total. This prevents
the common mistake of charging both a child call and its parent's subtotal.

For complete evaluation labels:

$$
C_{\mathrm{per\ success}} =
\frac{\sum_{i=1}^{N} C_i}{\sum_{i=1}^{N} S_i}, \qquad S_i \in \{0,1\}.
$$

The numerator includes unsuccessful attempts. This differs from averaging only
successful-task costs. With zero successes, the ratio is undefined (`None`).
When any outcome is unknown, this implementation also withholds the ratio;
it reports success rate among evaluated tasks and evaluation coverage separately.
That avoids presenting partial labels as a fully evaluated population.

Tool error rate is failed **attempts** divided by all tool attempts. Task failure
rate has a different denominator. Neither can be inferred from the other.
Empty task or tool populations have undefined respective rates.

Full-history resubmission with $T_0$ initial tokens and constant addition $a$
over $m$ calls produces:

$$
T_{\mathrm{total}}^{\mathrm{in}} = mT_0 + \frac{am(m-1)}{2}.
$$

This quadratic accounting identity assumes no truncation or compression.
Caching may change billing without changing logical tokens. It says nothing
about answer quality or the best memory strategy.

## Sampling, labels and privacy

Keeping all failures and a small fraction of successes helps investigation,
but distorts naive rates computed from retained traces. Head sampling decides
early; tail sampling can consider later outcomes and needs buffering. Prefer
unsampled counters for fleet SLIs. Do not put unique task IDs, trace IDs,
document IDs, arbitrary errors or user content into metric labels. Use bounded
labels such as operation class, deployment version and error category; keep
correlation identifiers in restricted traces/logs.

For known inclusion probabilities $\pi_i>0$, a weighted failure proportion
can be estimated with:

$$
\widehat{f} =
\frac{\sum_{i\in\mathrm{sample}} (1-S_i)/\pi_i}
     {\sum_{i\in\mathrm{sample}} 1/\pi_i}.
$$

This ratio estimator still has sampling uncertainty and needs the actual
selection design. Unknown probabilities, missing spans or a prefilter that
drops a whole class cannot be repaired by inventing weights. All traces are
retained in the analytical example. The separate [visual lab](VISUAL_LAB.md)
implements synthetic head/enriched sampling and records executed observations
in [VISUAL_RESULTS.md](VISUAL_RESULTS.md).

Capture the minimum metadata required to answer a diagnostic question. Exception
messages, tool arguments, prompts, model responses, baggage and document excerpts
can leak secrets. This tracer only records exception class names automatically;
names, events and mutable fields remain trusted caller inputs, not sanitized
free text. Real telemetry needs minimization before export, access control,
retention/deletion policies, export-failure handling and an explicit payload policy.
Instrument actions and observable outcomes; private internal model reasoning is
neither necessary nor a validated explanation of behavior.

## Follow-up designs from the analytical phase

The visual lab subsequently executed bounded synthetic context accounting,
independent/persistent reliability Monte Carlo and trace-retention comparisons.
The broader task-quality and actual-async experiments below remain proposals;
see the separate run record for the exact completed subsets.

- Sweep retry budgets against independent transient-failure probabilities and
  correlated outage fixtures. Compare successes, work, backoff and total cost.
  Under independent failures with probability $q$ and $r$ retries, success is
  $1-q^{r+1}$ and expected attempts are $\sum_{k=0}^{r}q^k$. Correlation changes
  these assumptions; retries also need idempotency and bounded budgets.
- Compare fixed context, full history and summarization on held-out tasks.
  Record token savings separately from quality and summarizer cost.
- Instrument actual independent asynchronous mock tools. Compare root latency
  with summed child intervals; include scheduling/queue time and failures.
- Simulate trace retention with known inclusion probabilities. Compare naive
  sampled rates, weighted estimates and unsampled population counters.

The original five-scenario accounting check remains separately recorded in
[experiments.md](experiments.md). The visual lab does not establish held-out
model quality, correlated production-outage behavior or real async speedups.
