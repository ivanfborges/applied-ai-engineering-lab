# Interview questions — production RAG

**What should a response-cache key contain?**
Every effective input that can change eligibility or the answer: tenant,
permission fingerprint, exact query or evaluated normalization, conversation,
source/index revision, prompt and model policy. TTL limits age but cannot
replace source/version synchronization. Authentication precedes cache access.

**Why can a high hit rate be harmful?**
It can repeatedly distribute one stale or incorrect answer. Evaluate accepted
hit correctness, version freshness and access isolation alongside work saved.
The example's oracle detects errors after serving; the serving shape gate
cannot certify their meaning.

**When is semantic response reuse appropriate?**
When eligible queries have validated equivalent intent under the same evidence
and answer contract. Similarity alone can confuse before/after or negated
questions. Calibrate acceptance on labeled pairs and inspect false hits; some
tasks should avoid response reuse altogether.

**How should fallback respect a deadline?**
Propagate a single end-to-end deadline, cap primary work, reserve required
postprocessing and admit fallback only with evidence and time remaining.
Cancellation and billing may outlive the client's timeout. Fallback quality
must be evaluated separately from whether an alternative returned text.

**Why is mean latency insufficient?**
Cache hits can improve the mean while misses still determine P95/P99. Measure
full-request latency and conditional hit/miss paths. TTFT, completion time,
queueing and dependency spans answer different questions; stage P95s do not add.

**What differs between retry, fallback and circuit breaking?**
A retry repeats an operation, fallback changes path, and a breaker temporarily
rejects calls to an unhealthy dependency. All need shared budgets and explicit
failure handling. The analytical example implements one model fallback, not
retries or a breaker; a missing source produces abstention rather than unsupported
generation. The separate [visual simulator](VISUAL_LAB.md) models retry/backoff
and breaker state, not real dependency calls or cancellation.

**How would you evaluate a cheaper configuration?**
Use paired representative questions, quality and freshness slices, end-to-end
latency, failure behavior and cost per useful answer including failed attempts.
Set release limits before selection, inspect critical regressions and preserve
a holdout. Synthetic cost inputs cannot establish real savings.

**What makes evaluation continuous?**
Repeat a versioned regression protocol on meaningful changes and sampled
production behavior. Review labels and calibrate judges, connect failures to
source/model/prompt versions, and define rollout/rollback criteria. A metric
function alone is not that operating process.

**What evidence is missing before deploying this example?**
Actual retrieval and generation quality, enforced authorization, distributed
cache consistency, concurrency/load tests, cancellation behavior, independent
human evaluation, real pricing and operational incident procedures. The code
demonstrates mechanisms; it is not a production reference implementation.
