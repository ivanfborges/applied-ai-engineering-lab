# Production RAG: work avoided, failure bounded, quality rechecked

These notes describe `example.py`, `from_scratch.py` and their dated analytical
record. The separate [visual laboratory](VISUAL_LAB.md) adds synthetic queueing,
semantic response reuse, retries/backoff and circuit-breaker state. Its workload,
records and modeled durations are separate; neither phase is a deployed service.

## Cache consistency is part of the answer contract

A response is reusable only under compatible knowledge, permissions, prompt,
model policy and conversation state. The example's `Scope` includes tenant,
effective authorization revision, KB version, prompt version, model-policy
version, embedding version and conversation digest. Exact keys use sorted JSON
and SHA-256, preserving the query exactly. Case folding or rewriting a question
requires a separately evaluated equivalence rule.

These fields are assertions from a trusted caller, not a permission system.
An authorization revision must identify the actual effective allowed sources,
including user-specific restrictions where applicable. A role name alone can
be insufficient. Recompute that fingerprint after permission changes; enforce
access before reading either cache or retriever. A hash is not encryption.

TTL is an absolute expiration checked with `now >= expires`. Reads do not extend
it. The simulator inserts at completion time and uses explicit milliseconds,
not request count or wall-clock sleep. Requests arrive every 2,000 ms, take at
most 1,200 ms by default and run without overlap. Overlapping/out-of-order input
is rejected rather than silently dropping queueing time. This isolates work
accounting but cannot estimate throughput, congestion or capacity.

Version keys prevent cross-version hits if the application supplies the correct
version. They do not prove the application discovered an update. TTL alone
permits stale reuse before expiration. Old-version entries remain bounded by
FIFO capacity and TTL. The unversioned ablation removes **only KB version** from
the key; every permission and tenant partition remains intact. It intentionally
skips a current-version gate on cached provenance to expose the error.

Other useful cache boundaries differ from response reuse:

| Layer | Reusable computation | Invalidation concern |
|---|---|---|
| Embedding | Query representation | Input preprocessing and encoder revision |
| Retrieval | Candidate IDs/scores | Corpus/index revision, filters, search settings |
| Provider context/prefix | Repeated prompt processing | Provider cache contract and model compatibility |
| Response | Final answer and provenance | All effective inputs, source freshness and answer validity |

Only exact response reuse is connected to serving here. Distributed cache-aside
does not automatically provide source/cache consistency; see the
[Microsoft pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/cache-aside).
Real serving also needs bounded memory, concurrent access, request coalescing,
stampede handling, invalidation propagation and cache-outage behavior.

## Similarity acceptance is a classification decision

For nonzero vectors, normalization gives cosine similarity:

$$
s(q,c)=\frac{q^T c}{\lVert q\rVert_2\lVert c\rVert_2}.
$$

The educational semantic cache filters scope and TTL before selecting the best
entry. Ties retain the earliest insertion; acceptance includes equality with the
threshold. Exhaustive scoring costs $O(Nd)$, plus an $O(N)$ expiration scan.
Vectors have one fixed dimension per cache instance; zero/nonfinite vectors
are invalid. Embedding-version compatibility is part of the scope.

The constructed before/after-30-days pair has high cosine but a negative
equivalent-intent label. Neither a high score nor a threshold establishes that
the cached answer applies. A real threshold study needs labeled equivalent and
non-equivalent questions, meaningful negatives, precision among accepted hits,
recall among equivalent pairs and reserved evaluation data. No such model or
threshold calibration is executed here. Sensitive requests may need an explicit
intent validator or no response reuse.

## Latency: the complete request is the observation

For sequential work $T=\sum_i T_i$. For concurrent branches the critical path
depends on scheduling and joins; it is not the sum of individual percentiles.
Streaming changes time to first token and perceived waiting, while completion
latency still needs its own metric.

With cache hit probability $H$, the total-expectation identity is

$$
E[T]=H E[T\mid\mathrm{hit}]+(1-H)E[T\mid\mathrm{miss}].
$$

It is not a tail-latency formula. Cache lookup/write overhead belongs to the
appropriate conditional path. The code calculates P95/P99 by linear interpolation
at index $(n-1)p$ over **all request** latencies, including abstentions and failed
attempts. Lower mean latency can coexist with a slow miss-path tail. These
quantiles summarize simulated durations, not timings on the execution host.

Default deadline: 1,200 ms. Dispatch costs 5 ms; cache read/write costs 2/1 ms;
retrieval uses the request fixture; validation reserves 20 ms. Primary generation
gets at most 650 ms and cannot consume the validation reserve. Failure or a
primary timeout can trigger one fallback; fallback uses only remaining time
after that reserve. A timed-out generation cannot return an answer. Missing or
failed retrieval abstains before any model attempt. Cache hits bypass generation
and the structural gate, which makes erroneous reuse visible to evaluation.

The reserve is for validation, not a guarantee that fallback can finish. No
retry, backoff or circuit-breaker state is implemented in the analytical path.
The visual simulator models those mechanisms separately. In a real service,
deadline propagation must include network setup, cancellation, queueing,
serialization and downstream work that might continue after cancellation. The
[AWS guidance](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/)
explains how retries can amplify load; add them only within a shared budget.

For primary success probability $p_1$ and fallback success conditional on primary
failure $p_{2\mid\neg1}$,

$$
P(\mathrm{success})=p_1+(1-p_1)p_{2\mid\neg1}.
$$

The conditional probability must include eligibility, remaining time and shared
dependency failures. Multiplying independent availability percentages without
those conditions is not a reliability guarantee.

## Cost and quality denominators

Charges are hypothetical units: request 0.0001, cache read 0.00001, retrieval
0.0002, primary 0.002, fallback 0.0008, validation 0.00005, cache write 0.00002.
Each attempted stage pays its full configured charge even if it fails or times
out. Skipped stages pay nothing. This conservative accounting is a teaching
assumption, not a vendor billing contract. Fixed storage/compute, telemetry,
ingestion, evaluation and human review are excluded.

Real token-based generation accounting may use

$$
C_{\mathrm{tokens}}=\frac{N_{\mathrm{in}}P_{\mathrm{in}}+N_{\mathrm{out}}P_{\mathrm{out}}}{10^6},
$$

with separate cached-input terms when the provider contract supports them.
The simulator does **not** estimate token usage.

$$
C_{\mathrm{correct}}=\frac{\sum_j C_j}{\sum_j \mathbf{1}[\mathrm{answer}_j=\mathrm{reference}_j]}.
$$

The numerator includes failed requests. The ratio is `null` when no correct
answer exists; zero would falsely suggest a free useful outcome. Correctness
here is exact string equality to the current synthetic document, evaluated
after serving. An answered status records delivery, not semantic success or
HTTP availability. Abstention includes all requests without answers, with
reasons retained. No-evidence abstention may be appropriate behavior even though
it contributes no correct answer to this deliberately narrow denominator.

`stale` means provenance names an older snapshot. Unchanged text can match the
current reference while carrying old provenance, so stale and incorrect are
different metrics. Correct-cache-hit rate measures exact fixture agreement
among accepted hits, not a human-assessed cache precision estimate.

## Monitoring and continuous evaluation

The [Google SRE chapter](https://sre.google/sre-book/monitoring-distributed-systems/)
organizes operational monitoring around latency, traffic, errors and saturation.
For RAG, connect those signals to cache path, index age, cost and independent
answer-quality checks. A healthy endpoint can serve outdated or unsupported text.

| Question | Signal or check | Response to investigate |
|---|---|---|
| Are requests finishing? | Request deadline/errors, queue depth, dependency spans | Capacity or dependency incident |
| Did optimization change reuse? | Hit/miss latency and cost, TTL/version distributions | Trace miss work and invalidation |
| Are sources current and eligible? | Ingestion/index lag, source revision, access tests | Repair synchronization or partitioning |
| Are answers still useful? | Labeled correctness/support/coverage, abstention slices | Inspect regressions and source changes |
| Did evaluation itself change? | Dataset, annotation, judge, prompt/model versions | Recalibrate and compare paired cases |

The saved record provides synthetic correlation IDs and stage events for replay.
It contains the synthetic workload for reproducibility. A real telemetry policy
should minimize raw prompts, retrieved text, identities and answer content;
prefer authorized sampled traces with controlled access and retention. The code
does not export traces, run alerts, measure saturation or attach an LLM judge.

Continuous evaluation is a process to design around this replay, not a service
claimed to be implemented. Freeze an independent golden set with sufficient,
insufficient, updated, denied and conflicting evidence. Version data and labels
with every model/prompt/retriever/index change. Compare on the same questions,
inspect per-tenant/task/freshness/fallback slices and review paired regressions.
Separate cached/cold evaluation to avoid cache contamination between candidates.
Calibrate any automated judge against human labels; retrieval and generation
quality require distinct checks, as discussed in the
[Ragas paper](https://arxiv.org/abs/2309.15217).

Use development data for thresholds and reserve holdout cases. Before release,
review critical failures and predeclared quality, latency and cost bounds;
shadow/canary traffic and rollback require separate operational validation.
Repeated tuning on a release set can overfit it. Clustered production traffic
also violates the independent-query assumption behind naive uncertainty
calculations. This single-seed constructed workload supports mechanism checks,
not significance, representative quality claims or deployment approval.

## Suggested follow-up experiments — not executed

- Sweep TTL under fixed arrivals, then vary arrival spacing. Distinguish entry
  age from request-count reuse; keep a versioned control.
- Change query skew and wrong-answer probability to inspect error amplification.
- Inject shared primary/fallback outages to test conditional resilience.
- Add real embedding equivalence labels with separate development and holdout
  queries before considering a semantic-cache threshold.
- Measure actual serving traces under concurrency, with real cancellation and
  billing, before using this model for a capacity or economic decision.

Interpretations, fixture labels and proposed operational policies require
**author review**.

## Executed synthetic diagnostic — 2026-12-02

**Hypothesis:** On this repeated-query fixture, response reuse reduces modeled
work; bounded fallback changes answer coverage; omitting the knowledge version
permits incompatible reuse after the snapshot update. These are mechanism
diagnostics, not a benchmark hypothesis about a real service.

**Execution:** Codex ran the following from the repository root using
`.local/environments/n09-full-2026-11-13/Scripts/python.exe` (Python 3.11.14,
Windows 10 build 19045, standard library only at runtime):

```powershell
python 06-rag-semantic-search/88-rag-in-production/example.py --requests 500 --seed 88 --save
python 06-rag-semantic-search/88-rag-in-production/from_scratch.py
```

The report creation timestamp is `2026-12-02T09:20:06.044855+00:00`.
The complete ignored record is `outputs/run-20261202T092034143816Z.json`;
its filename reflects save time. No generated output is selected for Git.
Source SHA-256 values stored in that record:

- `example.py`: `645c9a2384d04ca8801458d2309a1a83594d5343f26869768844b50379cddaf3`
- `from_scratch.py`: `71cb0c303a57c8735c7f107869084bd27378f948d8f2628d7c8d2051c09a6fcc`

**Configuration:** 500 requests, seed 88, four fictional supported query keys
plus `unknown`, with probabilities 0.50/0.23/0.12/0.10/0.05 for refund/shipping/
payment/support/unknown. Knowledge changes at request 250. Tenant B occurs
every fifth request, and the alternative permission revision every seventh.
Retrieval duration is uniform 80–180 ms; primary duration is lognormal with
log-mean 6.1/log-standard-deviation 0.55; fallback is uniform 180–400 ms.
Potential failure probabilities are 0.05 retrieval, 0.12 primary, 0.08 fallback;
planted wrong-answer probabilities are 0.07 primary and 0.12 fallback. All draws
are made once by `random.Random(88)` before any serving configuration runs.
TTL is 30,000 ms, capacity 128, deadline 1,200 ms and primary cap 650 ms. Charges
and stage overheads are those documented above. There is no traffic concurrency.

**Results:** Each row covers the same 500 requests. Milliseconds and monetary
units are **modeled**, not measured service latency or actual spend. Ratios below
use exact-reference correctness; all counts and additional slices are retained
in the ignored record.

| Configuration | Answered | Correct | Cache hits | Mean ms | P95 ms | Total cost units | Cost / correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| No cache, no fallback | 289 | 269 | 0.0% | 556.73 | 816.68 | 1.07045 | 0.00397937 |
| No cache, fallback | 425 | 388 | 0.0% | 659.20 | 1162.94 | 1.20845 | 0.00311456 |
| Versioned cache, fallback | 453 | 416 | 56.4% | 284.20 | 1152.10 | 0.53657 | 0.00128983 |
| Unversioned cache control | 454 | 415 | 56.8% | 280.33 | 1147.14 | 0.53250 | 0.00128313 |

The versioned configuration returned 19 incorrect cache hits despite zero stale
provenance. Relative to no-cache/fallback it gained 42 correct requests and lost
14, with 374 correct under both and 70 under neither. Its net gain of 28 therefore
does not imply every query improved. Correct-per-request rates before/after the
KB update were 0.824/0.840. The unversioned control returned four stale-provenance
answers and had before/after rates 0.824/0.836; unchanged facts can still match the
current reference while carrying old provenance.

The separate semantic control accepted a non-equivalent before/after query at
cosine `0.9999499036145231` under threshold 0.99. Its TTL-boundary check expired
the entry exactly at 1,000 ms. This is arithmetic on constructed vectors, not
an observed embedding-model error rate.

**Interpretation candidates — author review required:** Reuse avoided modeled
work on this fixture while retaining an expensive miss-path tail. Version
partitioning prevented this source-update control's stale reuse but did not
prevent cached semantic errors. Paired losses remain relevant even when the
aggregate correctness count rises. A seemingly cheaper control can violate a
freshness contract; selecting configurations requires more than one ratio.

**Limitations:** One fixed seed, artificial query popularity, idealized scope
fingerprints, deterministic document lookup and planted errors. The reference
labels are AI-assisted synthetic annotations, not a reviewed golden set. There
is no learned relevance, generated language, real timeout cancellation, user
utility, cost measurement, load test or statistical generalization. The code
does not apply release gates or approve deployment. No previous dated run was
overwritten; future runs must retain their own configuration and timestamp.
