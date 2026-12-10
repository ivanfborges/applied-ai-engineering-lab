# Feature store design and temporal evidence

## A feature is a versioned contract

For `transaction_count_7d`, specify the entity key (`customer_id`), eligible
transaction statuses, UTC window boundaries, type (non-negative integer),
deduplication rule, source lineage, owner, refresh schedule, maximum event age
and behavior for missing values. Pin the contract version alongside the model
and its training dataset. Changing which transactions qualify can change the
input distribution even if the field name and type stay the same. Publish a
new version for a semantic change and verify which consumers migrate.

The seven-day aggregation window and the four-day maximum age in the demo
answer different questions. A window defines the events that contribute to a
count. Maximum age defines how long a computed count may be served. For
example, a count computed at cutoff $s$ could use transactions with event time
in $[s-W,s)$ and source availability $b_i \le s$. The right-open window keeps
the prediction event at $s$ out of the count. The demo takes the counts as
already computed and exercises their retrieval.

## Historical selection and revisions

In the demo, each record $j$ has entity $e_j$, effective event time $s_j$,
availability in feature history $a_j$, and a count. Availability means the
computed revision has been published to the source used for materialization.
It can be later than the underlying transaction's arrival. For entity $e$
and prediction cutoff $t$ with maximum age $T$, the candidates are

$$
S(e,t) = \{j : e_j=e,\ 0 \le t-s_j \le T,\ a_j \le t\}.
$$

Choose $\operatorname*{arg\,max}_{j \in S(e,t)} (s_j,a_j)$ in lexicographic
order and return missing when the set is empty. Event time takes priority so a
late backfill for an older event cannot replace a newer event. With the same
event time, a revision becomes eligible at its recorded availability, including
that instant. Exact duplicate records are idempotent. Conflicting counts at
identical entity, event and availability keys are rejected. A source that can
publish multiple revisions in the same clock tick needs a stable sequence
number or a finer clock to order them.

The code validates $a_j \ge s_j$ and normalizes aware timestamps to UTC. A
lookup may include a feature published at the cutoff under the assumption that
it was visible before the prediction read. When timestamps cannot establish
that ordering, carry an explicit read sequence or use a conservative strict
cutoff. Preserve actual publication times during backfills. Overwriting old
revisions or reconstructing availability from event time can change the past
that a training join appears to observe.

## Online snapshots, freshness and parity

Materializing at $m$ applies the historical rule to every entity and stores one
record per entity. The demo treats publication of the snapshot as instantaneous
at $m$. For requests at $t \ge m$, the snapshot still holds the chosen value,
but the lookup checks its event age $t-s_j$ again. Re-materializing creates a
separate snapshot. A count can still be within its TTL while a newer count is
already available in history. Maximum age is a read policy here. Backend
retention and eviction need their own policy.

At an aligned cutoff and with the same source snapshot and contract, compare
the count, event time, revision and missing status row by row. An exact match
is appropriate for integers. For floating-point features, document tolerances
and check missingness separately. To replay actual serving, use logs of the
feature version, observed values and publication/refresh time or replay the
snapshot the service actually read. Re-reading upstream history alone can miss
the materialization delay.

Feature skew is a discrepancy between what training and serving compute or
read for aligned inputs. Data drift is a change in the input distribution over
time. Monitor feature age, source lag, refresh lag and missing rates in addition
to checking parity. Treat a known count of zero separately from unknown,
unpublished or expired values. The demo combines those three missing causes as
`None`. A production consumer can use distinct statuses and choose a trained
default, a fallback model or abstention according to the feature contract.

## Operational trade-offs

An existing warehouse can handle a single batch model when it can preserve
history and reconstruct cutoffs. A shared registry and online store become
useful when multiple models reuse features, historical joins are duplicated or
request-time lookup has a latency budget the warehouse cannot meet. Schedule
materialization against the service's freshness needs. Frequent refreshes can
increase ingestion and write load. Streaming adds recovery, ordering and
idempotency work. Per-request transformation is useful for signals that only
exist in the request and consumes part of the latency budget.

This example indexes history by entity and scans that entity's records per
lookup. For $N_e$ records per entity, $N$ records in total and $E$ entities,
historical lookup takes $O(N_e)$, full materialization takes $O(N)$ and a
snapshot dictionary read is average $O(1)$. Storage is $O(N)$ for history and
$O(E)$ per snapshot. It omits partitioned joins, incremental materialization,
concurrent writes, access controls and recovery.

## Local execution record — 2026-12-10

The [example](example.py) ran on Python 3.11.14 using a fixed six-record
synthetic history for two entities. Times are midnight UTC in January 2026.
The four-day event-age limit is inclusive. The fixture and cutoffs are literal
inputs and use no random seed.

| Hypothesis | Configuration | Observed result | Interpretation candidate for author review | Limitation |
|---|---|---|---|---|
| Joining the latest row by entity leaks future feature values. | Four historical requests and the same six records. The latest-overall join ignores both cutoffs and TTL. | The control returned Jan 8 values for all four requests. In request order it returned `12, 12, 8, 8`. Point-in-time lookup returned `2, 5, missing, 3`. | A correctly keyed entity join can still populate historical rows with future information. | Counts are hand-constructed. The comparison provides no estimate of model-score inflation. |
| An event-time cutoff alone admits a late record. | Keep the event cutoff and TTL, then ignore the availability cutoff on the same four requests. | Only A's Jan 5 value changed, from `5` to `9`. Its Jan 4 record was first available Jan 7. | The source needs a record of when each revision became usable. | The fixture includes one engineered delay and no estimate of real ingestion lag. |
| A shared policy yields parity at refresh, then can diverge between refreshes. | Materialize Jan 5 and Jan 7. Compare historical and online reads at the same request times. | Jan 5 aligned at A=`5`, B=`3`. On Jan 7 the Jan 5 snapshot still served A=`5`, while history and the refreshed snapshot returned `9`. B's Jan 2 record had expired by Jan 7 on both paths. | A freshness window can allow a previous value between refreshes. Checking TTL and checking parity answer separate questions. | Snapshot publication is instantaneous and local. The example measures neither serving latency nor refresh cost. |

**Author review remains pending** for the interpretation candidates and for
the availability boundary, event-age policy, revision ordering and
missing-value semantics. These checks cover the fixture and the tested
invariants.

## Suggested experiments (unrun)

- Sweep maximum age over the same request and materialization schedule. Compare accepted feature age and missing rates for each cutoff.
- Replay two aggregation contracts on identical input events and timestamps. Compare row-level parity when one contract excludes low-value transactions.
- Vary refresh interval independently of ingestion delay. Report the age distribution and missing rate alongside the number of refreshes.

## Primary sources

- Feast describes historical lookback relative to each entity-row timestamp. The demo adds an explicit availability cutoff with its own revision policy. [Feast point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)
- Feast documents entity keys, schema, metadata and online retention configuration as parts of a feature view. [Feast feature views](https://docs.feast.dev/getting-started/concepts/feature-view)
