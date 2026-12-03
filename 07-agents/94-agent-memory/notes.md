# Agent memory: eligibility, relevance and change

## Recall scope is different from content

A working desk and an archive differ in what can be recalled across tasks.
An incident log and a fact sheet differ in what they represent. Mixing these
dimensions leads to designs that equate all long-term memory with vectors or
all short-term memory with volatile RAM.

[LangChain's conceptual memory guide](https://docs.langchain.com/oss/python/concepts/memory)
distinguishes thread state from cross-thread memory and discusses semantic,
episodic and procedural forms. A checkpointer can durably persist thread state;
an external store can carry information across threads. The example needs
neither framework: its scope metadata illustrates these distinctions, while
its storage deliberately remains process-local.

An episode records what happened under particular conditions. A semantic fact
states a proposition. A profile keeps keyed preferences with provenance.
Procedural memory describes how to act, such as an approved troubleshooting
playbook. Untrusted retrieved text must not acquire the authority of application
instructions or tool permissions.

Consolidating episodes into facts requires validation. Three incidents that
ended after reducing batch size do not establish that batch size caused every
failure. [Generative Agents](https://arxiv.org/abs/2304.03442) studies experience
records, higher-level reflections and retrieval for simulated agents. It
motivates the lifecycle discussion, not a claim that this example reproduces
that paper or trains a model.

## Write path and read path have independent failure modes

The write path decides whether an observation should be stored, with what
scope and source, and whether it changes an existing fact. An assistant's
generated answer is not automatically reliable evidence for a new memory.
Explicit user statements, tool observations and inferred conclusions need
different trust policies. This example uses explicit, manually authored writes
only; recording a `source` does not verify it.

The read path first establishes eligibility. In the example:

$$
E_i(t,s)=\mathbf{1}[\operatorname{owner}(m_i)=\operatorname{owner}(s)]
\mathbf{1}[\operatorname{thread}(m_i)\in\{\varnothing,\operatorname{thread}(s)\}]
\mathbf{1}[a_i\leq t]\mathbf{1}[b_i\leq t<e_i]
$$

Here $a_i$ is availability, $b_i$ is effective start, and $e_i$ is the exclusive
validity end (conceptually infinity if absent). Scope $s$ carries tenant, user
and thread. Dates have day resolution. A report about November 25 ingested on
December 5 is unavailable on December 3, even though the event already occurred.

The caller supplies identity in this offline demonstration. In a service,
derive it from authenticated context and enforce authorization in the storage
and retrieval path. A record's high score must never compensate for a failed
ownership check. Tests also check that adding ineligible records cannot change
eligible TF-IDF scores: filtering after IDF fitting would still allow excluded
data to influence the ranking.

## Scoring eligible memories

For nonzero query vector $q$ and candidate vector $x_i$:

$$
V_i=\frac{q^\top x_i}{\|q\|_2\|x_i\|_2},\qquad
R_i(t)=2^{-\Delta_i/h}
$$

TF-IDF is nonnegative, so its cosine relevance lies in $[0,1]$. It captures
lexical overlap, not general semantic similarity. The standalone cosine helper
also supports signed vectors; negative cosine cannot be passed directly to
the composite helper, which requires signals in $[0,1]$. Mapping signed cosine
with $(V+1)/2$ is a possible representation choice, but makes orthogonality 0.5;
it would require a different relevance gate. That path is not used here.

The numerical helper scales each vector by its largest absolute coordinate
before normalization to avoid overflow for large finite inputs. Zero vectors
are rejected there. In the text pipeline an out-of-vocabulary query instead
has zero relevance and produces abstention. Empty/tokenless corpora also return
no hits. These are distinct, explicit policies.

Recency age $\Delta_i$ is measured from effective date, not last access. The
default half-life $h=30$ days gives 0.5 after 30 days and 0.25 after 60.
The composite rule is:

$$
S_i=0.6V_i+0.2R_i+0.1P_i+0.1C_i
$$

Importance $P_i$ and confidence $C_i$ are manually assigned metadata. Weights
are finite, nonnegative and sum to one. The score is a heuristic, not a
calibrated probability, utility estimate or factuality judgment. The default
minimum relevance is 0.05; zero-overlap records are always excluded, even
when the configured threshold or relevance weight is zero.

The weighted relevance/recency/importance idea is inspired by Generative Agents;
confidence, the dates, weights, thresholds and word budget are local design
choices. No tuning study establishes that these defaults are appropriate.
Using one decay rate across content types is a teaching simplification. Stable
facts and explicit preferences usually need validity/version control; decay
must not silently replace those controls.

## Profiles and temporal corrections

`profile(scope, key, as_of)` uses an exact key rather than a query embedding.
At most one profile version for a given tenant/user/key can be effective at a
time. Adding an overlapping version fails. `supersede_profile` validates a
candidate store before replacing the live state, so a rejected write leaves
the previous version accessible. This is local atomic behavior, not database
transaction isolation or concurrency safety.

A correction to the editor on November 15 closes Vim at that date and opens
VS Code. Queries before the boundary still return Vim. Correcting
`frontend_language` would not replace `general_language`: the key expresses
the scope of the preference. This example handles explicit key corrections,
not contradictory meanings across arbitrary text records.

Profile corrections must become available when they become effective and
strictly after the old version was known. Late-ingested episodes are allowed,
but backdated profile corrections are rejected. Supporting a correction learned
in December that changes a fact effective in November requires separate valid
time and transaction-time version history. Mutating only an old `valid_until`
would otherwise rewrite what a historical November query could have known.
The example does not implement that full model.

Supersession preserves an old version for historical queries. Expiration makes
a record ineligible without removing it. `forget_user` removes all records for
the tenant/user from the live process, including old versions and future-dated
records. It cannot retract already returned `Memory` objects, erase copies,
clear backups or prove physical erasure. Historical recall is deliberately
unavailable after this deletion.

## Context selection and computational trade-offs

After eligibility and the relevance gate, context selection approximates:

$$
\max_{z_i\in\{0,1\}}\sum_i z_iS_i
\quad\text{subject to}\quad
\sum_i z_iL_i\leq B,\qquad \sum_i z_i\leq K
$$

The code sorts by score and ID, then skips records that do not fit the remaining
budget. This greedy rule is not an optimal knapsack solver and does not model
redundancy, complementary evidence or score per word. $L_i$ counts whitespace
words in content only; sources, IDs, prompt scaffolding and profile injection
also consume real context. A deployed model needs its own tokenizer and a
budget for the complete prompt, response and tool messages.

For $N$ records the metadata scan is linear. With $n$ eligible records, the
TF-IDF fit depends on eligible token volume, sparse similarity on nonzero
features, and full sorting costs $O(n\log n)$. The standalone dense cosine
helper costs $O(nd)$ for dimension $d$. Rebuilding the vocabulary on every
query keeps the demonstration transparent but changes IDF when the eligible
corpus changes and is unsuitable as a default scaling strategy.

Durable storage would add restart recovery, schema evolution, transactions,
retention and deletion propagation. A vector index alone would not provide
those guarantees. Synchronous writes suit corrections that must affect the
next response; background extraction can reduce response-path work but adds
visibility delay and conflicting-write risks. None of these operations is
benchmarked here.

## Local execution record — 2026-12-03

**Status:** executed locally by Codex; interpretation candidates require author
review. No historical run is replaced by this record.

**Hypothesis:** metadata filtering and explicit profile replacement can keep
foreign, future, expired and superseded information out of the selected context
without preventing eligible cross-thread recall.

**Configuration:** Python 3.11.14, NumPy 2.4.6, scikit-learn 1.9.1 and pytest
9.2.0 on Windows. Eight synthetic records total: six for the target tenant/user,
one for another user, one for another tenant. Dates are fixed; current retrieval
uses December 3, 2026. English-stopword TF-IDF is fit on the eligible corpus
only; defaults are top 3, 80 whitespace words, relevance gate 0.05, half-life
30 days and weights $(0.6,0.2,0.1,0.1)$. The demonstration is deterministic;
the numerical library-agreement test separately uses NumPy seed 94.

**Commands:** `python 07-agents/94-agent-memory/example.py` and
`python 07-agents/94-agent-memory/from_scratch.py`, with the repository's stable
interpreter. Both print to stdout; no generated assets are linked or selected.

**Observed retrieval output, in rank order:**

| Case | Selected IDs | Content words |
|---|---|---:|
| Current database query, thread A | db-incident, task, db-fact | 21 |
| Same query, thread B | db-incident, db-fact | 14 |
| Editor on November 10 | editor-v1 | 4 |
| Editor on December 3 | editor-v2 | 5 |
| Unrelated volcano/astronomy query | none | 0 |

Exact profile lookup returned Vim historically and VS Code currently.
Deletion removed six records; subsequent owner retrieval returned zero.
The numerical demo returned relevance $(1,0.8,0)$, recency $(0.5,1,1)$ and
scores approximately $(0.85,0.83,0.35)$. Its third record illustrates why a
composite score alone is insufficient: positive recency/metadata can give a
zero-overlap record a positive score, which the application relevance gate
excludes.

**Validation:** the focused topic command passed 67 tests without skips or
warnings. Tests cover independent scikit-learn cosine agreement, numerical
input handling, scope/temporal exclusion, profile corrections and rejected
writes, deletion, deterministic selection, empty vocabulary and word budgets.
An initial test run had one incorrect fixture-count expectation (seven rather
than six deletions); the corrected expectation passed in the subsequent run.
Repository syntax validation passed for 722 Python files; internal-link
validation passed for 2,825 links in 432 files. Offline dependency checking
reported 103 compatible installed packages, and `git diff --check` found no
whitespace errors. These are local checks; no remote CI run was triggered.

**Interpretation candidate — author review required:** eligibility rules and
versioned profile writes explain the expected behavior of these constructed
cases. Composite scoring does not make ineligible data eligible, and exact-key
lookup avoids ranking competition for known profile fields.

**Limitations:** no held-out retrieval collection, measured latency, calibrated
scores, extraction evaluation, LLM answers, causal comparison or production
security evidence. Hand-authored cases exercise mechanisms, not an estimate of
real-world memory quality or a ranking advantage.

## Evaluation beyond these controls

For labeled relevant set $G$ and returned set $R$, report
$\operatorname{Recall}=|G\cap R|/|G|$ when $|G|>0$ and
$\operatorname{Precision}=|G\cap R|/|R|$ when $|R|>0$. State the empty-set
policy explicitly; when budgets or thresholds return fewer than $K$ memories,
do not silently use $K$ as the precision denominator.

Evaluate writes separately from reads: incorrect extraction can poison future
retrieval even when ranking is correct. Track explicit corrections, temporal
consistency, stale context, unauthorized retrieval, abstention and downstream
task outcomes. Measure latency and complete token usage on a real integration
only when one exists. [LongMemEval](https://arxiv.org/abs/2410.10813) provides
research tasks involving extraction, multi-session and temporal reasoning,
knowledge updates and abstention. It was not run or downloaded for this study.

**Proposed, not executed:** compare similarity-only, balanced and recency-heavy
weights on a separate labeled query set; vary half-lives while retaining
identical eligibility; introduce lexical distractors and report recall versus
budget; compare downstream answers with and without memory. Freeze cases and
labels before tuning, reserve held-out queries and record new dated runs.
