# Control over retrieval

## What changes between a chain and an agent?

A fixed RAG workflow composes retrieval, context assembly and generation:

$$
D_q = R(q,\mathcal D,k), \qquad y = G_\theta(q,C(q,D_q)).
$$

Here $q$ is the question, $\mathcal D$ the corpus, $R$ the retriever, $C$ the
context builder and $G_\theta$ the generator. A workflow can include fixed
branches, query expansion, parallel searches and retries. These do not change
who specifies the allowed execution paths.

A model-directed controller chooses an action $a_t$ from its current state
$s_t$, executes it to receive observation $o_t$, then updates the state:

$$
a_t \sim \pi_\theta(\cdot\mid s_t), \qquad
o_t = E(a_t,s_t), \qquad s_{t+1}=U(s_t,a_t,o_t).
$$

The application still owns tool permissions and hard execution bounds. This
description does not imply reinforcement learning, optimal decisions or an
unrestricted action space. A deterministic policy uses $a_t=\pi(s_t)$ instead.
That is the educational substitute implemented here. It adapts its next search
to retrieved labels, but all its rules are programmed; no model controls it.

## Mapping to the executable example

`Request` includes authored information requirements, shared across all paths.
`State` holds immutable evidence and normalized prior searches. The initial
search uses the question; later searches target the first missing topic.
`Action` exposes only `search`, `answer` and `abstain`. The executor validates
the proposed action before executing a tool.

TF-IDF is fitted once on the four documents, including their topic titles.
L2 normalization makes the sparse dot product a cosine score. Zero-score
documents are excluded, and equal scores use document ID order. `k` must be a
positive integer, while `max_calls` may be zero. Larger k returns at most the
available positive-score documents. No randomness or seed is needed.

The executor enforces a retrieval-call cap outside the policy, plus repeated
query and no-new-document stops. Evidence is deduplicated by ID. A final
decision is allowed after the last permitted search, so completing evidence on
the final call does not force abstention. An early `answer` is blocked when
labels are missing. Explicit policy abstention remains abstention even when
all labels were retrieved. Invalid actions/arguments raise `ValueError`.

No-progress means no new document IDs, not no semantic gain. A novel but
irrelevant document can still consume a call. Similarly, query normalization
only detects identical strings modulo case/whitespace, not equivalent searches.
The hard cap is the final backstop for this finite synchronous example.
There are no network tools, retries or wall-clock deadline implementation.

## Measure the proxy you actually have

Let $F_q$ be the required topic labels and $L(D_q)$ the labels of retrieved
documents. The diagnostic reports:

$$
\operatorname{TopicCoverage}(q)=
\frac{|F_q\cap L(D_q)|}{|F_q|}.
$$

Coverage is undefined (`null` in JSON, `n/a` in stdout) when no topics are
required. `topic_precision` is the fraction of unique retrieved documents whose
labels belong to $F_q$, and is undefined if no document was retrieved. With a
greeting and retrieved documents it is zero. These are label proxies, not
semantic context precision, claim support or generated-answer accuracy.

`retrieval_calls` counts tool executions; `unique_documents` counts accumulated
IDs. The trace also retains every returned ID, including duplicates. A fixed
chain retrieving two documents in one call and an adaptive controller doing
two one-document calls have different overhead but similar evidence capacity.
Count calls and documents separately; neither determines tokens or cost.

The mixed supported/unsupported question retains the supported evidence but
abstains because `salary` is missing. An empty, unknown requirement set also
abstains unless the input is explicitly a greeting. Production systems cannot
assume an oracle supplies complete requirements. Inferring them, handling
paraphrases and detecting omitted subquestions require separate validation.

## Architecture trade-offs and boundaries

| Situation | Candidate starting point | Evidence needed before adding autonomy |
|---|---|---|
| Known FAQ or mandatory retrieval path | Fixed chain | Failures after tuning retrieval/context selection |
| Greetings and known request categories | Fixed routing | Routing quality and unsupported-intent handling |
| Known multi-source task | Explicit multi-search workflow | Cases where predefined source selection fails |
| An observation reveals an unforeseen reference | Bounded model-directed investigation | Better task outcomes on reserved questions after counting controller errors |

Hybrid retrieval combines retrieval methods; hybrid orchestration combines
control strategies. Either architecture can use BM25, dense search or reranking.
Multi-hop retrieval can also be an explicitly programmed workflow.

For sequential execution with separate controller calls, an illustrative model
is $T_{\text{chain}}=T_r+T_g$ and
$T_{\text{agent}}=\sum_i T_{p,i}+\sum_j T_{r,j}+T_g$.
These symbols denote retrieval, generation and policy latencies; the model
excludes overlap, network overhead and retries. The example measures none of
them. Skipping a search can save work, but an LLM controller can cost more than
the skipped retrieval. A fixed route is another baseline.

Under independent critical decisions with equal success probability $p$, all
$n$ succeed with probability $p^n$. This is a mathematical illustration, not an
empirical reliability model: errors can be dependent, and recovery can change
the trajectory. Evaluate end-to-end task success and appropriate abstention
rather than extrapolating from per-step accuracy.

In a real application, keep authorization, tenant filtering, permitted tool
schemas, token/cost caps, wall-clock deadlines and required approvals in the
execution layer. Retrieved text is data and must not grant new permissions.
Record actions, arguments, source IDs, versions and outcomes; no private
chain-of-thought is needed for these operational traces. This example validates
only a local action allowlist and call limits, not a production security boundary.

## Failure exposed by the conflict control

The extra synthetic D5 says 20 vacation days; D1 says 30. Both carry the
`vacation allowance` label. With k=5 the fixed chain can return both and report
`covered`. The extractive builder quotes both incompatible statements. Neither
the controller nor the coverage metric can choose the applicable source.
More retrieval can add contradictions; stopping with full coverage does not
establish correctness. A real system needs source authority, applicability,
versions and claim-level support checks, plus escalation when unresolved.

## Further experiments — not executed

- Replace the handcrafted policy with a real model behind the same executor;
  reserve questions and measure tool selection, early answers and abstention.
- Introduce noisy corpora, paraphrases and references that reveal new search
  requirements; compare against a tuned multi-query fixed workflow.
- Measure paired end-to-end latency, token usage and cost per resolved request
  with shared generation/context caps. Segment by task complexity and report
  uncertainty, failures and model/version configuration.

These are proposals, not results or production recommendations. The dated
diagnostic below is limited to synthetic orchestration mechanics.

## Executed diagnostic — 2026-12-01

**Hypothesis:** widening fixed retrieval can match label coverage without
additional adaptive calls; fixed routing can also skip greeting retrieval.

**Configuration:** Windows CPU, Python 3.11.14, NumPy 2.4.6, SciPy 1.17.1 and
scikit-learn 1.9.1. Four synthetic documents, five authored requests, seven
configurations (35 rows), deterministic TF-IDF and extractive responses.
The independent conflict control adds D5 and runs a fixed k=5 search. No
sampling, model inference or timing measurement was performed.

Command from the repository root:

```powershell
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/example.py --save
```

The actual run used the stable local Python 3.11.14 interpreter. It created
`outputs/diagnostic_20261201T234012483215Z.json` at 23:40 UTC (20:40 in
America/Sao_Paulo). This is an ignored local record, not a linked public asset.
Future `--save` runs create distinct records rather than replacing this one.

**Observed results:**

| Request/control | Fixed k=1: coverage / calls | Fixed k=2: coverage / calls | Adaptive k=1, cap=2: coverage / calls |
|---|---|---|---|
| Greeting | n/a / 1 | n/a / 1 | n/a / 0 |
| Vacation allowance | 1 / 1 | 1 / 1 | 1 / 1 |
| Allowance and rollover | 0.5 / 1 | 1 / 1 | 1 / 2 |
| Unsupported salary | 0 / 1 | 0 / 1 | 0 / 1 |
| Allowance and unsupported salary | 0.5 / 1 | 0.5 / 1 | 0.5 / 2 |

The routed fixed k=2 path matched fixed k=2 coverage and skipped the greeting
search. For the two-topic question, adaptive caps 0/1/2/3 gave coverage
0/0.5/1/1 and used 0/1/2/2 calls. Missing salary evidence caused abstention in
both the unsupported and mixed cases. A wider fixed search returned D2 as
additional, non-required evidence for the single-topic request; the adaptive
path stopped with D1 alone.

In the conflict control, `covered` accompanied both 30-day and 20-day quotes.
This is an intentional failure of the label proxy to detect contradictions.

**Interpretation candidate — author review required:** the wider fixed baseline
removes the narrow-chain disadvantage on this fixture. Routing achieves the
same greeting skip without adaptive control. These observations motivate
testing stronger fixed baselines before attributing value to autonomy.

**Limitations:** tiny authored fixtures; oracle requirements; title-aware lexical
retrieval; deterministic policy; no generated answers, semantic support or
source-applicability verification. Call counts do not demonstrate cost or
latency savings. The conflict fixture illustrates metric insufficiency, not
measured real-world contradiction detection. This run does not rank LLM agents,
validate a held-out dataset or constitute the author's interpretation approval.

**Local verification on 2026-12-01:** the topic-scoped isolated runner passed
33 tests without skips or warnings. Repository syntax parsed 663 Python files;
internal-link validation checked 2,552 targets in 398 files. Offline `uv pip
check` reported all 103 installed packages compatible, using the same Python
3.11.14 environment. `git diff --check` passed. These are local software checks,
not remote CI, browser/GitHub rendering or scientific review.
