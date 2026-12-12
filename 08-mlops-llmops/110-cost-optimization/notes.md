# Cost accounting and policy design

## Budget the task across calls

A model's context limit is a feasibility constraint. The application also
needs a token budget for instructions, user input, retrieval, tool results and
output. In RAG, deduplicate overlapping evidence and check how often trimming
removes sources required to answer. In document intelligence, a page range or
field extraction budget can limit irrelevant context. In a tool-using workflow,
count retries, tool output and follow-up calls against the same task budget.

The fixture preserves a 1,600-token prefix and reduces the remaining input from
1,400 to 200 tokens. For each call it reserves uncached input and up to 512
output tokens at the selected tariff, plus validation when applicable. Actual
charges use the realized output and eligible cached input. Before fallback, the
policy compares the new reservation with the remaining cap. A denied fallback
keeps the spend already incurred and leaves the task without a delivered answer.

## Account for reuse and batch tariffs

For total input $I$, cached input $I_c$, output $O$ and rates per million tokens,
the modeled call charge in USD is

$$
c = \frac{(I-I_c)r_i + I_c r_c + O r_o}{10^6}, \qquad 0 \le I_c \le I.
$$

The implementation represents charges in integer nanodollars so an exact budget
boundary is deterministic. Under a fixed initial route and tariff, with $N$ calls,
hit probability $h$ and $L$ cached tokens per hit, the expected gross saving is
$NhL(r_i-r_c)/10^6$. Net saving also includes cache-write, storage, lookup and
invalidation costs whenever those apply. Report the eligible population and
cached token fraction alongside the hit rate.

| Cache | Reused object | Design question |
|---|---|---|
| Exact response | A complete answer for an equivalent request | Does the key include tenant, authorization scope, source snapshot and prompt/model configuration? |
| Semantic response | An answer found by similarity search | Could a close match differ in intent, date, entity or access rights? |
| Context or serving prefix | Input processing or prefix KV states | How much input actually matches, and what are the storage, eviction and routing constraints? |
| Embedding or retrieval | A vector or set of search results | Which corpus, model, ACL and retrieval versions invalidate the entry? |

KV reuse within a single autoregressive generation also saves repeated work as
the sequence grows. Cross-request prefix caching shares compatible prefix state
and still requires decoding new output. The study models the tariff of an
exogenous prefix hit, with no cache population or lifecycle. The design and
billing details depend on the serving system. [Gemini context caching](https://docs.cloud.google.com/gemini/platform/models/capabilities/context-caching), [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).

Offline batch inference can process jobs asynchronously. End-to-end completion
time then includes waiting and execution. An online inference engine can instead
schedule active sequences together to improve utilization, with competing effects
on tail latency. This fixture assigns an offline tariff and excludes cache
discounts on that path by assumption. Check compatibility, deadlines and the
provider's charging rules before projecting savings. [Gemini batch inference](https://docs.cloud.google.com/gemini/platform/models/consumption-options/batch-inference).

## Route first, escalate selectively

A router chooses the initial model from request features such as task type,
context length or risk. Evaluate it on the actual workload mix and the slices
where a routing error is most costly. In the example, difficulty is a perfectly
observed fixture field. A learned router adds classification uncertainty and
its own cost. [RouteLLM](https://arxiv.org/abs/2406.18665).

For a two-model cascade with fixed costs for small inference $c_s$, validation
$c_v$ and premium inference $c_p$, and a fallback that always runs when the
validator rejects, expected spend per task is

$$
\mathbb{E}[C] = c_s + c_v + q c_p.
$$

For $c_p>0$, the cascade costs less per task than direct premium inference when
$q < 1-(c_s+c_v)/c_p$. A nonpositive threshold means there is no cheaper
fallback rate. With variable tariffs and token counts, use the expected cost
conditional on premium escalation in the last term. With a spend cap, count
executed escalations for fallback cost and track denied escalations as outcomes.

If $p$ is small-model correctness, $d$ is the fraction of incorrect answers
that the validator rejects, and $f$ is the fraction of correct answers it
rejects, the pre-budget escalation rate is $q=(1-p)d+pf$. The fraction of
all tasks that deliver an incorrect small-model answer is $(1-p)(1-d)$.
A low escalation rate can indicate missed errors. A high rate can include
unnecessary escalation of correct answers. Premium quality should also be
evaluated on the escalated population, where errors can be correlated.

A quality cascade uses the output of the first call to decide whether to
escalate. An outage fallback handles operational errors such as timeouts or
capacity failures and needs separate retry, deadline and billing rules. The
example covers the quality cascade with one possible escalation.

## Measure the end-to-end outcome

Cost per successful task divides spend across all offered tasks, including
failed and blocked work, by the total independently verified successes. With
zero successes the ratio is undefined. Report the task count, successful and
wrong deliveries, and budget blocks to show which workloads contribute to the
ratio. A cheaper policy can look attractive on aggregate while shedding hard
tasks. In deployment, also account for relevant storage, retrieval, evaluation,
human review and retries. Use delayed quality labels and latency measurements
on a representative workload to test the economic result. [Day 107 monitoring](../107-monitoring-llm/), [Day 108 evaluation](../108-llm-evaluation/).

## Exercises for further study

- Vary the validator's two error rates independently. Check spend, wrong answers and escalations by task type.
- Vary both prefix coverage and the price of cache writes or storage. Find the break-even reuse rate.
- Add arrival times and deadlines, then compare an offline batch tariff with a queue that can miss task deadlines.
