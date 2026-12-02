# Interview questions

**What makes retrieval agentic?**

The controller's delegated execution decisions, not the number of searches.
A model may select a source or formulate the next search from observations.
Fixed routing and conditional retries remain workflows when code specifies them.

**Does this example implement a RAG agent?**

It implements a deterministic simulation of adaptive orchestration. Both
requirements and policy rules are authored, and responses are extracted quotes.
It is useful for inspecting state and executor contracts, not for assessing LLM
reasoning or agent reliability.

**Why compare a wider fixed chain?**

A k=1 baseline cannot retrieve two distinct documents in one call. An adaptive
loop given two calls has an evidence-capacity advantage. Compare a fixed k=2
path and count documents as well as calls before assigning value to autonomy.
The same principle applies to stronger query rewriting and context budgets.

**Does an agent need to decide whether to search for a greeting?**

A known greeting can follow a fixed route. In this fixture it is an explicit
label; actual intent detection would need evaluation, including mixed requests.
Skipping retrieval is not evidence of agentic execution.

**How would you bound a faulty policy?**

Validate action names and arguments, enforce tool permissions and budgets in
application code, track repeated searches and evidence novelty, and provide
explicit terminal states. Network tools also need deadlines and bounded
retries. A policy prompt alone cannot enforce these limits.

**When is evidence sufficient?**

When it supports all necessary claims under the task's applicability rules and
no blocking contradiction remains. Here topic labels merely approximate that
condition; the conflict control attains full coverage with incompatible facts.
Similarity, retrieved IDs and policy confidence cannot settle factual support.

**How would you justify a model-directed agent?**

First tune a fixed baseline and predefined routes on development data. Compare
on reserved tasks with the same sources, permissions and context/generation
limits. Inspect correctness, support, appropriate abstention, trajectory errors,
latency and cost per successful task, segmented by complexity. Introduce model
control where observed gains satisfy the application's constraints.
