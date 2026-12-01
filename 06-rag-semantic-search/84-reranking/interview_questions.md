# Interview questions — Reranking

**When is adding a reranker justified?**

When evidence is often in the candidate pool but poorly ordered at the final
cutoff, and a controlled evaluation shows an improvement worth its cost. Poor
candidate recall first requires better discovery. High retrieval metrics still
do not explain generation failures or establish answer quality.

**Can reranking improve recall?**

It can promote relevant candidates into a smaller final top-k. Pure reordering
does not change recall over the full candidate set. Recall denominators must
include all relevant documents, including ones not retrieved.

**Why not cross-encode every document in a million-document corpus?**

The full joint representation depends on the query/document pair. It cannot
be directly reused as an independently indexed document embedding for ANN.
A bounded first-stage candidate pool avoids scoring every pair for every query.

**Does pairwise training require pairwise inference?**

No. A pairwise loss can compare independently computed scalar scores during
training; inference can score individual query/document pairs and sort them.
The inference architecture and training objective are separate choices.

**How does MMR complement a cross-encoder?**

The cross-encoder supplies relevance. MMR trades relevance against similarity
to already selected passages. It can discard a highly relevant duplicate but
can also add irrelevant novelty. Its lambda depends on numerical score scales.

**What happens at lambda zero, one, and with tied scores?**

This implementation seeds with maximum relevance for every lambda and keeps
input-order ties. At zero, subsequent selections use diversity only. At one,
it returns relevance order. These policies should be explicit because boundary
behavior is otherwise ambiguous.

**Why not feed raw logits and cosine directly into MMR?**

Their scales can differ considerably, making lambda hard to interpret. Scaling
can help define a policy but has its own assumptions. Within-pool min-max changes
when pool composition changes; sigmoid preserves score order without establishing
calibration. Validate the complete policy on representative held-out queries.

**What makes an extractive compressor unsafe for evidence preservation?**

Verbatim extraction can omit a qualification, date, negation or dependency.
Provenance identifies the source; it does not prove sufficiency. Evaluate
condition retention and supported claims, not just shortened word/token counts.

**Why can nDCG improve while evidence coverage stays poor?**

Document-level grades and position rewards may favor several duplicate answers
while omitting an exception. Measure distinct required facts and final context
inclusion as well. Candidate-conditioned IDCG can hide additional retrieval loss.

**What would you check before deploying this fixture's pipeline?**

Representative reviewed qrels, domain/language fit, held-out evaluation,
eligibility enforcement, explicit long-input handling, calibrated fallback and
timeout policies, provenance, end-to-end answer support, and measured latency
and cost. None follows from passing this educational example's tests.
