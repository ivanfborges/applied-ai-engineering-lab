# Grounding and citations — interview practice

## Does RAG eliminate hallucinations?

No. Retrieval can miss evidence, select an obsolete source, or return text the
generator misreads. Evaluate source availability, claim support and attribution
separately. The local example does not run a generator and cannot measure a
reduction in hallucinations.

## Why can similarity fail on a contradiction?

Two sentences can share almost every token while differing in an amount or a
negation. C1 and C2 both retrieve S1 first here, but their annotated relations
differ. Similarity selects candidate evidence; it does not establish entailment.

## Can a claim be faithful but uncited? Can a citation be valid but incorrect?

Both. C3 has support in S2 but no marker. C2 names S1 correctly, while S1
contradicts it. Context faithfulness, citation completeness and citation precision
therefore need different numerators. Resolving IDs measures only one prerequisite.

## How do you choose denominators and handle empty answers?

Count atomic factual claims for faithfulness/completeness and distinct
claim-to-source links for precision/validity. Deduplicate within a claim, retain
unknown IDs in link denominators, and return not applicable for zero denominators.
An answer with no factual claims is not automatically perfectly faithful.

## How do you evaluate a claim that requires two sources together?

Annotate sufficient evidence sets, then require a whole set in the cited context.
Do not label each individually insufficient passage as fully supporting. Decide
how to score necessary contributors and redundant links. The implemented metrics
assume individual sufficiency and do not solve joint inference.

## What does a source hash prove?

It binds the exact supplied snapshot under a defined serialization. Combined
with offsets and a quote, it helps detect changes and reconstruct attribution.
It does not prove the original source was authentic, accurate, current or complete.
Preserve document versions, extraction metadata and source permissions separately.

## What should happen with conflicting sources?

Make the conflict visible. Establish authority, effective date and applicability;
do not silently pick the source that agrees with the answer. Unresolved cases
may require abstention or human review. The lab's existential support count can
be one even when a contradicting source is also available; inspect its audit rows.

## How would you validate an NLI model or LLM judge?

Use domain-representative, independently reviewed claim/evidence labels,
including irrelevant, contradictory, temporal and multi-source examples. Separate
prompt/threshold development from final evaluation. Measure unsupported releases
and coverage, not only average agreement; examine critical errors and judge
instability. A judge must not see the gold labels while predicting support.

## When should verification be deterministic?

When checking IDs, exact quotations, bounds, arithmetic or explicit constraints.
These checks complement semantic review. In this example the tampered quote
fails a deterministic check, whereas C2's semantic relation is supplied as a label.

## Give a short explanation suitable for an interview.

Grounding asks whether evidence supports a claim. Citations expose the links;
traceability preserves the exact source snapshot and processing record. I would
evaluate support and attribution separately, use deterministic checks for
structural facts, validate semantic judgments against human labels, and withhold
claims whose evidence or applicability is unresolved.
