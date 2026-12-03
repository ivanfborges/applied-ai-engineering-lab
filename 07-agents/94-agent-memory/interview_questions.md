# Agent memory — interview questions

## Is short-term memory necessarily volatile?

No. Recall scope and durability are different properties. A checkpoint can
persist the current thread, while a process-local store may allow cross-thread
recall without surviving restart. This example demonstrates scope, not durable
storage.

## How do episodic, semantic and profile memory differ?

An episode records an experience with its context and outcome. A semantic
record states a fact or proposition. A profile stores keyed preferences or
attributes. They can share storage infrastructure while requiring different
write, update and retrieval policies. Generalizing episodes into facts requires
validation, not merely repetition.

## What must happen before similarity ranking?

Derive access scope from trusted context; filter ownership, task scope,
availability and validity. Fit or query the retrieval representation without
letting forbidden records influence results. A score is never permission.
The caller-supplied scopes in this study are a test mechanism, not production
authentication.

## Why retrieve profiles by key?

A known field such as `editor` has a structured lookup contract. Similarity
ranking introduces unnecessary competition with old preferences or incidental
mentions. Version and validate the key; use retrieval for less structured
experiences and relevant supporting context.

## Can the newest memory be wrong?

Yes. Recency is a usefulness heuristic. Provenance, authority, validity and
explicit correction rules establish eligibility separately. Neither importance
nor an uncalibrated confidence field supplies a truth probability.

## What happens when an old fact is corrected today?

Distinguish when the new value applies from when the correction became known.
For immediate changes, nonoverlapping valid-time versions can suffice. A late,
backdated correction requires transaction-time history to reproduce what the
system knew earlier. The example rejects that operation rather than rewriting
history silently.

## Is memory just RAG or fine-tuning?

RAG can implement the retrieval part of memory. Memory also governs writes,
updates, scope and forgetting. Context construction selects inputs for an
inference call; fine-tuning updates parameters or adapters. An external memory
write alone does not update model weights.

## How would you select context under a token limit?

Filter and gate first, then select useful, sufficiently diverse evidence within
the full prompt budget. Greedy ranking is a baseline, not an optimal knapsack
solution. Use the deployed tokenizer and reserve space for response and tool
messages. This example counts only content words and does not measure tokens.

## How should an agent forget?

Treat expiration, invalidation and deletion as different operations. Define
what happens to indexes, derived summaries, caches, logs and backups. The toy
`forget_user` removes that user's records from the live store; previously
returned objects and external copies remain outside its guarantee.

## How would you evaluate whether memory is useful?

Test write correctness, relevant recall, corrections, temporal reasoning,
abstention and scope boundaries first. Then compare downstream task outcomes
on held-out cases with and without memory, measuring actual latency and token
use. Passing synthetic controls is necessary for this implementation but does
not demonstrate an improvement in agent answers.

## When would you avoid persistent memory?

When independent requests already supply all necessary evidence, historical
context may add stale data, privacy burden and operational cost without useful
continuity. Start from the task requirement and add persistence only when it
solves a concrete need.
