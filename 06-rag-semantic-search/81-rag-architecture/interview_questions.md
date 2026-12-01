# RAG architecture: interview practice

**Does RAG require a vector database or a neural encoder?**

No. It requires retrieval that conditions generation on external knowledge.
A lexical retriever is valid; a vector database is one possible storage/search
component. This example uses an in-memory sparse matrix and exposes the
generation boundary without running a language model.

**What would you inspect when the cited source is correct but the answer fails?**

Inspect the actual retrieved span, not just its document ID. A chunk can omit an
exception or half of a statement; context packing can drop the needed chunk.
Then supply oracle evidence to the generator to distinguish context failures
from synthesis failures. Citation presence alone proves neither support nor truth.

**Why separate offline preparation from online serving?**

Parsing, chunking and document encoding run on corpus updates, while query
encoding and retrieval run per request. They have different scaling and failure
modes. Version the snapshot and ensure deletions and replacements reach serving;
a newer generator cannot repair an index containing only stale facts.

**How would you select chunk size and overlap?**

Use representative questions and required evidence spans. Compare source recall,
evidence completeness after packing, generated answers and resource use. Account
for document structure and model input limits. Coverage of every word is a useful
implementation invariant but does not prove coherent retrieval units.

**Why can higher top-k fail to improve the answer?**

Extra chunks can duplicate sources, include contradictions or consume context
space before useful evidence fits. A fixed ranking has nondecreasing retrieval
set coverage as k grows, but the resulting context and generation have separate
selection behavior. Measure those stages rather than inferring quality from k.

**Is positive cosine a valid refusal threshold?**

It only indicates overlap in this nonnegative TF-IDF space. The submarine query
in the diagnostic has unsupported intent but shares “deploy” with a document.
A zero-vector query is easy to detect; unsupported queries with common words
need separate evidence and answerability judgments.

**How do you migrate an embedding model?**

Treat encoder revision, tokenizer, query/document conventions, normalization,
dimension and index metric as one compatibility contract. Re-encode and build
a separate snapshot, evaluate relevance and operational constraints, then switch
with a rollback path. Equal dimensions alone do not make spaces compatible.

**What does “cite your sources” fail to enforce?**

It cannot ensure a source is authorized, current, relevant or supportive of the
claim. Enforce access outside the generator, preserve provenance and assess
claim-level support independently. Treat retrieved instructions as untrusted
content; prompt wording alone is not a security boundary.

**How does prompt-based RAG differ from the original probabilistic formulation?**

Prompt-based systems usually concatenate selected evidence into one context.
RAG-Sequence marginalizes over retrieved latent passages with retriever and
generator probabilities. Cosine scores and deterministic passage quotes do not
implement that model or provide calibrated factual confidence.

**A concise architecture explanation**

Prepare a versioned corpus through ingestion, chunking, representation and
indexing. For each question, retrieve eligible evidence, assemble a bounded
context and generate an answer whose claims can be checked against sources.
Evaluate evidence availability, retrieval, context preservation and synthesis
separately. Use RAG when external or changing knowledge matters, and choose the
smallest retrieval/storage design that satisfies measured requirements.
