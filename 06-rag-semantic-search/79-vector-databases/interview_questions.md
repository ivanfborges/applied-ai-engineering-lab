# Senior interview questions

**Is FAISS a vector database?**

It is a similarity-search library. An application still needs a stable mapping
from row IDs to records plus metadata, coordinated persistence, access rules and
serving. Saving the index does not make two independent stores transactional.

**Why start with exact search?**

It establishes the neighbor baseline under an explicit metric and eligible
population. It may also satisfy a small workload. Index size alone cannot decide
whether ANN's operational cost is justified.

**When does inner product implement cosine?**

When query and document vectors are nonzero and normalized to unit L2 norm. For
unit vectors squared L2 is $2-2q^\top x$. Without normalization, magnitudes can
change rankings. The metric should follow the encoder's intended contract.

**Why can a tenant-filtered query return fewer than k results?**

Candidate search may spend its budget on other tenants before filtering. This
study's exact global top-3 counterexample returns no eligible records although
two exist. Evaluate against exact neighbors within the eligible population;
consider integrated filtering, partitioning or iterative expansion. Fixed
overfetching is not a coverage guarantee.

**Do metadata filters establish tenant security?**

Only if trusted application/database policies enforce them throughout the data
path. User-supplied tenant text or an LLM instruction is insufficient. Separate
access enforcement from the search algorithm's ability to fill the candidate set.
Recheck before content reaches downstream models, logs and shared caches.

**Does probing every IVF partition make search exact?**

For IVFFlat without scan caps, it visits all indexed vectors and evaluates their
full distances. IVF-PQ still has quantization error unless exact rescoring and
sufficient candidate retention recover the desired result. Tie policies and
floating-point tolerances also matter.

**What does 100% ANN Recall@10 mean?**

It means agreement with the exact vector baseline under a defined population and
tie policy. It says nothing by itself about semantic relevance, current document
validity, citation correctness or generated answer accuracy. Missing result IDs
such as `-1` must never count as neighbors.

**How would you compare pgvector, Pinecone, Weaviate and Vertex AI Vector Search?**

Start with requirements: relational joins/transactions, operations ownership,
hybrid retrieval, existing cloud constraints, update freshness, recovery, filtered
quality and measured latency under realistic concurrency. Choose candidates to
evaluate, not an unconditional winner. This study documents their responsibilities
but executes FAISS only.

**How do you estimate memory before benchmarking?**

Multiply vector count by dimension and bytes per component. Then budget separately
for index structures, metadata, replicas, resident caches and serving overhead.
PQ payload estimates exclude codebooks and auxiliary data. Arithmetic is not a
measurement of process memory.

**What breaks when changing embedding models?**

Coordinates may become incomparable even at the same dimension. Version the
encoder, preprocessing, normalization and metric; rebuild the corpus in a
separate index, evaluate, synchronize record versions and define rollback.

**Design a legal-document retrieval service with frequent updates.**

Separate ingestion from queries. Give chunks stable document/version identities,
preserve source/page provenance, enforce jurisdiction/effective-date/access
constraints, and make updates idempotent. Evaluate eligible neighbor recall,
human-judged evidence relevance, freshness and recovery independently. Retrieve
and rerank within explicit budgets before assembling citations. Set service-level
targets only after workload measurements; no such deployment is established here.
