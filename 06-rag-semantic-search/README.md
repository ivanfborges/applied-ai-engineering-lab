# Embeddings, Semantic Search and RAG

[Repository overview](../README.md) · [Full roadmap](../ROADMAP.md)

Module 6 spans global Days 78–88. **4 of 11 studies are implemented.**
Author interpretation review is pending and remains separate from implementation.

| Day | Implemented study | Evidence and review status |
|---:|---|---|
| 78 | [Modern Embeddings](78-modern-embeddings/) | NumPy geometry, exact metric/ranking contracts, masked pooling and pinned CPU sentence-encoder/TF-IDF example on synthetic text; author interpretation review required |
| 79 | [Vector Databases](79-vector-databases/) | Educational exact/IVF search, real CPU FAISS Flat/HNSW/IVFFlat, eligibility counterexample and dated synthetic evidence; database/service comparisons are architectural and pgvector SQL is unexecuted; author interpretation review required |
| 80 | [Approximate Nearest Neighbors](80-approximate-nearest-neighbors/) | NumPy IVF, real CPU FAISS query-effort sweeps on fixed HNSW/IVF indexes, exact controls, candidate counts and dated recall/latency/build/serialized-size evidence; ScaNN/PQ conceptual; author interpretation review required |
| 81 | [RAG Architecture I](81-rag-architecture/) | Synthetic ingestion, provenance-preserving word windows, exact sparse TF-IDF search, whole-chunk context budgets and cited extractive substitute; six diagnostic configurations with source/span coverage; no LLM execution; author interpretation review required |

Day 78 connects learned representations with the geometry used to score them.
Read its [technical notes and dated record](78-modern-embeddings/notes.md) for
normalization assumptions, execution evidence and limitations. A similarity
score is not a calibrated probability, factual check or relevance judgment.

The separately requested [visual laboratory](78-modern-embeddings/VISUAL_LAB.md)
implements 15 experiment groups, real local encoding/reranking and a live search
app. Its six inspected preview candidates and interpretation judgments await
author review; the original analytical evidence remains separate.

Day 79 connects indexes with record lifecycle, eligibility and retrieval serving.
Its [technical notes and dated record](79-vector-databases/notes.md) distinguish
neighbor recall, semantic relevance and application quality; no database server
or managed service is exercised.
Its separate [13-group visual laboratory](79-vector-databases/VISUAL_LAB.md)
adds offline explorers, educational algorithm traces, PQ, RRF, filter controls,
theoretical storage and 88 measured synthetic FAISS configurations. Four previews
were technically inspected; interpretation review remains pending.

Day 80 isolates approximation mechanisms and query budgets. Its
[technical notes and dated records](80-approximate-nearest-neighbors/notes.md)
separate synthetic neighbor recall, warm serial latency and serialized size
from semantic relevance, service latency and process memory. ScaNN and PQ
remain conceptual extensions, not executed comparisons.

Day 81 connects document preparation to retrieval, context selection and the
generation boundary. Its [technical notes and dated record](81-rag-architecture/notes.md)
distinguish source retrieval from complete evidence-span inclusion. The offline
extractive substitute quotes passages; it does not run an LLM or validate
whether those passages answer the question.

Days 82–88 remain **planned**: chunking, retrieval strategies, reranking, grounding, evaluation,
chain/agent choices and production considerations. No placeholder topic folders
or implemented RAG generation system are implied.
