# Embeddings, Semantic Search and RAG

[Repository overview](../README.md) · [Full roadmap](../ROADMAP.md)

Module 6 spans global Days 78–88. **1 of 11 studies is implemented.**
Author interpretation review is pending and remains separate from implementation.

| Day | Implemented study | Evidence and review status |
|---:|---|---|
| 78 | [Modern Embeddings](78-modern-embeddings/) | NumPy geometry, exact metric/ranking contracts, masked pooling and pinned CPU sentence-encoder/TF-IDF example on synthetic text; author interpretation review required |

Day 78 connects learned representations with the geometry used to score them.
Read its [technical notes and dated record](78-modern-embeddings/notes.md) for
normalization assumptions, execution evidence and limitations. A similarity
score is not a calibrated probability, factual check or relevance judgment.

The separately requested [visual laboratory](78-modern-embeddings/VISUAL_LAB.md)
implements 15 experiment groups, real local encoding/reranking and a live search
app. Its six inspected preview candidates and interpretation judgments await
author review; the original analytical evidence remains separate.

Days 79–88 remain **planned**: vector databases, approximate neighbors, RAG
architecture, chunking, retrieval strategies, reranking, grounding, evaluation,
chain/agent choices and production considerations. No placeholder topic folders
or implemented RAG generation system are implied.
