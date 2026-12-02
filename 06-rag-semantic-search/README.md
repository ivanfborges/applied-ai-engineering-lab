# Embeddings, Semantic Search and RAG

[Repository overview](../README.md) · [Full roadmap](../ROADMAP.md)

Module 6 spans global Days 78–88. **11 of 11 studies are implemented.**
Author interpretation review is pending and remains separate from implementation.

| Day | Implemented study | Evidence and review status |
|---:|---|---|
| 78 | [Modern Embeddings](78-modern-embeddings/) | NumPy geometry, exact metric/ranking contracts, masked pooling and pinned CPU sentence-encoder/TF-IDF example on synthetic text; author interpretation review required |
| 79 | [Vector Databases](79-vector-databases/) | Educational exact/IVF search, real CPU FAISS Flat/HNSW/IVFFlat, eligibility counterexample and dated synthetic evidence; database/service comparisons are architectural and pgvector SQL is unexecuted; author interpretation review required |
| 80 | [Approximate Nearest Neighbors](80-approximate-nearest-neighbors/) | NumPy IVF, real CPU FAISS query-effort sweeps on fixed HNSW/IVF indexes, exact controls and dated evidence; separate visual IVF-PQ experiments; actual ScaNN remains unexecuted; author interpretation review required |
| 81 | [RAG Architecture I](81-rag-architecture/) | Synthetic ingestion, provenance-preserving word windows, exact sparse TF-IDF search, whole-chunk context budgets and cited extractive substitute; six diagnostic configurations with source/span coverage; no LLM execution; author interpretation review required |
| 82 | [RAG Chunking Strategies](82-rag-chunking-strategies/) | Tested windows, recursive/structural/similarity splitting, metadata, parent expansion and source-position metrics; separate 13-group visual lab and optional dashboard, with executed synthetic TF-IDF/pinned CPU dense sweeps; no LLM or production benchmark; author interpretation review required |
| 83 | [Retrieval Strategies](83-retrieval-strategies/) | Tested BM25, exact pinned CPU dense retrieval, RRF and common metadata eligibility; executed synthetic depth diagnostics separate candidate recall, final top-k and unsupported queries; no ANN, reranker or LLM; author interpretation review required |
| 84 | [Reranking](84-reranking/) | Analytical 36-configuration diagnostic plus a twelve-group offline visual lab on 60 fictional documents/four queries: real pinned CPU dense retrieval/reranker, eager attention, tested MMR and context preservation, 45 warm local timing rows; no LLM or production benchmark; author interpretation review required |
| 85 | [Grounding and Citations](85-grounding-and-citations/) | Tested claim-support/citation metrics over explicit synthetic annotations, actual TF-IDF contradiction scores, citation-inflation/evidence-removal controls and versioned snapshot/quote integrity checks; no semantic verifier or LLM; author interpretation review required |
| 86 | [RAG Evaluation](86-rag-evaluation/) | Tested rank-aware context precision, ID/claim recall, faithfulness, completeness, abstention and manual reverse-question lexical proxy; three synthetic questions/twelve fixed scenarios with dated records; no LLM judge or system benchmark; author interpretation review required |
| 87 | [RAG Chain vs RAG Agent](87-rag-chain-vs-rag-agent/) | Shared TF-IDF, wider fixed/routed baselines, bounded deterministic adaptive policy and termination tests; 35 synthetic rows and conflicting-policy control; no LLM agent or cost/latency benchmark; author interpretation review required |
| 88 | [RAG in Production](88-rag-in-production/) | Scoped exact/semantic TTL cache mechanisms, bounded serving fallback, charged failed attempts and paired synthetic snapshot replay; constructed-vector false-hit control; modeled latency/cost only, no LLM or production benchmark; author interpretation review required |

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
from semantic relevance, service latency and process memory. The separate
[visual laboratory](80-approximate-nearest-neighbors/VISUAL_LAB.md) executes
IVF-PQ and construction-parameter sweeps; actual ScaNN remains unexecuted.

Day 81 connects document preparation to retrieval, context selection and the
generation boundary. Its [technical notes and dated record](81-rag-architecture/notes.md)
distinguish source retrieval from complete evidence-span inclusion. The offline
extractive substitute quotes passages; it does not run an LLM or validate
whether those passages answer the question.

Day 82 isolates segmentation from representation changes and compares evidence
admission under shared context caps. Its [notes and dated records](82-rag-chunking-strategies/notes.md)
distinguish unique evidence coverage, repeated context and whole-unit budget
exclusions. Lexical boundary detection teaches the semantic-chunking mechanism
in the analytical baseline, whose original records do not evaluate dense
semantic segmentation.

Its separate [visual learning laboratory](82-rag-chunking-strategies/VISUAL_LAB.md)
uses nine synthetic documents and ten queries, real measurements, thirteen
visual groups and an optional local dashboard. Dense CPU diagnostics use a
pinned cached model and explicit long-input subwindows. Their records remain
separate from the original analytical runs; author review remains pending.

Day 83 compares lexical, dense and fused rankings under identical eligibility
constraints. Its [notes and dated diagnostic](83-retrieval-strategies/notes.md)
separate candidate coverage from final ranking and demonstrate post-filter result
loss with a fixed-score control. The synthetic judgments and interpretations
remain pending author review; retrieval does not implement answer abstention.

Its separate [ten-group visual laboratory](83-retrieval-strategies/VISUAL_LAB.md)
uses 100 fictional documents, twelve fixed queries, actual pinned CPU embeddings,
offline interactive controls, development-selected fusion parameters and measured
reserved-query diagnostics. Analytical surfaces, rank controls and independent/
rank-correlated filtering simulations remain explicitly distinct. Six previews
were technically inspected; interpretation review remains pending.

Day 84 separates candidate discovery, joint pair scoring, diversity selection
and contextual compression. Its [notes and dated record](84-reranking/notes.md)
show that better document-level ranking can coexist with missing exception
evidence; lexical extraction can remove a qualification even with spare budget.
The synthetic judgments and interpretation candidates require author review.

Its separate [visual laboratory](84-reranking/VISUAL_LAB.md) adds offline HTML
controls, twelve connected groups, real pinned CPU models, token attention,
candidate/oracle recall, full-universe metrics and source-aware compression.
The four-query ranking comparison and single-query warm timing grid are separate
diagnostics; lower redundancy does not guarantee better nDCG or complete context.
Implementation and browser checks do not approve the fixture's interpretations.

Day 85 separates evidence support from attribution and source integrity. Its
[notes and dated diagnostic](85-grounding-and-citations/notes.md) contrast
available-context faithfulness, citation completeness, useful-link precision
and ID validity on a fictional policy. Exact hash/span checks establish snapshot
integrity, while semantic support remains an explicit AI-assisted annotation.
No LLM generation, entailment classifier or source-authority decision is implied;
the labels and interpretation candidates require author review.

Day 86 separates ranking, evidence sufficiency, answer-claim support and task
coverage. Its [notes and dated diagnostic](86-rag-evaluation/notes.md) expose
stale-source, equivalent-evidence, contradiction and abstention controls using
explicit synthetic annotations. The lexical proxy is not a semantic relevance
judge, and the fixture is not a human-validated held-out golden set. Annotation
and interpretation review remain pending.

Its separate [thirteen-group visual laboratory](86-rag-evaluation/VISUAL_LAB.md)
adds offline mechanism animations and 3D controls, a 168-case synthetic dataset
with whole-domain splits, paired bootstrap, simulated evaluator calibration and
illustrative release gates. No real LLM judge, human-labeling study or production
release is implied; the visual and analytical execution records remain separate.

Day 87 separates fixed orchestration from model-directed retrieval decisions.
Its [notes and dated diagnostic](87-rag-chain-vs-rag-agent/notes.md) compare fixed
top-k breadth, greeting routing and a handwritten adaptive policy using shared
retrieval and extractive responses. Label coverage does not detect conflicting
facts; this simulation does not implement an LLM agent. Interpretation review
remains pending.

Day 88 connects cache consistency, deadlines and cost accounting to independent
answer evaluation. Its [notes and dated diagnostic](88-rag-in-production/notes.md)
separate delivered responses, correct answers, stale provenance and accepted
cache hits across a synthetic source update. Per-snapshot and paired summaries
support regression inspection without implementing an online evaluation service.
No LLM generation system or production deployment is implied; author review
of assumptions and interpretation candidates remains pending.
