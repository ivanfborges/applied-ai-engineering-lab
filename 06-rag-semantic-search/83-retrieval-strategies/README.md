# Day 83 — Retrieval Strategies

How do lexical matching, dense similarity and metadata constraints interact when
the final result budget is small? This study separates **scoring**, **eligibility**,
**candidate discovery** and **fusion** using ten synthetic English documents.
They describe fictitious administrative and technical procedures; they are not
legislation, legal advice or an external dataset.

BM25 supplies term-level evidence, a real pretrained CPU encoder supplies dense
vectors, and Reciprocal Rank Fusion (RRF) combines their eligible candidate lists.
The experiment varies candidate depth while holding final top-k fixed. A separate
fixed-score control isolates the loss caused by filtering after a small top-k.
This matters in search and RAG because a downstream reranker cannot recover
evidence that never enters its candidate set.

Implementation and automated checks are separate from interpretation approval.
**Author review required** for the synthetic judgments and interpretation
candidates in the [technical notes and dated execution record](notes.md).

| File | Purpose |
|---|---|
| [from_scratch.py](from_scratch.py) | Exhaustive BM25, exact cosine, deterministic top-k, RRF and ID-based metrics |
| [example.py](example.py) | Synthetic corpus, eligibility policy, pinned local encoder and dated JSON diagnostics |
| [tests/test_retrieval.py](tests/test_retrieval.py) | Hand-calculated numerical oracles, sklearn cosine agreement, eligibility and real cached CPU encoding |
| [notes.md](notes.md) | Formulas, scoring policies, evaluation denominators, trade-offs and execution evidence |
| [interview_questions.md](interview_questions.md) | Questions about fusion, candidate loss, identifiers and evaluation |
| [references.md](references.md) | Primary sources and pinned model provenance |
| [VISUAL_LAB.md](VISUAL_LAB.md) | Ten-group offline visual laboratory, methodology, executed records and preview provenance |
| [visualization_lab.py](visualization_lab.py) | Single CLI for real encoding, measurements, PNG/GIF exports and the interactive HTML gallery |
| [tests/test_visual_lab.py](tests/test_visual_lab.py), [tests/test_visual_exports.py](tests/test_visual_exports.py) | Expanded numerical checks and actual temporary exports |

## Run from the repository root

Use Python 3.11+ in an isolated environment. Dependencies are defined by the
canonical root extra; no separate requirements file, database, API key or GPU
is needed:

```powershell
python -m pip install -e ".[dev,embeddings]"
```

The default cache is shared with Day 78 at
`06-rag-semantic-search/78-modern-embeddings/outputs/model-cache/`.
Prepare it explicitly while online only if it is absent:

```powershell
python 06-rag-semantic-search/83-retrieval-strategies/example.py --prepare-model
```

Preparation downloads the public model files and exits without running the study.
Ordinary execution uses local files only, fails clearly for an incomplete cache,
and never downloads a substitute model. `--model-cache <directory>` selects a
different ignored cache; use the same option for preparation and execution.

```powershell
python 06-rag-semantic-search/83-retrieval-strategies/example.py
python 06-rag-semantic-search/83-retrieval-strategies/example.py --depths 1 3 6 --k 2
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/83-retrieval-strategies
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

The integration test requires the default pinned cache, as prepared by the
repository's Day 78 CI setup; it fails rather than skipping if resources are
missing. For the established local interpreter, replace `python` with
`.\.local\environments\n09-full-2026-11-13\Scripts\python.exe`.

Each example run prints summary metrics and writes a new timestamped JSON file
under this topic's ignored `outputs/`. It contains the fixture, source hashes,
model revision, package versions, rankings, scores, eligible IDs, candidate
recall, final metrics and interpretation-review boundary. Existing records are
not overwritten. These analytical JSON records remain local. The separate visual
laboratory below curates a small public preview set from different runs.

## Reading the comparison

- Dense search uses normalized 384-dimensional MiniLM embeddings and exact
  cosine ranking. Similarity is not a relevance probability or factual check.
- BM25 uses full-corpus statistics and distinct query terms; only positive
  lexical scores become candidates. Empty or OOV lexical queries return no hits.
- Both retrieval branches apply the same tenant, jurisdiction and status
  predicate **before candidate truncation**. RRF uses one-based ranks, constant
  60 and document-ID deduplication across branches.
- Final precision uses the requested k as denominator even when fewer results
  are returned. Recall uses all relevant IDs in the eligible corpus. RR is
  truncated at k. Candidate recall is reported separately.
- Four answerable queries contribute to summary means. The unsupported query
  remains visible individually with undefined recall/RR, and demonstrates that
  nearest neighbors and fusion do not implement abstention.

## Takeaways and limits

Sparse and dense rankings can provide different signals; fusion must be checked
per query instead of assumed to help. Candidate depth and final result count
answer different questions. Eligibility must be explicit and consistent across
branches; post-filtering can leave fewer results even with exact search.

This is an educational exhaustive implementation, not an inverted-index engine
or production authorization system. The fixed English model and small
assistant-authored fixture do not establish performance on Portuguese, legal
documents or held-out queries. There is no parameter selection, ANN index,
reranker, LLM execution, answer-quality measurement, latency or cost benchmark.
See [Day 80](../80-approximate-nearest-neighbors/) for ANN recall and
[Day 81](../81-rag-architecture/) for the context/generation boundary.
See the implemented [Day 84 reranking study](../84-reranking/) for that separate stage.

## Interactive visual laboratory

The separately requested [visual guide](VISUAL_LAB.md) covers **100 fictional
documents, ten domains and twelve fixed queries**, with six development queries
and six reserved queries. It keeps the original ten-document study and its
historical evidence separate. The laboratory implements all ten groups:
dense PCA geometry, sparse matrices/postings, BM25 mathematics, signal comparison,
weighted fusion, RRF, metadata filtering, starvation models, measured evaluation
and a retrieval pipeline with conceptual downstream model stages.

```powershell
python 06-rag-semantic-search/83-retrieval-strategies/visualization_lab.py --module all --quick
python 06-rag-semantic-search/83-retrieval-strategies/visualization_lab.py --module all
python 06-rag-semantic-search/83-retrieval-strategies/visualization_lab.py --module filtering
```

Each fresh run creates an ignored output directory. Open its `index.html` locally
for functional query, strategy, top-k, candidate-depth, BM25, fusion and metadata
controls, raw/normalized scores, result text and metrics. No server is required.
The [CLI guide](VISUAL_LAB.md#run-locally) documents every group, alternate-model
pins, cache preparation and output policy. The gallery uses actual MiniLM
embeddings; retrieval stays in the original 384D space. PCA may distort geometry.

The full executed configuration used K=5, branch depth 15, k1=1.5 and b=.75.
Development queries selected alpha=.75 and RRF c=10. Across five answerable
reserved queries, mean Recall@5 was .900 for dense, .620 for BM25, .867 for
weighted fusion and .727 for RRF. The unsupported query still produced results.
These are small synthetic diagnostics, not general performance rankings,
answer-quality evidence or author-approved conclusions. See the
[dated visual record](VISUAL_LAB.md#executed-records--december-1-2026).

Six technically inspected previews total 1,013,270 bytes. Their exact source
runs and hashes are recorded in [the preview manifest](assets/preview_manifest.json).
Full galleries, CSVs, model files and alternative exports remain ignored.
Author interpretation review remains pending.

Actual dense scores and fixed document-fit PCA; projection is for inspection:

![Dense retrieval through five stages](assets/01_dense_retrieval.gif)

Analytical BM25 saturation and length normalization; IDF is excluded:

![BM25 saturation and length normalization](assets/03_bm25_foundations.png)

Alpha changes contributions and rank positions in a fixed inspection subset:

![Weighted fusion ranking animation](assets/05_hybrid_ranking_animation.gif)

One-based ranks contribute separately; absent candidates contribute zero:

![Reciprocal rank fusion scoring flow](assets/06_rrf_ranking_flow.gif)

Year ≥ 2024 makes post-filter underfill visible; both outputs enforce eligibility:

![Pre-filter versus post-filter candidate depth](assets/07_pre_vs_post_filtering.gif)

Measured reserved-query metrics; reranking and generation were not executed:

![Measured synthetic retrieval comparison](assets/09_retrieval_evaluation.png)
