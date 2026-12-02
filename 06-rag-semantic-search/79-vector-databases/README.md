# Day 79 — Vector Databases

How do vectors become retrievable records under metadata, lifecycle and serving
constraints? A similarity index solves the neighbor-search step. A database adds
record management; a retrieval architecture connects representation, eligibility,
ranking and evidence delivery. These responsibilities matter for document search,
recommendations and RAG even when the underlying index is exact.

This study connects FAISS, pgvector, Pinecone, Weaviate and Vertex AI Vector Search
without claiming a universal product winner. Day 78 covers
[embedding geometry](../78-modern-embeddings/); [Day 80](../80-approximate-nearest-neighbors/)
deepens ANN algorithm tuning. Here, Flat/HNSW/IVFFlat are small local examples that make
the architecture's contracts testable.

## Implemented scope

- Exact squared-L2 search and educational IVF routing with deterministic tie
  handling, original row IDs, candidate counts and explicit missing-result slots.
  Centroid fitting delegates to scikit-learn KMeans.
- Real CPU FAISS Flat, HNSW and IVFFlat on **synthetic normalized Gaussian vectors**.
  Exact FAISS results are checked against NumPy; exhaustive IVFFlat is checked
  against Flat. This analytical example uses no text encoder or document relevance dataset.
- A constructed metadata-filter control: global top-3 followed by filtering can
  return nothing while two eligible neighbors exist. This is a retrieval coverage
  example, not an implementation of authentication or authorization.
- Architecture notes and pgvector SQL for reading, **not executed** database or
  cloud integrations. No service accounts, servers or paid resources are needed.

## Run from the repository root

Use Python 3.11+ in an isolated environment. Dependencies are declared centrally:

```sh
python -m pip install -e ".[dev,vector-search]"
python 06-rag-semantic-search/79-vector-databases/from_scratch.py
python 06-rag-semantic-search/79-vector-databases/example.py
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/79-vector-databases
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

The example uses seed 79, 4,096 vectors, 32 dimensions, 64 independent queries,
top-10 and one numerical thread. It writes a uniquely dated JSON record under
ignored `outputs/`, including versions, configuration, hypothesis, measured
results and an interpretation candidate. Repeated search calls produce descriptive
local p50/p95 timings; they exclude ingestion, model inference, network and
concurrency. Analytical JSON records remain ignored; visual previews are listed below.

## Read the implementation and evidence

| File | Purpose |
|---|---|
| [notes.md](notes.md) | Contracts, formulas, product trade-offs, SQL, architecture and dated execution evidence |
| [from_scratch.py](from_scratch.py) | Educational exhaustive search, IVF lists, overlap metric and filtering control |
| [example.py](example.py) | Required FAISS integration and append-only synthetic run records |
| [tests/test_retrieval.py](tests/test_retrieval.py) | Independent sklearn oracle, ties, padding, invalid inputs, full-probe invariants and real FAISS persistence |
| [interview_questions.md](interview_questions.md) | Senior questions about eligibility, index choice and lifecycle |
| [references.md](references.md) | Primary documentation and dataset/dependency provenance |

## Separate visual laboratory

The [visual guide](VISUAL_LAB.md) covers thirteen CPU-only groups: geometric
exploration, metric identities, exact search, HNSW-inspired traces, IVF, PQ,
matched search-work comparisons, real FAISS sweeps, dimensionality, eligibility,
RRF, retrieval architecture and theoretical storage. It separates simulations,
authored dense coordinates, theoretical bytes and actual measurements.

```sh
python 06-rag-semantic-search/79-vector-databases/visualizations.py --all --quick
python 06-rag-semantic-search/79-vector-databases/visualizations.py --interactive
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only hnsw
```

Open the generated run's `index.html`. HTML controls work offline with no Python
server. The default command without flags creates only the metrics demonstration;
extended benchmarks require `--extended`. Implementation lives in
[visualizations.py](visualizations.py), [visual_core.py](visual_core.py),
[visual_render.py](visual_render.py), [visual_html.py](visual_html.py),
[visual_controls.js](visual_controls.js) and [experiments.py](experiments.py).
The [numerical](tests/test_visual_core.py) and
[export/integration](tests/test_visual_exports.py) tests use temporary destinations.

![IVF probing and a constructed adjacent-partition miss](assets/05_ivf_query_search.gif)

Four inspected preview candidates total 1,228,363 bytes after the December 1
three-panel filtering refinement. Complementary views:
[PQ training and reconstruction](assets/06_product_quantization.gif),
[measured FAISS Pareto frontiers](assets/08_faiss_pareto_frontier.png), and
[metadata-filter shortfall](assets/10_metadata_filtering.gif).
The complete HTML/GIF/CSV galleries stay ignored. Selection is technical curation;
the interpretations remain **author review required**. See the guide for the
dated 88-configuration synthetic benchmark and its limitations.

## What the result can establish

Exhaustive probing checks search coverage within the chosen geometry. Agreement
with exact neighbors is **ANN neighbor recall**, not semantic relevance or answer
correctness. Filtering must use an eligible exact baseline; a short result should
remain visible rather than disappearing from the denominator. Similarity scores
are not probabilities of truth.

The educational index owns copied vectors but provides no CRUD, database
transactions, access policies or distributed serving. FAISS persistence tests
cover a local index round-trip, not coordinated metadata recovery. Product
comparisons are architectural considerations, not measured service comparisons.
**Author review required** for interpretation candidates in the dated record.
