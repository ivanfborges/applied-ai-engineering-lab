# Day 80 — Approximate Nearest Neighbors

When can a vector index skip most of a corpus while retaining enough exact
neighbors? This study separates candidate discovery, candidate scoring and
measurement. It extends [Day 79's retrieval architecture](../79-vector-databases/)
with controlled search-effort sweeps on fixed FAISS indexes and an inspectable
NumPy IVF-Flat implementation.

HNSW navigates a hierarchy of proximity graphs. IVF routes a query to selected
inverted lists. ScaNN can combine partitioning, approximate scoring and more
accurate shortlist rescoring. These mechanisms can reduce query work, but their
benefit depends on geometry, implementation and workload. Exact search remains
the reference and can already be sufficient for a small corpus.

## Implemented scope

| File | Purpose |
|---|---|
| [example.py](example.py) | Real CPU FAISS Flat/HNSW/IVF-Flat; fixed-index query sweeps, Recall@10, warm p50/p95, build time, serialized size and actual IVF candidate counts |
| [from_scratch.py](from_scratch.py) | Educational Lloyd clustering, inverted lists, deterministic tie handling, missing-result padding, recall and Pareto helpers |
| [notes.md](notes.md) | Geometry, HNSW/IVF/ScaNN intuition, quantization, indexing decisions, measurement protocol and dated execution evidence |
| [tests/test_ann.py](tests/test_ann.py) | Scalar numerical oracle, partition invariants, shortfalls, dominance, invalid inputs and required FAISS/CLI integration |
| [interview_questions.md](interview_questions.md) | Questions about approximation, evaluation, filtering and index maintenance |
| [references.md](references.md) | Original papers and official implementation guidance |

The analytical scripts cover Flat/HNSW/IVF-Flat; the separately requested visual
lab below adds real IVF-PQ measurements. ScaNN remains conceptual and educational.
The NumPy index exposes partition selection and exact candidate scoring, with
no attempt to replace an optimized search library.

## Run from the repository root

Use Python 3.11+ in an isolated environment. The existing canonical
[`vector-search` extra](../../pyproject.toml) supplies FAISS; no database server,
model download, account or credentials are needed.

```powershell
python -m pip install -e ".[dev,vector-search]"
python 06-rag-semantic-search/80-approximate-nearest-neighbors/from_scratch.py
python 06-rag-semantic-search/80-approximate-nearest-neighbors/example.py --quick
python 06-rag-semantic-search/80-approximate-nearest-neighbors/example.py
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/80-approximate-nearest-neighbors
```

The default experiment uses **synthetic** float32 vectors: 20,000 corpus items,
200 independently sampled queries, 64 dimensions, 32 Gaussian components,
noise standard deviation 0.6 and seed 42. Quick mode uses 4,096 items, 64 queries,
32 dimensions and 32 IVF lists instead of 64. The NumPy demo uses a separate
2,048-item, 40-query, 16-dimensional configuration; its results are not a
FAISS performance comparison.

The FAISS script limits numerical pools to one thread, builds each index once,
then sweeps HNSW `efSearch` and IVF `nprobe`. It writes a new timestamped JSON
record under ignored `outputs/` on every invocation. Records include configuration,
versions, source/data hashes, raw latency samples, exact-search controls and
review status. `--output-dir` can select another destination; keep generated
records in an ignored directory. Historical files are never overwritten.

## Reading the evidence

See the [dated record](notes.md#executed-records) for actual measurements.
Synthetic observations and interpretation candidates are separate; **author
review required** applies to empirical interpretations. Passing tests does not
approve them or establish production behavior.

Recall@10 measures set overlap with exact vector neighbors, using a fixed
denominator even when fewer candidates are found. It does not measure semantic
relevance or answer quality. p50/p95 summarize warm, serial Python search calls;
they exclude embedding, networking, filtering and reranking. Serialized index
size is a storage measurement, not process RAM. Repeated calls share the same
queries and are not independent workload samples.

## Takeaways

- Query effort (`efSearch`, `nprobe`) and build choices (`M`, `efConstruction`,
  `nlist`) have different costs; tune query effort without rebuilding the index.
- IVF-Flat can miss neighbors by skipping lists even though it scores candidates
  exactly. All-list probing removes that approximation when search is uncapped,
  subject to floating-point behavior and ties. PQ can retain ranking error.
- More returned results and more search exploration are distinct controls.
  Shortlist rescoring cannot recover items absent from its input.
- A recall/latency frontier is conditional on data and protocol. Memory, rebuild
  cost, freshness and eligibility remain separate operational constraints.

## Interactive visualization lab

The [visual guide](VISUAL_LAB.md) connects twelve computational questions with
animations, native Plotly sliders, editable offline 3D explorers and measured
FAISS grids. This is a separate visual-phase execution record; the original
analytical observations above are preserved.

| Group | What changes or becomes visible |
|---|---|
| 01 · Embedding geometry | Editable query, exact metric rankings, magnitudes and 3D unit normalization |
| 02 · Exact versus ANN | Actual candidate scans, current top-k, misses and coarse/vector distance counters |
| 03 · Graph construction | Sampled levels, insertion candidates, selected links and expected layer populations |
| 04 · Graph navigation | Computed greedy descent, priority queues, breadth and missed exact neighbors |
| 05 · IVF training | Lloyd assignments, centroid updates, regions and final lists in 2D/genuine 3D |
| 06 · Boundary failures | Actual nprobe-controlled list coverage, candidate work and exhaustive recovery |
| 07 · Product quantization | Learned codes, reconstruction, ADC tables, ranking error and actual/nominal code bytes |
| 08 · ScaNN principles | Numerical candidate pipeline, constant-norm error rotation and directional score error |
| 09 · Dimensionality | Relative distance concentration across Gaussian, unit-sphere and structured mixtures |
| 10 · FAISS benchmark | Recall, warm p50/p95/p99, separate batch QPS, build cost, stored bytes and Pareto sets |
| 11 · RAG simulation | Neighbor overlap versus relevance; filtering, candidate loss and label-oracle reranking |
| 12 · Indexing strategy | Editable theoretical storage and build-time versus query-time choices |

The existing `.[dev,vector-search]` installation also supplies the lab's required
CPU runtime; no new dependencies are added. Generate a smoke, quick or full run:

```powershell
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --smoke
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --all --quick
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --all
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --section hnsw --seed 42
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --section benchmark --n 20000 --dimension 64 --queries 200 --k 10
```

Every run prints a new ignored gallery path. Open its `index.html`; `--show`
opens it automatically after generation. GIF/PNG/HTML exports and CSV/JSON
records stay organized under that run. HTML files embed Plotly and data for
offline viewing. See the guide for all parameter flags, source files,
[numerical checks](tests/test_visual_core.py) and
[temporary export checks](tests/test_visual_exports.py).

The 2026-12-01 full visual execution measured **53 configurations** using 20,000
synthetic 64D corpus vectors, 200 independent queries and $k=10$. HNSW recall
spanned 0.7040–1.0000, IVF-Flat 0.7640–1.0000 and IVF-PQ 0.0675–0.3655.
See [dated results and limitations](VISUAL_LAB.md#dated-execution--2026-12-01)
before interpreting those ranges. They describe this grid and dataset, not a
ranking of algorithms. All-list IVF-PQ still had quantization loss. p99 is a
small, correlated warm-tail estimate; batch QPS and serialized bytes are not
concurrent service throughput or process memory.

The graph is an explicitly simplified HNSW-inspired implementation, with actual
recorded traversal but no production construction heuristic. The numerical
ScaNN-inspired pipeline is not the ScaNN library, which was unavailable and
excluded from empirical comparisons. RAG uses authored labels and an oracle
reranker, without an encoder or LLM. **Author interpretation review required.**

Four technically inspected preview candidates are deliberately unignored;
publication endorsement remains pending. The exact/IVF scan contrasts actual
distance work and omissions:

![Actual exact and IVF candidate scans](assets/02_exact_vs_ann.gif)

The measured trade-off view uses the recorded 53-point FAISS CSV:

![Measured synthetic FAISS recall and warm p95](assets/10_recall_latency_tradeoff.png)

Secondary views: [computed educational graph navigation](assets/04_hnsw_query_navigation.gif)
and [PQ asymmetric-distance lookup sums](assets/07_pq_distance_lookup.gif).
See the [selection record](VISUAL_LAB.md#preview-curation-and-publication) for
sizes, source runs and review boundaries. Other exports remain ignored.

[Module index](../README.md) · [Roadmap](../../ROADMAP.md)
