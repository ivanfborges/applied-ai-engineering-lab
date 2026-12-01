# Vector records, indexes and retrieval contracts

## The record is more than the vector

An index row ID identifies a position in a search structure. An application needs
a stable chunk ID, document/version ID, source reference, tenant and access
metadata, embedding model revision and preprocessing contract. Keep the mapping
between these identities explicit. A successful FAISS file round-trip says
nothing about whether a separate metadata store restored the matching version.

Useful ingestion steps are: extract text, chunk with provenance, embed under a
versioned contract, upsert idempotently, and mark the document version searchable
only when its required records are ready. Reprocessing must replace or retire
obsolete chunks. Deletion must propagate to source storage, indexes, caches and
derived records under the application's retention rules. These are architecture
considerations; this study implements a static in-memory fixture only.

At query time: authenticate, derive eligibility from trusted application state,
embed with a compatible encoder, retrieve candidates, enforce access constraints,
optionally fuse lexical results and rerank, then assemble cited evidence within a
budget. Permission checks must occur before sensitive content reaches a reranker,
model, log or cache consumer. Eligibility cannot be delegated to an LLM prompt.
An approximate candidate search can miss records even when the access checks are
correct. Coverage and access enforcement need separate evidence.

## Geometry and exact ground truth

For query $q$ and stored vectors $x_i$, a similarity search maximizes $s(q,x_i)$;
a distance search minimizes $D(q,x_i)$. Cosine requires nonzero vectors:

$$
s_{\cos}(q,x)=\frac{q^\top x}{\lVert q\rVert_2\lVert x\rVert_2}.
$$

With both operands normalized,

$$
\lVert q-x\rVert_2^2=2-2q^\top x=2-2s_{\cos}(q,x).
$$

Therefore ascending squared L2 and descending inner product give the same ranking
under unit norms, apart from ties and rounding. FAISS `IndexFlatIP` returns larger
scores first; `IndexFlatL2` returns **squared** distances, smaller first. See the
[FAISS metric contract](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances).
The example normalizes in float64 and casts to contiguous float32 for FAISS;
norms after casting are approximate. Tests compare scores with tolerances and
check exact IDs on an untied seeded fixture. They do not promise portable bitwise
identity across all CPU/library builds.

The NumPy reference uses direct differences, full sorting and row-ID tie breaks.
Its distance work is $O(QNd)$; the temporary difference array uses $O(QNd)$ memory,
and full per-query sorting adds $O(QN\log N)$. This readable baseline is suitable
for small examples, not a streaming or production replacement. FAISS may break
equal-score ties differently. A benchmark with tied boundaries needs a documented
tie-aware ground truth policy rather than asserting arbitrary ID agreement.

## What the index changes

| Family | Mechanism | Operational question |
|---|---|---|
| Flat | Scan stored vectors | Can exact search already satisfy the workload? |
| HNSW | Traverse a proximity graph | Does search breadth meet recall goals within graph memory/build limits? |
| IVFFlat | Train centroids, then scan selected lists | Are training data representative and lists balanced enough? |
| IVF-PQ | Probe lists and approximate distances using subvector codes | Does compression preserve enough candidates, and are originals available for reranking? |

FAISS offers these families; a Flat index needs no training, while IVF needs
centroid training and PQ additionally needs codebooks. HNSW's `M` controls graph
connectivity, `efConstruction` construction search breadth, and `efSearch` query
search breadth. IVF's `nlist` fixes the partition count and `nprobe` selects how
many partitions to scan. See [FAISS indexes](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes).
These names describe controls, not guaranteed complexity or latency. Do not claim
universal logarithmic HNSW queries, fixed scale thresholds or an algorithm winner.

For balanced IVF lists, a flat centroid scan plus candidate comparisons has
illustrative work $O(Cd+(P/C)Nd)$ per query for $C$ lists and $P$ probes. Imbalance,
filtering and selection costs change actual work. Candidate fraction is not
neighbor recall. `SimpleIVF` exposes scanned counts but does not time them.
It reuses sklearn centroid fitting rather than reimplementing KMeans from
[Day 36](../../02-unsupervised-recommender-systems/36-k-means-clustering/).
The routing, inverted lists and candidate ranking are explicit Python/NumPy.

Full probing recovers exhaustive search for **IVFFlat**, provided all eligible
vectors are visited without a scan cap. Full probing of IVF-PQ still uses
quantized distances and is not generally exact. The example's sklearn IVF uses
ordinary L2 KMeans; FAISS inner-product IVF uses its own clustering configuration.
Different partial-probe recalls do not identify a bug or establish comparative
algorithm quality. Each is checked against the matching exact baseline.

Raw float32 payload storage is $4Nd$ bytes. One million 768-dimensional vectors
occupy 3.072 GB (decimal), before IDs, metadata, graph edges, replicas and allocator
overhead. With $m$ PQ subvectors and $b_c$ bits per codeword ID, code payload is
$mb_c/8$ bytes per vector, excluding codebooks and other index data. These are
arithmetic illustrations, **not measured memory results**. No PQ index is executed.

## Filtering changes the evaluation population

Let $F(q)$ be the eligible document set, $E_k^F(q)$ its exact nearest neighbors,
and $A_k^F(q)$ the returned eligible candidates. Use

$$
\operatorname{NeighborRecall@k}(q)=
\frac{|A_k^F(q)\cap E_k^F(q)|}{|E_k^F(q)|}.
$$

The denominator is $\min(k,|F(q)|)$ when eligibility is nonempty. Empty exact
populations have undefined recall here; report empty-result behavior separately.
Average per-query recall explicitly. Never count the library's `-1` sentinel as
an ID, silently discard queries with short results, or use the number returned
as the recall denominator. The helper rejects duplicate valid IDs.

The constructed control has scalar positions 0–5, represented as two-dimensional
vectors with second coordinate zero, and a query at zero. Only IDs 4 and 5 are
eligible. Global top-3 yields IDs 0, 1 and 2; filtering leaves no candidates.
Eligible exact top-2 yields IDs 4 and 5. This failure requires no ANN approximation.
Overfetching may help, but a fixed budget cannot guarantee enough eligible
results under arbitrary selectivity. Options include eligible exact search,
partitioning, integrated filtering or bounded iterative expansion with explicit
shortfall handling. Evaluate the real engine's semantics.

This metric measures agreement with vector geometry. Semantic recall needs human
relevance judgments; RAG answer correctness needs another evaluation layer. A
perfect neighbor score can coexist with irrelevant or stale evidence.

## Database choices are workload hypotheses

| Technology | Responsibility and possible fit | What still needs validation |
|---|---|---|
| FAISS | CPU/GPU similarity library with index-level control for local or custom services | Metadata consistency, access control, durability, updates and serving are surrounding work |
| pgvector | PostgreSQL extension combining vector search with SQL and relational records | Query plans, filtered recall, transactions under mixed load and operational capacity |
| Pinecone | Managed retrieval with record IDs, vector values and metadata | Namespace/access design, freshness, network latency and workload cost |
| Weaviate | Database with vector and BM25 hybrid retrieval | Collection/filter design, fusion behavior and deployment operations |
| Vertex AI Vector Search | Managed Google Cloud vector search with index/endpoint resources and ScaNN | Deployment, IAM, update semantics, filters and cost under representative traffic |

The table describes options, not service-level guarantees. Product-specific
sources: [pgvector](https://github.com/pgvector/pgvector),
[Pinecone records](https://docs.pinecone.io/guides/indexes/data-modeling),
[Weaviate hybrid retrieval](https://docs.weaviate.io/weaviate/concepts/search/hybrid-search),
and [Google Cloud Vector Search](https://docs.cloud.google.com/gemini-enterprise-agent-platform/build/vector-search/overview).
The roadmap's Vertex AI name is retained; its documentation now redirects to
Gemini Enterprise Agent Platform. Do not conflate the index/endpoint resource
model discussed here with other Google retrieval products.

Choose a candidate using corpus/chunk counts, dimensionality, filter selectivity,
update/delete requirements, existing database operations, residency, throughput,
tail latency and recovery requirements. Evaluate with representative queries and
separate development/final evaluation sets. This study has no production sizing
or financial recommendation and executes none of these services.

### pgvector reading example — not executed

This SQL illustrates an isolated scratch schema, cosine distance without requiring
pre-normalization, a tenant predicate and matching operator class. It is not a migration
or an instruction to run against an existing application database.

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE day79_chunks (
    chunk_id text PRIMARY KEY,
    tenant_id text NOT NULL,
    document_version text NOT NULL,
    content text NOT NULL,
    embedding vector(3) NOT NULL
);
CREATE INDEX day79_chunks_tenant ON day79_chunks (tenant_id);
CREATE INDEX day79_chunks_cosine ON day79_chunks
    USING hnsw (embedding vector_cosine_ops);

-- Bind these parameters through the database driver; derive tenant from
-- trusted application state. $1 is tenant_id; $2 is the query vector.
SELECT chunk_id, document_version, content,
       1 - (embedding <=> $2::vector) AS cosine_similarity
FROM day79_chunks
WHERE tenant_id = $1
ORDER BY embedding <=> $2::vector
LIMIT 5;
```

`<=>` is cosine distance; ascending distance permits nearest-neighbor ordering.
The predicate expresses eligibility but alone does not implement an access policy.
Design role privileges and, where appropriate, row-level security separately.
Do not assume SQL syntax means pre-filtered ANN traversal: pgvector documents
post-scan filtering for approximate indexes. Its iterative scans, introduced in
0.8.0, can expand the search subject to configured limits. Validate the actual
version and query plan. See [pgvector filtering and scans](https://github.com/pgvector/pgvector#iterative-index-scans).
There is no PostgreSQL installation, SQL execution or database test in this study.

## Retrieval beyond the database

Dense and lexical retrieval can supply complementary candidates. RRF combines
rank positions rather than incompatible raw score scales:

$$
\operatorname{RRF}(x)=\sum_{j:x\in L_j}\frac{1}{c+r_j(x)},\qquad c>0.
$$

Use one-based ranks, a documented missing-item policy and explicit candidate
budgets. A fusion score is not calibrated relevance. Hybrid search and reranking
are conceptual extensions here, not executed experiments. An evidence pipeline
also needs deduplication, provenance, context budgeting and abstention when
support is insufficient. Exact case identifiers or arithmetic aggregations may
require lexical lookup or SQL rather than semantic similarity.

Embedding migrations need versioned encoder/preprocessing/metric contracts.
Equal dimensions do not imply compatible embedding spaces. Build a separate
version, evaluate on representative queries, synchronize metadata, and design a
reversible traffic transition. Preserve the old index for a defined rollback
window rather than mixing incompatible vectors into one collection.

## Suggested experiments — not executed

- Vary HNSW `efSearch` on held-out queries; collect neighbor recall, build cost,
  memory and concurrent tail latency under fixed hardware.
- Compare random and clustered geometry with fixed index budgets; report the
  actual partition imbalance and candidate work, not a presumed speedup.
- Sweep tenant selectivity against the same eligible exact baseline; distinguish
  policy correctness, returned count and neighbor recall.
- Run pgvector query plans and controlled update/delete recovery; then evaluate
  managed alternatives with matching data and access requirements.
- Use a separately curated document/query relevance set to evaluate semantic
  quality. Do not promote the synthetic index recall to evidence of relevance.

The local fixed-configuration run below is separate from these proposals.

## Dated execution record

### 2026-11-30 — local synthetic index and filtering controls

**Hypothesis:** full IVFFlat probing recovers exhaustive neighbors on the same
untied fixture; a bounded global top-k can underfill after eligibility filtering.
This hypothesis concerns index/selection behavior, not semantic relevance.

**Executed configuration:** `example.py`, completed at 23:43:05 UTC (20:43:05
America/Sao_Paulo). Seed 79; 4,096 independent Gaussian document vectors and
64 independently generated query vectors, each 32-dimensional and normalized
before float32 casting; $k=10$. Flat/HNSW/IVFFlat use inner product. HNSW uses
`M=16`, `efConstruction=80`, `efSearch=32`; IVF uses 32 lists, clustering seed 79
and 20 training iterations. Educational IVF uses sklearn L2 KMeans with seed 79,
`n_init=1`, `max_iter=100`, then explicit squared-L2 candidate ranking.

Environment: Windows 10 build 19045, x64, Intel64 Family 6 Model 158 Stepping 9;
Python 3.11.14, NumPy 2.4.6, scikit-learn 1.9.1, faiss-cpu 1.16.0,
threadpoolctl 3.8.0. FAISS/OpenMP and supported numerical pools were limited to
one thread. Versions describe this execution, not a lockfile.

For each FAISS configuration, eight single-query calls warmed the index; three
serial passes over 64 queries produced 192 timed calls. Timing encloses the Python
`search` call and its returned arrays, excluding index build, embedding, metadata,
network and application logic. Configurations ran in fixed order on one machine;
repeated queries, warm caches, scheduler noise and no concurrency limit inference
from p95. No confidence interval, cold-start result or throughput test is claimed.

| Search configuration | Mean neighbor Recall@10 | p50 ms | p95 ms |
|---|---:|---:|---:|
| FAISS Flat IP | 1.000000 | 0.031900 | 0.034900 |
| FAISS HNSW, efSearch 32 | 0.943750 | 0.034650 | 0.071745 |
| FAISS IVFFlat, nprobe 4 | 0.512500 | 0.012300 | 0.013825 |
| FAISS IVFFlat, nprobe 32 | 1.000000 | 0.039400 | 0.082130 |

These are descriptive local measurements, not service benchmarks. Flat IDs also
matched NumPy exhaustive squared-L2 IDs on this fixture. Educational IVF had
Recall@10 0.540625 with four probes and mean 518.8125 scanned vectors per query;
32 probes scanned all 4,096 vectors and recovered Recall@10 1.0. Its timings were
not collected. The differing centroid training prevents partial-probe parity
claims between the educational and FAISS implementations.

The six-row filtering control returned eligible exact IDs `[4, 5]`, global top-3
`[0, 1, 2]`, and an empty post-filtered result (two `-1` slots): eligible neighbor
recall 0.0. Separately, `from_scratch.py` ran seed 79 with 512 raw Gaussian vectors,
16 dimensions, 12 queries, $k=5$ and eight lists. Full eight-list probing scanned
512 vectors per query and matched exact distances and IDs, with recall 1.0.
This standalone smoke used the same local package environment and one thread;
it did not measure latency.

The original detailed JSON record remains ignored at
`outputs/run-20261130T234319897337Z.json`; it is not a public download link.
New runs create separate timestamped files. No historical record or preview was
overwritten, and no output was selected for versioning.

**Interpretation candidate — author review required:** complete IVFFlat coverage
recovered the exact neighbors in this bounded fixture, and the eligibility
counterexample demonstrates why post-filtered result count needs explicit
handling. The numbers do not establish an index winner, production latency,
semantic relevance, cloud-service behavior or a validated access policy.

**Local verification on the same date:** both public scripts completed. The
isolated runner command `python scripts/validate_repo.py tests --scope
06-rag-semantic-search/79-vector-databases` passed 35 tests without skips or
warnings, including real FAISS score/ID checks and a temporary persistence
round-trip. Repository syntax parsed 590 public Python files; internal links
checked 2,224 targets across 359 files. Dependency compatibility used
`uv --no-cache --offline pip check --python
.local/environments/n09-full-2026-11-13/Scripts/python.exe` (103 compatible
installed packages); `git diff --check` passed. Commands used the project's
stable Python 3.11.14. This is focused local verification, not a full curriculum
rerun, remote CI, PostgreSQL execution, browser/GitHub math rendering or managed
service validation.

### Separate visual phase — November 30, 2026 (local date)

The subsequent [visual laboratory](VISUAL_LAB.md) adds educational traces, PQ,
filter and rank-fusion controls, theoretical storage, and a new 88-configuration
FAISS sweep using independent training/database/query samples. Its population,
top-k, training settings and timing protocol differ from the analytical run above.
Do not merge these measurements or replace the earlier record. The guide records
the new runs, preview sources, local browser validation and pending interpretation
candidates separately.
