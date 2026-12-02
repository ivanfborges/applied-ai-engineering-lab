# Approximate neighbors: mechanisms, budgets and evidence

## Geometry and accuracy contracts

For a corpus $X=\{x_0,\ldots,x_{N-1}\}$ and query $q$, exact search returns the
$k$ smallest values of $D(q,x_i)=\|q-x_i\|_2^2$. Squared L2 preserves Euclidean
rank order without a square root. Inner product maximizes $q^\top x$ instead.
For nonzero unit-normalized vectors,

$$
\|q-x\|_2^2 = 2-2q^\top x = 2-2\cos(q,x).
$$

This exact-ranking identity does not imply identical approximate paths or
identical quantizer training across implementations. The FAISS experiment uses
unnormalized squared L2 throughout. Mixing cosine ground truth with raw L2
retrieval would answer a different question.

Let $E_k(q)$ be the exact neighbor IDs and $A_k(q)$ the approximate IDs:

$$
R_k(q)=\frac{|E_k(q)\cap A_k(q)|}{k},\qquad
\overline R_k=\frac{1}{Q}\sum_{j=1}^{Q}R_k(q_j).
$$

Order within the recovered set does not affect this metric. Missing slots count
as misses; `-1` is never a document ID. The helper rejects duplicate valid IDs,
shape mismatches and incomplete reference sets. Exact distance ties need a
declared policy: NumPy breaks them by original row ID, whereas FAISS may return
another equally valid tie ordering. Exact ID-agreement controls in this study
use continuous random data; they are not a universal tie-aware evaluator.

ANN recall measures preservation of a vector ranking. Human relevance requires
judgments, and downstream answer quality requires another evaluation. Perfect
neighbor recall cannot repair unsuitable representations or chunking.

## HNSW: navigation instead of exhaustive scoring

HNSW stores nested proximity graphs. Every vector occurs at the base layer;
randomly selected subsets populate increasingly sparse upper layers. Queries
navigate greedily through upper layers and explore multiple candidates near
the base. Neighbor-selection heuristics preserve navigability rather than
merely connecting every node to its nearest $M$ points.

For $U\sim\operatorname{Uniform}(0,1)$, a common conceptual level sampler is
$L=\lfloor-m_L\log U\rfloor$. Thus

$$
P(L\geq\ell)=e^{-\ell/m_L},\qquad
\mathbb E[N_\ell]=Ne^{-\ell/m_L}.
$$

With $m_L=1/\log M$, expected level population becomes $N/M^\ell$.
This describes hierarchy sparsity, not a worst-case bound on total search.
Empirical scaling depends on graph construction, data and search breadth.
[Original HNSW paper](https://arxiv.org/abs/1603.09320).

`M` influences connectivity and storage, and `efConstruction` controls build
exploration. Changing those requires rebuilding for a controlled comparison.
`efSearch` changes query exploration on the same graph; it is not the number
of returned neighbors. Here $k=10$ remains fixed and all tested search breadths
are at least $k$. The FAISS implementation and supported operations matter:
for example, its documented HNSW index does not support vector removal.
[FAISS index documentation](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes).

## IVF-Flat: restrict candidates, retain full-vector scores

The coarse quantizer learns centroids $c_1,\ldots,c_C$ by approximately minimizing

$$
\sum_{i=0}^{N-1}\min_{1\leq j\leq C}\|x_i-c_j\|_2^2.
$$

Each item is assigned to one inverted list. A query selects the $p$ nearest
centroids and scores only their assigned vectors. A true neighbor across a
partition boundary can be missed even with exact candidate scoring.

With balanced lists, an approximate candidate count is $Np/C$, and exhaustive
coarse scoring plus candidate scoring costs roughly

$$
O\!\left(d\left(C+\frac{Np}{C}\right)\right).
$$

These are analytical workload estimates. Imbalanced lists can change both mean
and tail work. More centroids add routing/training costs; `nlist` is not a
free speed multiplier. The FAISS records count the actual sizes of selected
lists outside the timed section. Those counts exclude centroid scoring and
are not reported as HNSW traversal counts.

All-list IVF-Flat probing recovers exhaustive scoring when there is no candidate
cap. It still pays routing overhead. The executable checks agreement with Flat;
it does not assume all-list IVF is faster.
[FAISS FAQ](https://github.com/facebookresearch/faiss/wiki/FAQ#what-does-it-mean-when-a-search-returns--1-ids).

The NumPy implementation uses random corpus rows as initial centroids and a
bounded Lloyd loop. Empty clusters retain their previous centroid, so lists may
remain empty. Final assignments are recomputed after the last update. Short
candidate sets return `-1`/infinity padding. Dense arrays, full sorting and
Python loops keep the mechanism readable but make it unsuitable as a library
replacement. Its float64 scoring and independently learned partitions are not
expected to match FAISS's partial-probe output. Squared distances outside finite
float64 range raise `ValueError`, rather than becoming infinity ties and a
plausible but incorrect ranking. This is distinct from intentional infinity
padding for missing candidates. Large representable distances retain raw L2
semantics; the implementation does not silently normalize vectors.

## Quantization and ScaNN

PQ divides vectors into subvectors and stores learned codebook IDs. With $m$
subquantizers and $b$ bits per code, nominal code storage is
$\lceil mb/8\rceil$ bytes per vector. This excludes IDs, codebooks, centroids,
graph structure, replicas and original vectors optionally retained for rescoring.
IVF-PQ has both partition omissions and approximate-score error; probing all
lists removes only the former.

ScaNN exposes optional partitioning, scoring and optional rescoring. Its controls
include leaves to search and shortlist size; not every configuration enables
every stage. Increasing the rescoring shortlist cannot recover items removed
before that stage. This is numerical rescoring, distinct from a semantic
cross-encoder reranker.
[ScaNN algorithms and configuration](https://github.com/google-research/google-research/blob/master/scann/docs/algorithms.md).

For reconstructed vector $\hat x$ and residual $e=x-\hat x$, inner-product
score error is

$$
q^\top x-q^\top\hat x=q^\top e,\qquad
|q^\top e|\leq\|q\|_2\|e\|_2.
$$

Equal reconstruction norms can cause different score errors depending on query
direction. Under assumptions emphasizing high inner products, anisotropic
quantization weights residual components parallel to the database vector more
strongly than orthogonal components. That decomposition is relative to $x$;
it must not be confused with the single-query projection in $q^\top e$.
[Guo et al., anisotropic vector quantization](https://arxiv.org/abs/1908.10396).
The analytical baseline implements neither the ScaNN trainer nor PQ compression.
The separate [visual laboratory](VISUAL_LAB.md) implements educational PQ/ADC
and executes FAISS IVF-PQ experiments. Those records do not establish actual
ScaNN performance or retroactively extend the analytical experiment below.

## Selecting an operating point and an indexing strategy

One possible constrained decision is

$$
\min_\theta L_{95}(\theta)
\quad\text{subject to}\quad
\overline R_k(\theta)\geq R_{\min},\quad B(\theta)\leq B_{\max}.
$$

A point dominates another on recall/latency if recall is at least as high and
latency at most as low, with one strict improvement. The code computes this
two-objective frontier only; serialized size and build time are recorded
separately. Timing noise can change frontier membership. No application recall
target, resource budget or automatic winning configuration is invented here.

| Workload question | Consequence to investigate |
|---|---|
| Does exact search already meet the budget? | Keep the Flat baseline; indexing can add avoidable build and maintenance cost |
| Are graph memory and insert costs acceptable? | Evaluate HNSW with a fixed graph, then separately test construction choices |
| Is partition routing selective enough? | Compare actual IVF list populations and coverage, including difficult boundary queries |
| Is storage or bandwidth limiting? | Evaluate compression with its ranking loss and any raw-vector rescoring cost |
| Are filters highly selective? | Establish exact ground truth over the eligible corpus; consider exact search on a small eligible subset |
| Does the embedding distribution change? | Monitor recall/freshness, version embeddings and quantizers, and rehearse rebuild/cutover |
| Must the corpus be sharded? | Merge sufficient candidates across shards and measure global recall and tail latency |

Post-filtering a small ANN result may leave fewer than $k$ eligible items even
when the eligible corpus has many neighbors. Over-retrieval helps coverage but
does not guarantee it or replace access enforcement. Algorithm choice also
does not supply durability, transactions, replication or authorization; those
belong to the serving system. Versioned rebuilds need capacity for old and new
indexes and a rollback path. These are design considerations, not exercised
infrastructure in this study.

## Measurement protocol

Both query and corpus samples use the same synthetic mixture distribution but
independent noise and component draws. Queries are not sampled from stored
rows. Training an IVF quantizer on the corpus is normal here; evaluation queries
are excluded from quantizer training. The sweeps are descriptive: they do not
select a configuration and then claim held-out generalization. A real tuning
study needs separate development/final queries and relevance labels where needed.

Each FAISS family is constructed once. Build time covers object creation,
training where applicable and adding vectors; serialization is outside that
timer. HNSW insertion and IVF training are seeded explicitly. IVF trains on the
entire corpus for 25 iterations, one restart. Numerical pools are limited to
one thread and restored afterward. Reproducible inputs do not imply identical
timings, bitwise graph construction or tie ordering across platforms/releases.

Ground truth uses singleton Flat searches outside timing. Every configuration
warms up with up to 16 singleton searches and makes three passes over all query
rows. A seeded permutation of configurations and seeded query order reduce
fixed-order bias. Only the Python `index.search` call is timed; recall checks,
list counts and serialization are outside it. Timings still include wrapper,
allocation and scheduler effects. p50/p95 pool all $3Q$ calls; repeats on the
same $Q$ queries are not independent samples or uncertainty intervals.

Raw samples, source/data hashes, versions, CPU description and control outcomes
are saved in new ignored JSON files. Serialized bytes reflect FAISS's stored
representation, not peak build memory or resident process size. Warm cache,
one seed, one index build and one configuration order cannot establish a stable
cross-platform ranking. No p99, concurrent throughput, cold-cache, service,
filtering, drift or downstream RAG experiment is claimed.

## Executed records

### 2026-12-01 — FAISS search-effort sweep

**Hypothesis:** increasing query exploration on fixed HNSW/IVF indexes recovers
more exact neighbors at a query-cost increase. This is a descriptive sweep,
not final evaluation of a tuned production configuration.

**Configuration:** 20,000 synthetic corpus vectors, 200 independently sampled
queries, 64 dimensions, 32 Gaussian components, noise standard deviation 0.6,
seed 42, unnormalized float32 squared L2 and $k=10$. HNSW: $M=16$,
`efConstruction=100`, generator seed 42. IVF: 64 lists, corpus-only training,
25 iterations, one restart, seed 42 and no training subsampling. Three passes
give 600 timed singleton calls per configuration, after 16 warm-ups. Numerical
pools use one thread. Each family is built once and reused across its sweep.

**Environment:** Windows 10 build 19045, AMD64; CPU identifier reported by Python:
`Intel64 Family 6 Model 158 Stepping 9, GenuineIntel`. Python 3.11.14,
NumPy 2.4.6, faiss-cpu 1.16.0 and threadpoolctl 3.8.0. FAISS returned an empty
compile-options string, so no SIMD backend is inferred. Power state, affinity
and background host load were not controlled.
The local Windows registry separately identifies the CPU as
`Intel(R) Core(TM) i7-7700HQ CPU @ 2.80GHz`; this supplements the run's Python
identifier without changing its saved metadata.

The AI assistant ran from the repository root:

```powershell
& .local/environments/n09-full-2026-11-13/Scripts/python.exe 06-rag-semantic-search/80-approximate-nearest-neighbors/example.py
```

The local record is `outputs/run-20261201T091449037261Z.json` (09:14 UTC,
06:14 America/Sao_Paulo). It remains ignored and is not a public asset link.
Source SHA-256 values recorded with the run:

```text
example.py      c9cc178e7b04e46479e3f34c0b663b7a8e05ac3c152609df2264f7ee5b4b1861
from_scratch.py b191a52c5db4d0db23eb54a895622926eb421d37538bfec782ab78db499f86ac
```

**Observed results:** p50/p95 are pooled warm call latency in milliseconds,
rounded to four decimals. Candidate counts are averaged across the 200 query
rows, not multiplied by the timing repeats. A dash means not instrumented.

| Index | Query effort | Recall@10 | p50 ms | p95 ms | Mean IVF candidates |
|---|---:|---:|---:|---:|---:|
| Flat | exhaustive | 1.0000 | 0.2974 | 0.3663 | — |
| HNSW | efSearch 16 | 0.8955 | 0.0301 | 0.0433 | — |
| HNSW | efSearch 32 | 0.9755 | 0.0420 | 0.0663 | — |
| HNSW | efSearch 64 | 0.9975 | 0.0663 | 0.0950 | — |
| HNSW | efSearch 128 | 1.0000 | 0.1115 | 0.1752 | — |
| HNSW | efSearch 256 | 1.0000 | 0.2174 | 0.3091 | — |
| IVF-Flat | nprobe 1 | 0.7640 | 0.0167 | 0.0214 | 442.925 |
| IVF-Flat | nprobe 2 | 0.9345 | 0.0209 | 0.0459 | 787.585 |
| IVF-Flat | nprobe 4 | 0.9980 | 0.0326 | 0.0633 | 1493.880 |
| IVF-Flat | nprobe 8 | 1.0000 | 0.0467 | 0.0633 | 2766.060 |
| IVF-Flat | nprobe 16 | 1.0000 | 0.0781 | 0.1056 | 5229.185 |
| IVF-Flat | nprobe 32 | 1.0000 | 0.1446 | 0.2488 | 9971.835 |
| IVF-Flat | nprobe 64 | 1.0000 | 0.2803 | 0.4495 | 20000.000 |

| Index | One build, seconds | Serialized bytes |
|---|---:|---:|
| Flat | 0.001243 | 5,120,045 |
| HNSW | 1.249177 | 8,002,362 |
| IVF-Flat | 0.174675 | 5,297,035 |

Both exact controls passed with Recall@10 = 1.0; every configuration returned
ten valid distinct IDs per query with no missing slots. Full-list IVF scored
20,000 candidates per query. Serialized size is repeated per family in the raw
records but is a single index representation, not a cost incurred per query.

**Interpretation candidates — author review required:** broader exploration
increased neighbor recall in this run. IVF reached 1.0 at eight probes on these
queries; all-list probing retained 1.0 while increasing work. HNSW reached 1.0
at `efSearch=128` and stored more bytes than Flat. These observations motivate
checking exploration, build and storage budgets together. They do not establish
a preferred algorithm for real embeddings. IVF p95 at four/eight probes differs
by only about five nanoseconds in the raw record; frontier membership at this
scale is sensitive to timer and scheduler noise, not a robust performance claim.

**Limitations:** one corpus/query seed, one graph/quantizer construction and one
timing session; repeated queries, easy shared-mixture structure, no uncertainty
intervals, no relevance judgments, concurrency, cold-cache, process-memory or
service experiment. No author conclusion or production capacity is inferred.

### 2026-12-01 — Educational NumPy partition coverage

**Hypothesis:** inspecting more lists increases candidate coverage, with exact
agreement when every list is searched. **Configuration:** separate synthetic
sample, seed 42, 2,048 corpus vectors, 40 queries, 16 dimensions, 32 mixture
components, noise 0.6; 16 lists, at most 25 Lloyd iterations, float64 scoring,
$k=10$, fixed centroid and original-ID tie rules. Same Python/NumPy environment.

```powershell
& .local/environments/n09-full-2026-11-13/Scripts/python.exe 06-rag-semantic-search/80-approximate-nearest-neighbors/from_scratch.py
```

| nprobe | Recall@10 | Mean candidates |
|---:|---:|---:|
| 1 | 0.9225 | 151.700 |
| 2 | 0.9550 | 304.775 |
| 4 | 0.9950 | 586.100 |
| 8 | 1.0000 | 1124.775 |
| 16 | 1.0000 | 2048.000 |

**Interpretation candidate — author review required:** partial probing recovered
all exact neighbors on this query set before visiting every list; that does not
guarantee exactness for new queries. **Limitation:** this smaller, separately
partitioned dataset and float64 educational implementation are not comparable
to the FAISS timing table. No timing experiment was performed for NumPy.

The integration suite also exercises quick-mode FAISS on temporary output paths
and verifies its controls and record structure. Those smoke executions are
separate configurations, not additional timing sessions for the table above.

## Suggested extensions — not executed

This list records the analytical handoff. The later visual phase executed a
separate IVF-PQ grid and HNSW M/efConstruction and IVF nlist sweeps; see the
[visual guide](VISUAL_LAB.md) for dated evidence. Repeated construction seeds
and sessions, ANN scale/distribution-shift sweeps and actual ScaNN remain
unexecuted. The separate geometric dimensionality demonstration is not an ANN
index benchmark across dimensions. The original analytical observations are unchanged.

- Repeat construction seeds and timing sessions; report variability before
  choosing a recall/latency operating point on separate final queries.
- Rebuild HNSW across `M` and `efConstruction`; vary IVF `nlist` while measuring
  training, list imbalance and candidate work.
- Vary dimension, corpus scale and query distribution, including outliers and
  filtered queries with eligible-only exact ground truth.
- Add IVF-PQ and a compatible ScaNN environment; compare metric-consistent
  ground truth, compression, shortlist sizes and any raw-vector retention.

At the analytical handoff these proposals did not imply installed ScaNN,
executed compression benchmarks or production validation. The visual-phase
IVF-PQ measurements do not establish ScaNN or production behavior.
