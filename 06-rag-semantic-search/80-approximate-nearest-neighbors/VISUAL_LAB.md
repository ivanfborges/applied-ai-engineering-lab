# ANN visual laboratory

The lab follows one question: which candidates does an index examine, what
information does it discard, and how does that affect retrieval and cost?
All inputs are synthetic and all labels are English. Educational traces,
theoretical storage estimates and measured FAISS results are distinct evidence.
**Author interpretation and preview review required.**

## Run locally

Install from the repository root into an isolated Python 3.11+ environment:

```powershell
python -m pip install -e ".[dev,vector-search]"
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --smoke
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --all --quick
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --all
```

Use the established local interpreter explicitly when it is not on PATH:

```powershell
$py = ".local/environments/n09-full-2026-11-13/Scripts/python.exe"
& $py 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --section hnsw --seed 42
& $py 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --section ivf
& $py 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --section pq
& $py 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --section scann
& $py 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --section rag
& $py 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --quick --show
```

With no section, all groups run. `--section` may be repeated. Other section names
are `geometry`, `exact`, `dimension`, `memory` and `benchmark`. `--smoke` selects
only geometry and PQ in quick mode. `--show` opens the completed local index;
headless execution does not require it. `--fps` changes GIF playback speed.

Each invocation creates a new ignored `outputs/visual-<UTC timestamp>/` directory.
Open its `index.html` directly in a local browser. Plotly HTMLs bundle their runtime
and data; no server, CDN, account or API call is required. Raw records sit alongside
the gallery, and an output manifest records file sizes, hashes, versions, status
and elapsed time. Failed runs retain a manifest with the error and partial
artifacts; exceptions are not silently discarded. Historical runs remain intact.

## Twelve computational questions

| Group / section | Process and controls | Main outputs |
|---|---|---|
| 01 / geometry | Genuine 3D mixture; editable query, metric, top-k and normalization; full-coordinate normalization onto a unit sphere | `01_embedding_geometry_3d.html`, `01_vector_normalization.gif`, metric validation JSON |
| 02 / exact | Actual sequential/batched vector scoring versus one-list IVF scoring, current top-k, omissions and separate coarse/vector counters | `02_exact_vs_ann.gif`, count JSON |
| 03 / hnsw | Seeded level sampling, nearest older connection candidates per layer, selected edges, observed/expected populations | Construction GIF, hierarchy HTML, layer-population PNG |
| 04 / hnsw | Computed greedy descent and bounded best-first base exploration; actual queue, scored/expanded nodes, breadth-dependent recall | Navigation/breadth GIFs, query-path 3D HTML, trace JSON |
| 05 / ivf | Lloyd assignments/updates, nearest-centroid regions, final inverted lists; genuine 3D models with 2/4/8 lists | Training GIF, partition HTML, list-size PNG |
| 06 / ivf | Programmatically found boundary query; selected lists, candidates, omissions and exhaustive recovery; native Plotly nprobe slider | Probe GIF/HTML, candidate-work PNG, probe JSON |
| 07 / pq | Learned subspace codebooks, uint8 IDs, reconstruction, actual ADC lookup sums and changed ranking | Compression/lookup GIFs, reconstruction/ranking PNGs, calculation JSON |
| 08 / scann | Partition/PQ/shortlist/exact-IP stages; constant-norm error rotation, decomposition relative to x and query projection | Pipeline/error GIFs, error-vector 3D HTML, calculations JSON |
| 09 / dimension | Sampled pair distances and independent-query nearest/farthest rankings for Gaussian, unit sphere and structured mixtures | Histogram GIF, contrast PNG, metrics HTML/CSV and exact-ID JSON |
| 10 / benchmark | Real Flat/HNSW/IVF-Flat/IVF-PQ, separate build/search controls and measured cost/recall frontiers | Six PNGs, dashboard/frontier HTMLs, CSV and metadata/timing/provenance JSONs |
| 11 / rag | Actual authored document-ID pools through retrieval, eligibility and label-oracle reranking; missing candidates remain missing | Pipeline GIF, metrics PNG, candidate HTML/JSON |
| 12 / memory | Editable N, dimensions, precision, graph connectivity, PQ bytes, replicas and original retention | Storage calculator HTML, build/query strategy PNG |

Color conventions: red query; gray unexplored items; blue examined candidates;
green recovered or relevant items; orange omitted items or quantization error;
purple centroids, hierarchy and navigation. Markers and labels supplement color.
Cluster colors denote membership rather than relevance and have their own labels.

## Numerical contracts and simplifications

The visual core is [ann_visual_core.py](ann_visual_core.py); rendering lives in
[ann_visuals.py](ann_visuals.py) and continuously editable browser calculations
in [ann_controls.js](ann_controls.js). The [entry point](visualize_ann.py) coordinates
sections without creating a service or application framework.

The educational graph samples $L=\lfloor-\log U/\log M\rfloor$, giving
$P(L\geq\ell)=M^{-\ell}$ and $E[N_\ell]=N/M^\ell$. Its construction scores all
older nodes present in each layer and connects the nearest up to M, using
undirected edges. It does **not** reproduce HNSW construction search, diversity
heuristics, degree pruning or production deletion/update behavior. Query traversal
is computed on that graph: greedy upper descent and a bounded retained-candidate
pool at the base. Full breadth visits its connected base graph. The hierarchy's
z coordinate is a graph layer, not a third embedding coordinate. These traces
never purport to expose FAISS internals.

IVF training records separate assignment and update states; region backgrounds
are recomputed from the displayed centroids, while point colors reflect the
last assignment. Empty centroids retain their previous position. Candidate
counts are actual selected-list sizes, plus separately reported centroid scores;
the balanced $Np/C$ estimate is a comparison, not an operation measurement.
All-list IVF-Flat recovers exact neighbors with uncapped exact scoring, subject
to numerical ties. The visual fixture explicitly searches for a one-list miss.
The exact/IVF scan animation scores only each newly visited batch and retains
previous scores. Its counter refers to the illustrated search pass, excluding
fixture discovery, reference search and rendering. A test instruments the
distance helper to verify one vector evaluation per visited item; these are
algorithm counters, not measured hardware operations or total gallery work.

Educational PQ uses 16-dimensional mixtures, four 4D subspaces and eight
codewords per subspace. It stores one uint8 per subspace: four actual code bytes
per vector, versus two bytes for nominal per-vector bit-packed 12-bit codes
rounded to whole bytes. Codebook bytes are separate. No packed-code implementation
or production compression ratio is claimed. ADC uses the unquantized query and
lookup-table sums, checked against distances to the reconstructed vectors.

The ScaNN-inspired pipeline uses L2 coarse routing, PQ approximate inner products
and exact-IP shortlist reordering. This mismatch can itself omit high-IP items;
the example is a decomposition of candidate stages, not a ScaNN algorithm or a
claim that its routing is optimized for maximum inner product. The anisotropic
view evaluates $q^\top x-q^\top\hat x=q^\top e$ with $e=x-\hat x$ and a toy
loss $4\|e_\parallel\|^2+\|e_\perp\|^2$. The decomposition is relative to indexed
$x$, whereas the query projection is relative to $q$. No anisotropic codebook
optimizer is trained. Actual ScaNN execution is optional and not implemented
in this empirical comparison; no package installation is attempted.

The dimensionality experiment uses independent standard Gaussian vectors,
their unit-normalized versions, and a four-component mixture with at most four
within-component varying axes. Pair IDs are distinct; query extrema do not use
self-matches. Distance/mean-distance histograms remove scale; CV and relative
contrast expose relative changes. Ambient dimension alone does not characterize
real embedding geometry or intrinsic dimension.
Full mode uses 320 corpus vectors, 16 independent queries and 1,000 sampled
distinct-ID pairs per distribution/dimension; quick mode uses 160 corpus
vectors and 300 pairs with the same query count. The 24 configurations retain
their exact top-5 ID rankings in JSON.

RAG relevance labels and coordinates are authored. The reranker is a label
oracle that demonstrates ordering limits, not a learned model. Final selection
requests two documents; restrictive filtering can underfill. ANN overlap@5 uses
the first five pre-filter IDs against **global** exact top-5, even in the
eligible-only scenario. It is deliberately not reported as eligible-only ANN
recall. Final relevance recall uses all four labeled relevant documents; precision
uses the actual returned count. No LLM or factual-answer evaluation occurs.
The fixture has 12 scalar document coordinates 0–11, query −0.2 and squared-L2
exact top-5 IDs 0–4. Relevant IDs are 2/5/8/10. Eligibility excludes 0/1/3/4.
Approximate candidate-loss pools are authored scenario controls with actual
set-based calculations, not traces from FAISS or the educational graph.

Storage is theoretical decimal GB. The illustrative HNSW formula models
32-bit neighbor IDs, base capacity $2M$ and expected upper capacity $M/(M-1)$
per vector. It excludes offsets, allocation overhead, labels, document metadata,
codebooks and centroids. It is neither a FAISS allocation model nor measured RSS.
The float16 comparison does not imply these FAISS experiments search float16.

## Real FAISS benchmark

[ann_benchmark.py](ann_benchmark.py) records actual timings on CPU. Default data:
20,000 corpus vectors, 64 dimensions, 200 independently sampled queries, $k=10$,
seed 42; the same 32-component Gaussian-mixture generator as the analytical
study. No encoder or external corpus is used. Ground truth is singleton
`IndexFlatL2` search on identical float32 vectors using squared L2 without
normalization. Queries are excluded from quantizer training.

The default grid has 53 search configurations: one Flat, 12 HNSW, eight IVF-Flat
and 32 IVF-PQ. Build choices are HNSW M=8/16 and efConstruction=40/100,
IVF nlist=32/64, PQ m=4/8 and bits=4/8. Query sweeps use HNSW efSearch=16/64/128
and IVF nprobe=1/4/16/all. Each `build_id` is constructed once; query sweeps reuse
that index. PQ uses FAISS residual IVF-PQ; its search scores differ from the
standalone educational non-residual PQ example. Coarse training uses 25 iterations;
PQ training uses 20, with seeded corpus-only training, one restart and no
training subsampling. Training must have at least 39 rows per coarse/PQ centroid.

Each setting receives 16 singleton warm-up calls and three seeded-order passes
over the 200 queries. p50/p95/p99 pool those 600 warm Python search calls. p99
has roughly six upper-tail calls, with repeated queries; it is a descriptive
estimate without an independent-tail uncertainty model or production SLA meaning.
Index configurations execute in a fixed order, so drift in host load remains
a possible confounder. Batch throughput is a **separate** warmed full-query-batch
experiment: queries divided by median duration of three batches. Its timing and
batch recall are recorded separately; it is not concurrent service throughput.

Build time covers object creation, training and add. Serialized byte counts are
stored representation size, not resident or peak build memory. A recall/latency
Pareto point ignores build cost, freshness and memory unless those objectives
are separately examined. The interactive frontier recomputes dominance for the
selected recall/p95, recall/QPS or recall/size objective pair. Near ties in time
do not establish robust dominance. No automatic winning configuration is selected.

The CSV includes unique `config_id`/`build_id`, construction/query parameters,
singleton and batch recall, warm percentiles, batch timings/QPS, build time,
serialized bytes and frontier flags. Metadata records versions, CPU identifier,
thread count, settings, seeds, source/data/CSV hashes, hypothesis and limitations.
Raw singleton samples remain in `benchmark_timings.json`. Plot provenance ties
all plotted points to that exact CSV. ScaNN is excluded from empirical figures;
metadata states availability and that no compatible adapter was evaluated.

Customize the benchmark without editing code:

```powershell
python 06-rag-semantic-search/80-approximate-nearest-neighbors/visualize_ann.py --section benchmark --n 20000 --dimension 64 --queries 200 --k 10 --seed 42 --repeats 3 --threads 1 --hnsw-m 8,16 --ef-construction 40,100 --ef-search 16,64,128 --nlist 32,64 --nprobe 1,4,16,all --pq-m 4,8 --pq-bits 4,8
```

Quick mode reduces the benchmark to 4,096 vectors, 32 dimensions, 48 queries,
two repeats and nine search configurations. Explicit parameter flags override
quick defaults. Change dimension only to values divisible by every selected
PQ subquantizer count. `efSearch` must be at least k. Quick results are a
separate configuration, not a faster rerun of the full measurement population.

## Validation and execution evidence

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/80-approximate-nearest-neighbors
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
node --check 06-rag-semantic-search/80-approximate-nearest-neighbors/ann_controls.js
```

[Numerical tests](tests/test_visual_core.py) use independent distance calculations,
partition and graph invariants, metric identities, PQ/ADC agreement, orthogonal
error decomposition, RAG set constraints and a required real four-family FAISS
grid. [Export tests](tests/test_visual_exports.py) generate real temporary GIF,
PNG and HTML files and verify manifest hashes. They do not overwrite selected
previews or historical outputs. Browser controls require separate live checks.

### Dated execution — 2026-12-01

The AI assistant executed the standalone geometry/PQ smoke first, then the full
suite on Windows 10 build 19045, AMD64, Python 3.11.14, with one numerical thread.
The full run used NumPy 2.4.6, Matplotlib 3.11.2, Plotly 6.9.0,
scikit-learn 1.9.1, pandas 3.1.1, Pillow 12.3.0, NetworkX 3.6.1,
faiss-cpu 1.16.0 and threadpoolctl 3.8.0. The benchmark CPU identifier was
`Intel64 Family 6 Model 158 Stepping 9, GenuineIntel`; FAISS returned no
compile-options string, so no SIMD backend is inferred. Host load, affinity
and power state were not controlled.

**Hypothesis:** inspect how candidate restriction and quantization affect recall,
latency, throughput and stored size under a common synthetic workload.
**Configuration:** the default 53-point grid and 20,000/64D/200-query/$k=10$
protocol above, seed 42. **Observed result:** full generation completed in
192.925 seconds, creating 13 GIFs, 13 PNGs, 12 HTMLs (including the gallery),
two CSVs and 11 JSON artifacts plus the manifest. This elapsed time is one
generator execution, not an algorithm performance comparison.

The initial complete run is `outputs/visual-20261201T093452815016Z/`.
Its `benchmark_results.csv` SHA-256 is:

```text
b323f698f032ad6490e87c87bcc66b5c88370bcd2e075a09a3db6caecafd91ad
```

Selected actual rows follow. Latencies are milliseconds; QPS is from the separate
batch protocol. Each setting has 600 singleton timings. Full values and all
53 configurations remain in the ignored records.

| Configuration | Recall@10 | p50 ms | p95 ms | p99 ms | Batch QPS | Build s | Serialized bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | 1.0000 | 0.2837 | 0.3427 | 0.4087 | 2,142.6 | 0.001384 | 5,120,045 |
| HNSW M8, efConstruction40, efSearch16 | 0.7100 | 0.0273 | 0.0440 | 0.0627 | 59,900.0 | 0.782979 | 6,726,866 |
| HNSW M16, efConstruction100, efSearch128 | 1.0000 | 0.1103 | 0.1659 | 0.2382 | 9,846.6 | 1.208951 | 8,002,362 |
| IVF-Flat, nlist32, nprobe4 | 1.0000 | 0.0576 | 0.0751 | 0.1353 | 19,631.7 | 0.123504 | 5,288,587 |
| IVF-Flat, nlist64, nprobe64 | 1.0000 | 0.2849 | 0.4170 | 0.5684 | 3,739.0 | 0.179346 | 5,297,035 |
| IVF-PQ, nlist32, m4, bits4, nprobe32 | 0.0700 | 0.2437 | 0.5317 | 0.7566 | 4,382.2 | 0.321862 | 212,724 |
| IVF-PQ, nlist64, m8, bits8, nprobe64 | 0.3655 | 0.2447 | 0.5180 | 0.5548 | 3,786.6 | 2.637014 | 402,612 |

**Interpretation candidates — author review required:** the compressed indexes
stored fewer bytes but recovered fewer exact neighbors, including with all-list
probing. More probes did not guarantee monotonically increasing PQ recall:
for nlist64/m4/bits8 it was 0.2160 at four probes and 0.2135 at 16/all probes.
Extra candidates can displace exact neighbors under distorted scores. This
differs from the nested exact-scoring IVF-Flat candidate-coverage argument.
HNSW construction and query effort affected the observed recall/cost balance;
no universal best configuration follows. A longer construction setting did not
improve every low-breadth configuration in this grid.

**Limitations:** one synthetic mixture, seed and measurement session, fixed
configuration execution order, correlated warm repeats, no uncertainty model,
no process memory, concurrent service, real relevance or downstream answers.
The source/data/CSV hashes identify this particular record. The earlier
analytical study has a different grid and timing session; do not merge their
tables or treat their latencies as paired measurements.

The standalone educational graph's narrow ef=3 case recovered 2/3 neighbors;
full breadth recovered 3/3. Its level count and paths depend on the educational
48-node sample. The IVF boundary fixture recovered 4/5 neighbors with one list
and 5/5 with all six. These are algorithm traces on smaller datasets, not FAISS
performance results.

The separate educational PQ run used 640 vectors of 16 dimensions, m=4 and
three-bit codebooks. Original float32 coordinates totalled 40,960 bytes;
actual uint8 codes used 2,560 bytes and codebooks another 512 bytes. Nominal
per-vector bit-packed codes would use 1,280 bytes, but are not implemented.
Mean coordinate reconstruction MSE was 0.505006. The one illustrative query
(generated separately with seed 43) had Recall@10=0.10 under ADC. That single
query and different geometry do not estimate the FAISS grid's recall or
general retrieval quality. Interpretation remains for author review.

Visual label/color refinements are regenerated separately while preserving the
full measurement CSV. `--benchmark-record <prior-run-directory>` hash-checks
and replots the existing measured CSV without rerunning timings; the new gallery
can refer back to unchanged sections in that source run. Metadata and raw
timings are copied unchanged and identified as the source measurement session.
Passing software checks does not endorse interpretations.

Final local verification: **58 topic tests passed** across three isolated files
(32 analytical, 23 visual numerical/integration, three export/provenance cases),
with no skips or warnings. The exact-scan instrumentation test first detected
312 kernel evaluations for a 60-item trace; after incremental caching it passed
with 60, and regenerated GIF bytes were unchanged. Python syntax passed for 606
public files; 2,293 internal links passed across 365 Markdown files; JavaScript
parsing, dependency compatibility (103 installed distributions) and diff checks
passed. These are scoped local checks, not remote CI.

The final Chrome 158.0.8127.89 offline audit passed **77 checks across 11 HTML
explorers**, including actual 3D rotation, query/metric controls, normalized ranking
identities, native sliders/dropdowns, synchronized control state in both
directions, full-probe IVF recovery, storage arithmetic, invalid-input recovery
and all 50 combined-gallery targets. No JavaScript/console errors or external
HTTP(S) requests occurred. Ten software-rendering performance warnings remained:
six Canvas2D readback advisories and four WebGL ReadPixels stalls. The CLI did
not retain its sandboxed daemon session, so the audit used the already installed
Playwright library in a single headless process without adding a dependency.
Early harness retries corrected SVG touch-target selection, asynchronous state
readiness, empty-trace handling and navigation readiness; the final assertions
include the actual chart data and both synchronized controls.

Browser evidence is limited to the inspected local desktop Chrome flow with
software rendering at 1500×1100. It does not establish native GPU behavior,
cross-browser/mobile compatibility, comprehensive accessibility, GitHub rendering,
clean-install CI or scientific/production validity.

## Preview curation and publication

All run galleries and raw measurements stay ignored. Four technically inspected
preview candidates are copied byte-for-byte to `assets/` and deliberately
allowlisted in the root ignore rules. The selection totals **805,526 bytes**;
the two inline README images total **442,585 bytes**, within the existing
[preview policy](../../docs/visual-assets.md). No prior versioned asset was
replaced. GIF inspection covered initial, intermediate and final composited
states, and PNG labels were inspected. Technical inspection is separate from
the author's publication endorsement.

| Candidate | Bytes | Learning question | Source run |
|---|---:|---|---|
| [Exact versus IVF scan](assets/02_exact_vs_ann.gif) | 374,573 | Which actual distance scores are avoided, and which exact neighbors are missed? | `visual-20261201T093951066781Z` |
| [Graph query navigation](assets/04_hnsw_query_navigation.gif) | 273,461 | Which graph nodes and priority-queue entries drive the computed traversal? | `visual-20261201T093951066781Z` |
| [PQ ADC lookup](assets/07_pq_distance_lookup.gif) | 89,480 | How do codebook lookup values sum to an approximate squared distance? | `visual-20261201T093452815016Z` |
| [Measured recall/p95](assets/10_recall_latency_tradeoff.png) | 68,012 | Which measured configurations are non-dominated on this workload? | `visual-20261201T093951066781Z`, using the original full-run CSV |

The initial full run's measurement records remain unchanged. The first refinement
run, `visual-20261201T093951066781Z`, corrects semantic colors and axis labels
and replots the same hash-verified CSV without new measurements. The final
combined gallery is `outputs/visual-20261201T100731098935Z/index.html`.
It combines the original full run,
`visual-20261201T094647698434Z` (normalization labels and ScaNN-stage annotation),
`visual-20261201T100059672547Z` (incremental exact-scan regeneration),
and the final synchronized slider/dropdown rendering. The final exact GIF is
byte-identical to the selected preview; its unchanged SHA-256 was verified
after eliminating repeated prefix distance calculations. `--gallery-source`
can be repeated to reuse unchanged artifacts from earlier run directories;
later sources override earlier filenames, and freshly generated files take
precedence. Each individual Plotly HTML remains self-contained; a combined
gallery intentionally refers to its declared local source directories.

This visual phase does not change root EN/PT READMEs or the module index;
their pre-visual hashes were verified. No commit, push or external publication
is performed. The author decides which previews and interpretation candidates
to endorse before publication.

Remaining unexecuted extensions include multi-session/seed uncertainty,
out-of-distribution workload tests, learned relevance/reranking, actual ScaNN,
real embeddings, process-memory instrumentation and serving under concurrent
load. None is implied by an offline gallery or one synthetic benchmark session.
