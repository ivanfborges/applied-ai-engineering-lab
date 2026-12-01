# Vector retrieval visual laboratory

This CPU-only, offline laboratory explores thirteen retrieval questions with
synthetic vectors and a small authored document collection. It needs no server,
credentials, external embedding model or paid API. Windows is supported.
The original [analytical study](README.md) and its dated measurements in
[notes.md](notes.md) remain separate from new visual runs.

## Execute a bounded run

From the repository root, using Python 3.11+ in an isolated environment:

```sh
python -m pip install -e ".[dev,vector-search]"
python 06-rag-semantic-search/79-vector-databases/visualizations.py
python 06-rag-semantic-search/79-vector-databases/visualizations.py --all --quick
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only hnsw
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only ivf
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only pq
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only metrics
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only architecture
python 06-rag-semantic-search/79-vector-databases/visualizations.py --benchmark
python 06-rag-semantic-search/79-vector-databases/visualizations.py --interactive
```

The default renders only the metrics group. `--all` includes all thirteen groups
and real FAISS measurements. `--quick` shortens selected animations; it does not
substitute invented values for benchmarks. `--interactive` exports HTML explorers
and their supporting records while bypassing GIF/PNG rendering. Add `--benchmark`
to include measured plots in HTML mode. Repeated `--only` flags combine groups.
`--extended` explicitly enables a larger benchmark grid and is not the default.

```sh
python 06-rag-semantic-search/79-vector-databases/visualizations.py --all --quick --seed 79 --fps 4 --dataset-size 2048 --repetitions 3 --output-dir 06-rag-semantic-search/79-vector-databases/outputs
python 06-rag-semantic-search/79-vector-databases/visualizations.py --benchmark --extended --dataset-size 4096 --repetitions 5
```

Each invocation creates a new `visual-<UTC timestamp>/` under the chosen output
directory. Open its `index.html` directly, then use the linked offline explorers.
Each explorer embeds Plotly JavaScript, local data and controls; no CDN is used.
HTML can be several MiB because it includes the runtime. A manifest records
configuration, environment and SHA-256 hashes. CSVs contain actual calculated or
measured values. Run records and galleries remain ignored.

## Questions and artifacts

| Group / `--only` | Question and controls | Generated artifacts |
|---|---|---|
| 01 `space` | How do query position, k, metric and normalization change 3D neighbors? | `01_vector_space_3d.html`, moving-query GIF |
| 02 `metrics` | What changes with angle and positive magnitude? When do rankings agree? | Interactive controls, three-phase angle/scaling/radial-normalization GIF, unit-norm identity PNG |
| 03 `exact` | How is top-k updated as every vector is evaluated? | Complete sequential small-corpus GIF with evaluated/remaining/distance counters |
| 04 `hnsw` | How can hierarchy and base search breadth change exploration? | 3D layers HTML with every recorded step, traversal and narrow/broad GIFs |
| 05 `ivf` | How are lists constructed, and why can one partition miss a boundary neighbor? | Actual Lloyd assignment/update GIF, query GIF, nprobe/boundary-case HTML |
| 06 `pq` | How do subvector codebooks change storage, reconstruction and neighbors? | PQ stages GIF, four-configuration reconstruction HTML, error/recall PNG, distance distributions PNG, CSV |
| 07 `comparison` | How do structures change work on identical vectors and query? | Synchronized logical-progress exact/graph/IVF GIF; evaluated counts, returned IDs, distances and neighbor recall |
| 08 `benchmark` | What does actual FAISS do under matched configurations? | Filterable measured recall/latency HTML, eight-panel sweep PNG, Pareto PNG, measured CSV and metadata |
| 09 `dimension` | How does random geometry concentrate, and can projection distort neighbors? | Distance/cosine GIF, distribution selector HTML, dimension-analysis PNG/CSV, PCA 3D explorer and original/projected-ID record |
| 10 `filter` | Can a global budget underfill after eligibility filtering? | Three-panel unfiltered/postfiltered/exact-eligible GIF on shared scales, fraction/budget HTML, selectivity CSV |
| 11 `hybrid` | How do lexical and authored dense rankings contribute to fusion? | Ranking-transition GIF, query/RRF-constant HTML, contribution PNG |
| 12 `architecture` | Where do access gates, deduplication, reranking and budgets act? | Moving source-tagged document/chunk GIF with explicit handoffs and removals; technology table PNG; pipeline/animation JSON |
| 13 `storage` | What bytes follow from representation, dimension, replicas and assumptions? | Float32/float16/int8/PQ calculator HTML with GB/GiB and explicit overhead inputs |

The semantic group names are manually assigned to Gaussian clusters. Three
coordinates are actual search dimensions in group 01; the GIF displays x/y while
ranking in all three. These are **not learned semantic embeddings**. The PCA
explorer is explicitly a projected-space comparison: its record preserves the
128D baseline, and the page warns that moving the projected query is not querying
the original 128D space.

## Four evidence classes

**Educational traces.** The exact trace replays sequential candidate updates.
The HNSW-inspired graph uses nested subsets, local kNN edges, extra chain edges,
greedy upper descent and a bounded best-first base candidate set. Symmetric edges
can exceed the requested local degree. This is not HNSW insertion or FAISS's
visited-node trace; `efConstruction` is explained rather than simulated. The HTML
exposes every recorded step; GIFs select bounded states and do not equate frame
progress with wall-clock time. Exact neighbors are available for comparison.

IVF records actual Lloyd assignment and centroid-update states, retaining an
empty cluster's previous center. The interactive nprobe selector scans the
resulting lists. The constructed adjacent-list example has query `(-0.1,0)`:
one probe selects the left centroid and misses nearest ID 2; two recover it.
Full uncompressed probing is exact absent scan caps, subject to tie/precision
rules. This does not make compressed IVF-PQ exact.

PQ trains separate KMeans codebooks on an independent Gaussian training sample.
It stores valid codeword IDs, reconstructs vectors and ranks independent queries
against reconstructions. Four combinations vary two/four subvectors and four/16
codewords. Display displacement uses two coordinates; MSE, distance distributions
and Recall@5 use all eight dimensions. The numerical implementation also exposes
asymmetric query-to-codeword lookup tables, tested against full reconstruction
distances. The Python `uint16` code array is not bit-packed; reported packed-code
bytes describe the theoretical representation, separately from that allocation.
The teaching arrays/codebooks are float64; raw float32 and float32-codebook byte
figures describe alternative storage representations, not those NumPy allocations.

The PQ GIF additionally shows the first two-dimensional codebook after actual
KMeans fits truncated at 1, 2, 3, 5, 10 and 50 iterations, each restarted from the
same initialization seed. Its final centroids are checked against the codebook
used for encoding. These are reproducible fitted states, not instrumented FAISS
internals or an invented optimizer path. The HTML also lists exact versus
quantized neighbors for the first held-out query.

**Theoretical byte accounting.** Payload, float32 PQ codebooks, graph/metadata
assumptions and replica multiplication are shown separately. Packed PQ rounds
each vector's code to whole bytes. Int8 excludes quantizer scales/zero points.
GB is $10^9$ bytes; GiB is $2^{30}$ bytes. Neither a payload estimate nor serialized
index size is measured runtime RAM. No provider overhead is inferred.

**Actual FAISS measurements.** FlatIP is the exact normalized-inner-product
baseline. HNSWFlat and IVFFlat are real CPU indexes. Independent Gaussian or
clustered training, database and query samples share only the distribution's
parameters. The default grid varies n=1024/2048, d=16/32, M=8/16,
efSearch=8/32, nlist=16/32 and nprobe=1/4/all. Training uses at least 2,048 vectors,
seeded centroid training and 15 iterations. HNSW uses efConstruction=64.

Six query calls warm each configuration; three passes over 24 queries collect
single-call p50/p95. Training and add/build are timed separately once per built
index, and repeated in rows that reuse it; do not sum these repeated build values.
The CSV records serialized bytes through FAISS's serializer, not runtime RAM.
Pareto membership is calculated separately for each distribution/n/d population.
Tiny, fixed-order, warm serial timings have no uncertainty intervals and are
sensitive to cache/scheduler effects. They establish no service-level objective,
semantic relevance, cloud database comparison or production winner.

**Authored retrieval and pipeline controls.** TF-IDF fits document text only.
Dense coordinates and relevance labels are manually authored judgments for eight
documents and two queries. RRF uses one-based ranks and zero contribution for
missing IDs. Interpolated rank movement is a teaching transition, not search
execution. It does not evaluate an embedding model or establish hybrid superiority.

The eligibility fixture includes tenant, category, version and access level. The
HTML's fraction control chooses a constructed tenant population with fixed valid
version/access values; tests separately exercise all metadata fields. Eligible
vectors are deliberately far from the query, exposing a candidate-budget failure.
Empty eligible populations have undefined recall, and missing slots remain misses.
This is not an authentication implementation or a claim that all products filter
using the same algorithm.

The architecture scene animates conceptual ingestion/query routing and a small
actual deterministic record pipeline. Access exclusion precedes downstream
deduplication, authored-score reranking and greedy context packing. Token counts
are synthetic units, not a model tokenizer's output; source IDs are retained.
No OCR, database, cloud service, reranker model or LLM is called.

The metrics GIF uses separate angle, positive-scaling and normalization phases.
The last phase interpolates radially from magnitude two to one at fixed angle;
this is a visual path to the normalized vector, not a learned optimization.
The architecture animation maps record sets to the actual handoff being shown:
source documents become chunks, the access gate excludes other tenants,
deduplication removes repeated fingerprints, reranking changes vertical order,
and context packing preserves source IDs within the synthetic token-unit budget.
Red records stop at the rejecting gate and are absent from downstream stages.

## Code and validation

Algorithms: [visual_core.py](visual_core.py). Measured sweeps:
[experiments.py](experiments.py). Raster exports:
[visual_render.py](visual_render.py). Offline pages:
[visual_html.py](visual_html.py) and [visual_controls.js](visual_controls.js).
Entry point: [visualizations.py](visualizations.py).
Existing analytical functions supply matrix validation, normalization, exact
ground truth, deterministic tie handling, missing-ID policy and neighbor recall.

```sh
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/79-vector-databases
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
git diff --check
```

[Numerical tests](tests/test_visual_core.py) cover metric identities, trace counts,
real graph edges, full-IVF equivalence, PQ/ADC reconstruction, metadata eligibility,
RRF, storage, independent samples, Pareto grouping and context budgets.
[Export tests](tests/test_visual_exports.py) create real GIF/PNG/HTML outputs and
small real FAISS benchmark CSVs in temporary directories; they do not touch public
previews or historical records. Browser checks are separate from these tests.

## Execution and preview review

### November 30, 2026 — executed locally (UTC records fall on December 1)

**Hypotheses:** exhaustive uncompressed IVF coverage recovers exact neighbors;
PQ and bounded candidate selection can lose neighbors; index parameters and
synthetic geometry affect measured effort/recall. These are index/control
hypotheses, not claims about semantic quality or production service performance.

The assistant executed:

```sh
python 06-rag-semantic-search/79-vector-databases/visualizations.py --all --quick --dataset-size 2048 --repetitions 3
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only pq --only hybrid --only filter --quick --dataset-size 2048 --repetitions 3
```

The explicit interpreter was
`.local/environments/n09-full-2026-11-13/Scripts/python.exe`. The complete run is
`outputs/visual-20261201T000340940012Z/`: **13 GIFs, 8 PNGs, 11 explorer HTMLs plus
an index, 4 CSVs and 4 JSON records**. It executed all thirteen groups and
**88 measured FAISS configurations**. A separate refinement run,
`outputs/visual-20261201T001045098057Z/`, adds codebook-training states, a continuous
lexical-to-dense-to-fused rank transition, explicit first-query PQ IDs and metadata
hover fields. It reruns only PQ/hybrid/filter and does not replace the benchmark
or change the original gallery. Its manifest includes source hashes.

A navigation-only review index at
`outputs/review-20261201T001728748478Z/index.html` groups the latest artifacts under
all thirteen questions, linking the revised PQ/hybrid/filter files and the other
complete-run artifacts. It recalculates no experiments. All these paths are
ignored local artifacts, not public download links. A fresh `--all --quick` run
uses the current implementation and creates its own complete index with links to
HTML, GIF, PNG, CSV and numerical records.

Environment: Windows 10 build 19045 x64, Intel64 Family 6 Model 158 Stepping 9;
Python 3.11.14, NumPy 2.4.6, scikit-learn 1.9.1, FAISS CPU 1.16.0,
Matplotlib 3.11.2, Pillow 12.3.0, Plotly 6.9.0. Numerical pools and FAISS search
used one thread. Default benchmark parameters are specified above; queries are
independent from both training and database samples. Each configuration has
72 timed individual calls (24 queries × 3 repeats), preceded by six warm-ups.

**Measured slice:** normalized independent Gaussian vectors, n=2048, d=32, k=5.
The selected rows below are descriptive warm local timings, not a technology
ranking; all 88 rows and per-index train/add times are retained in the CSV.

| Index / query setting | Mean Recall@5 | p50 ms | p95 ms | Serialized bytes |
|---|---:|---:|---:|---:|
| Flat IP | 1.000000 | 0.018100 | 0.018445 | 262,189 |
| HNSW M=8, efSearch=8 | 0.558333 | 0.012850 | 0.014380 | 427,666 |
| HNSW M=8, efSearch=32 | 0.908333 | 0.024800 | 0.041455 | 427,666 |
| HNSW M=16, efSearch=32 | 0.991667 | 0.026750 | 0.030035 | 557,114 |
| IVFFlat nlist=16, nprobe=1 | 0.266667 | 0.007500 | 0.007900 | 280,843 |
| IVFFlat nlist=16, nprobe=4 | 0.625000 | 0.010000 | 0.010400 | 280,843 |
| IVFFlat nlist=16, nprobe=16 | 1.000000 | 0.021400 | 0.021745 | 280,843 |

In that slice, the 16-list IVF trained in 0.004967 s and added vectors in
0.000498 s. HNSW M=8 construction/add took 0.079015 s and needed no separate
centroid training. These times are once-per-built-index observations, repeated
across related query-setting CSV rows. Every full-probe IVFFlat control across
both geometries, both sizes and both dimensions recovered recall 1.0.

Other executed controls:

- PQ used 256 independent 8D training vectors, 256 database vectors and 20 held-out
  queries. Configurations `(m,K)=(2,4),(2,16),(4,4),(4,16)` produced MSE
  `0.652228, 0.386866, 0.380609, 0.123209` and mean Recall@5
  `0.11, 0.31, 0.30, 0.60`, respectively. Raw float32 payload is 8,192 theoretical
  bytes; packed codes require `256,256,256,512` bytes and float32 codebooks
  `128,512,128,512` bytes. These figures exclude allocator and index overhead.
- The deliberately far-away 10% and 1% eligible populations returned no neighbors
  with global budgets through 100 of 200. A budget of 200 recovered all five or
  both eligible exact neighbors, respectively. The result follows the constructed
  eligibility geometry; it is not an estimate for a real engine or tenant mix.
- For the fixed 128D Gaussian PCA fixture, original top-5 IDs
  `[23,119,106,113,7]` and projected-space top-5 `[115,3,66,96,79]` had no overlap.
  This single example illustrates potential projection distortion, not a general
  bound or evaluation of learned embeddings.
- Sampled Gaussian pair-distance CV decreased from 0.585210 in 2D to 0.018693 in
  1536D, using 256 sampled pairs per dimension. These distribution-specific
  observations do not establish behavior for arbitrary embedding distributions.

**Interpretation candidates — author review required:** compare search parameters
within matched data populations; keep candidate shortfall visible; treat
quantization error, geometric neighbor recall and semantic relevance separately.
The fixed-order warm timings lack confidence intervals and concurrent load.
Serialized bytes are not resident RAM. No service comparison, deployment,
semantic benchmark, model inference or extended benchmark is claimed.

### November 30 preview selection record

This records the original selection. The December 1 review below supersedes the
filtering preview; its original bytes remain in the ignored refinement run.

| Preview | Learning question | Bytes | Reproduction group |
|---|---|---:|---|
| [IVF boundary control](assets/05_ivf_query_search.gif) | Why can one partition miss a nearer vector? | 131,769 | `--only ivf --quick` |
| [PQ training/reconstruction](assets/06_product_quantization.gif) | What do codebook assignment and reconstruction discard? | 391,781 | `--only pq --quick` |
| [Measured Pareto frontiers](assets/08_faiss_pareto_frontier.png) | Which measured configurations are non-dominated within each geometry? | 51,052 | `--benchmark` |
| Metadata filtering (original two-panel version) | Why does post-filtering waste a bounded global candidate budget? | 268,775 | `--only filter --quick` |

Use seed 79, dataset-size 2048, fps 4 and repetitions 3 with those groups to
reproduce the configuration. New timing measurements can change the Pareto image;
preserve the dated original rather than overwriting it. The four files total
**843,377 bytes**; only the IVF GIF is embedded in the topic README. Each was
copied byte-for-byte from its inspected run and deliberately allowlisted in Git.
GIFs retain 8/21/16 frames and 4,000/5,250/8,000 ms total playback, respectively.
Representative states and the PNG were visually inspected; every GIF frame was
decoded for integrity. No other gallery output is selected for Git.

### November 30 validation record

- [x] All thirteen groups generated in the bounded complete run; altered groups
  executed again separately, preserving originals.
- [x] Focused topic suite: **54 passed** across three isolated files, with no skips
  or warnings. This includes 35 analytical cases, 16 visual-core cases and three
  export/integration cases, including a separate 44-row small benchmark fixture.
- [x] All eleven explorers exercised in Chrome 158.0.8127.89 offline: **82 checks**, including
  real camera rotation, playback, all benchmark population selectors, metric
  identities, adjacent-list misses, PQ code bounds, filter shortfalls, RRF controls
  and storage errors. No JavaScript/console errors or external HTTP(S) requests.
- [x] Desktop screenshots and representative raster states inspected. Browser
  warnings: three Canvas2D readback and four WebGL performance messages under
  SwiftShader. This is software rendering, not native-GPU performance evidence.
- [x] The navigation-only review index exposes thirteen sections and 39 artifact
  links, including the refined PQ page. An initial audit wait raced document
  creation after navigation; the harness was corrected to wait for an existing,
  ready document, and the targeted index check passed.
- [x] Python syntax: 597 public files; JavaScript parsed with `node --check`;
  internal links: 2,254 targets across 360 files; dependency compatibility:
  103 packages via `uv --no-cache --offline pip check --python` with the stable
  interpreter; `git diff --check` passed. These are local checks, not remote CI.
- [x] Four selected previews are public Git candidates; full exports, measured
  CSVs, HTML runtimes, private audit artifacts and historical records stay ignored.
- [ ] Personal author approval of scientific interpretations and public preview
  selection remains pending. Technical curation and automated checks do not grant it.
- [ ] Extended grid, FAISS IVFPQ, PostgreSQL/cloud execution, production serving,
  other browsers, mobile, accessibility and GitHub math rendering are unverified.

The topic and EN/PT module evidence descriptions are synchronized after technical
review; implementation counts remain 79 total and 2/11 in module 6. No commit,
push or external publication is part of this execution.

### December 1, 2026 — trace and preview refinement

**Hypothesis:** explicitly animating normalization and record handoffs, and
showing the unfiltered baseline beside filtered retrieval, makes the algorithmic
contracts inspectable. This is a design hypothesis; no learning-outcome study
was conducted.

Using the same Python 3.11.14 environment, seed 79 and one numerical thread, the
assistant executed these bounded commands from the repository root:

```sh
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only metrics --only comparison --only filter --only architecture --quick --dataset-size 2048 --repetitions 3
python 06-rag-semantic-search/79-vector-databases/visualizations.py --only comparison --only filter --quick --dataset-size 2048 --repetitions 3
```

The first produced `outputs/visual-20261201T080903399267Z/`; the second produced
`outputs/visual-20261201T081244589183Z/` after comparison-title and filtering-legend
adjustments. Both completed. They preserve the original complete run and do not
rerun the 88-configuration FAISS benchmark. The resulting refinements are:

- A 24-frame metrics GIF separates angle, magnitude and radial normalization.
  Its final unit-vector control has cosine and inner product 0.5 and Euclidean
  distance 1, consistent with the squared-distance identity.
- The matched-data search comparison exposes returned IDs, evaluated vectors,
  distance counts and recall. Its 24 frames show logical progress, not latency.
- A 16-frame filtering GIF compares unconstrained top-5, global-budget
  post-filtering and exact eligible retrieval at identical scales. Red rejected
  candidates and the changing budget expose underfill. The global candidate
  budget is not a count of distance calculations.
- A 45-frame architecture GIF moves source documents into chunks, then carries
  actual deterministic fixture records through gates and reordered handoffs.
  Its final context contains C2 from DOC1 and C5 from DOC2, using 68 of 90
  synthetic token units. The JSON includes the animation's stage record sets.

**Interpretation candidate — author review required:** these traces expose
specific invariants and failure cases. Their inspection is not evidence of
educational effectiveness, production authorization or semantic retrieval quality.
The architecture calls no OCR, tokenizer, model or cloud product.

Representative states of all four revised GIFs were inspected. The final
three-panel [filtering preview](assets/10_metadata_filtering.gif) is 653,761 bytes,
1275 × 467 pixels, 16 frames and 8,000 ms; every frame decoded successfully.
SHA-256: `102f50577553778a30042922feacecc236f2bebf125560972fd7e4aab876edf7`.
The other three preview files remain byte-identical to the November 30 selection.
The current four-file set totals **1,228,363 bytes** and is deliberately allowlisted
in Git. All other regenerated artifacts and CSVs remain ignored.

A fresh navigation-only index at
`outputs/review-20261201T081735073313Z/index.html` combines the four dated source
runs, preferring later files with matching names. Its thirteen sections and 39
artifact links resolve locally; it recomputes no experiment.

### Current validation and publication checklist

- [x] Three isolated test files: **57 passed** (35 analytical, 18 visual-core,
  four export/integration), with no skips or warnings. The export tests include
  actual filtering/architecture GIF generation, metric frames and a separate
  44-row small FAISS fixture. Final title/legend adjustments were exercised by
  the last real export and inspected afterward.
- [x] Filtering HTML is byte-identical to the previously browser-audited
  refinement page. The metrics payload and active branch are unchanged; its
  embedded shared JavaScript matches the previously audited refinement version.
  No new browser session ran in this review. The 82 browser checks above remain
  historical evidence, not a newly executed result.
- [x] The updated preview was inspected and selected explicitly; original run
  records and the earlier selection manifest remain intact.
- [x] Python syntax passed for 597 public files; 2,254 internal links across 360
  Markdown files resolved; `node --check` passed; offline dependency checking
  found all 103 installed packages compatible; `git diff --check` passed with
  line-ending notices for existing modified files. These are local checks.
- [ ] Author approval of interpretations and preview selection remains pending.
- [ ] Extended experiments, cloud/SQL execution, other browsers, accessibility,
  mobile and production behavior remain unverified.

EN/PT root and module indexes still describe Day 79 and 2/11 implemented module-6
studies, with 79 studies overall. These progress counts did not change in this
review. Private raw-study material and LinkedIn drafts were untouched. No commit,
push or external publication was performed.
