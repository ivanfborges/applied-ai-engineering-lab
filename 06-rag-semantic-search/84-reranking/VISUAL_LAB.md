# Day 84 — Interactive reranking laboratory

This companion to the [analytical study](README.md) makes candidate availability,
relevance, redundancy and preservation observable as separate operations. It uses
60 fictional English documents and four explicitly labeled fixture queries.
Agency names, deadlines, dates and regulations are invented educational content,
not legal guidance. AI-assisted grades and required-source intervals need author
review; there is no independently annotated evaluation collection.

## Run locally

Use stable Python 3.11+ from the repository root. The synthetic mode uses only
the shared runtime and needs no neural libraries, downloads, credentials or server:

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/84-reranking/visualization_lab.py --mode synthetic --all
python 06-rag-semantic-search/84-reranking/visualization_lab.py --mode synthetic --visualization mmr --candidates 10 --top-k 3 --lambda 0.5 --seed 84 --fps 4
```

Each command creates a new timestamped subdirectory under
`outputs/visual-lab/`, preserving earlier runs. Open its **`index.html`** locally.
The central selector covers twelve learning sections. Controls update actual
selection, numerical metrics, plots and verbatim source snippets without a web
server. Plotly is bundled; generation does not require browser rendering.
Individual interactive artifacts are also standalone HTML files. Some attention
data is included only in the attention artifact and central index to bound size.

Optional pretrained inference uses the existing canonical extra and pinned cache:

```powershell
python -m pip install -e ".[dev,embeddings]"
# Explicit online preparation, separate from ordinary offline execution:
python 06-rag-semantic-search/84-reranking/example.py --prepare-model
# Optional dense retrieval also needs the pinned bi-encoder cache:
python 06-rag-semantic-search/78-modern-embeddings/example.py --prepare-model
python 06-rag-semantic-search/84-reranking/visualization_lab.py --mode model --all --device cpu
python 06-rag-semantic-search/84-reranking/visualization_lab.py --mode model --all --device auto --dense
```

`--device` accepts `cpu`, `cuda` and `auto` (CUDA if available, otherwise CPU).
`--dense` selects the cached MiniLM bi-encoder instead of TF-IDF; it requires model
mode. Other controls are `--candidates` (3–60), `--top-k` (1–K), `--lambda` (0–1),
`--budget` (nonnegative), `--fps` (1–20), `--repeats` (1–30), `--seed` and
`--output-dir`. Single-section names are the values in the table below.

Model execution never silently downloads. Missing/incompatible neural resources
are reported to stderr and `run.json`; supported artifacts continue as explicitly
labeled **synthetic** outputs in a synthetic run directory. Neural ranking scores
are never fabricated. If attention alone is unavailable, that surface explicitly
states the extraction error and uses a synthetic schematic. The other real-model
scores remain distinct. Read `requested_mode`, actual `mode`, `errors` and
`attention_kinds` before interpreting an execution.

## Learning surfaces

All requested numbered outputs are generated under `static/`, `animations/`,
`interactive/` and `metrics/`. A selected section creates its own outputs and an
entry page. A full run produces the following groups:

| CLI name | Question and interaction | Main outputs |
|---|---|---|
| `similarity` | Can geometrically close text be an unhelpful hard negative? Switch query and geometry/score view. | `01_similarity_vs_relevance.png`, `01_embedding_space_3d.html`, `01_score_disagreement.png` |
| `architecture` | What can be precomputed, and what depends on a query/document pair? Advance or play the schematic sequence. | `02_biencoder_vs_crossencoder.gif` |
| `attention` | Which token positions receive attention? Select query, candidate, direction, layer and head. | `03_token_attention.html`, comparison PNG and layer GIF |
| `reranking` | Which IDs move under the actual scores? Hover transitions for previous/new rank and delta. | `04_reranking_animation.gif`, before/after PNG and transitions HTML |
| `mmr` | What is picked next, and why? Rotate 3D geometry; vary lambda, k and selection step; inspect the candidate objective table. | `05_mmr_3d_interactive.html`, selection GIF, five-lambda comparison PNG |
| `mmr-math` | Where do next-pick preference lines cross? Compare full greedy paths over 101 lambdas and a fixed-relevance objective surface. | `06_mmr_score_vs_lambda.html`, parameter/relevance-diversity PNGs, surface HTML, sweep CSV |
| `candidates` | What evidence never reaches the reranker? Compare K=3/5/10/20/50 at a fixed final k. | `07_candidate_recall_ceiling.gif`, analysis PNG and interactive HTML |
| `metrics` | What changes when a relevant document moves up? Compare four strategies at common settings and inspect query-level versus aggregate results. | `08_ranking_metrics_animation.gif`, PNG, dashboard HTML, individual/aggregate CSVs |
| `compression` | Can shortening remove a negation or exception? Select document/budget and compare naive extraction with neighbor groups. | `09_contextual_compression.gif`, preservation PNG, interactive HTML, CSV |
| `hard-negatives` | Does the scorer distinguish payment, old rules, entities, permission and exception? Inspect margins, heatmap and stable logistic loss. | `10_hard_negative_comparison.png`, retrieval comparison PNG, heatmap/loss HTML |
| `tradeoffs` | How do measured work, quality and preservation trade off? Inspect medians, batch throughput, observed Pareto frontier and compression curves. | `11_latency_vs_candidates.png`, throughput/quality PNGs, Pareto/compression HTML, benchmark CSV |
| `pipeline` | Which required source spans fit a fixed context budget after each strategy? Inspect the final context with IDs and character offsets. | `12_end_to_end_rag_pipeline.gif`, comparison HTML and result CSV |

## Mathematical contracts

MMR reuses [the existing implementation](from_scratch.py), including unit row
normalization, signed cosine, stable input-order ties and maximum-relevance
initialization for every lambda. At lambda one it is relevance order; at zero
only later steps emphasize diversity. Within-pool min-max scales relevance to
$[0,1]$; this is not probability calibration and depends on pool composition.
The 3D synthetic vectors are a deliberate geometry example, separate from
TF-IDF retrieval. In dense mode, PCA is only a viewing projection: all cosine
calculations use the original learned vectors, and projected distances may distort.

Grades 0–3 are fixture policies. Recall includes every positive qrel in the
corpus; ideal DCG also uses the full qrel universe with gain $2^r-1$. Precision
divides by requested k, RR is per query, and MRR averages RR over the same four
queries. Qrels evaluate output but are never passed to the model, MMR or
compressor. Offline synthetic scores are explicitly designed from fixture grades
to illustrate mechanisms; their favorable rankings are not learned performance.

The oracle at fixed k is $\min(k, |C_K\cap G|)/|G|$, a tighter bound than candidate
recall when many relevant documents cannot all fit. No rank-only strategy can
restore a missing candidate. Mean/max cosine redundancy, distinct categories,
qrel relevance and source coverage evaluate different aspects of the same output.
Categories are fixture metadata, not discovered semantic clusters.

Raw neural outputs are logits from pinned
`cross-encoder/ms-marco-MiniLM-L6-v2` revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`; the optional bi-encoder is
`sentence-transformers/all-MiniLM-L6-v2` revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Pairs over 512 tokens and dense texts
over 256 tokens, including special tokens, are rejected. The backbone uses eager
attention to obtain actual layer/head tensors. Displayed cross-text blocks omit
special tokens and other blocks, so their rows need not sum to one. Attention
is not a guaranteed faithful explanation of the relevance logit.

The compressor uses sentence TF-IDF cosine in synthetic mode and actual
cross-encoder scores in model mode. Naive extraction orders sentences by score;
the context-preserving variant atomically admits the candidate sentence and its
immediate neighbors within the same document. It does not inspect evidence labels.
Both respect a hard shared budget and return original source order within each
document. Simple punctuation splitting is educational, not robust legal parsing.

The offline size proxy is whitespace words. Model mode counts WordPiece tokens
per sentence without special tokens, a packing proxy that excludes final prompt,
separators and instructions. The final application must tokenize its actual prompt.
Required-source coverage counts whole designated sentence intervals, not semantic
equivalence or entailment; duplicate equivalent sources are not automatically
credited. A neighboring strategy can also omit evidence under a tight budget.
The compression curves connect configurations in increasing budget order;
greedy admission can change which sentences fit, so neither retained size nor
evidence coverage is assumed monotone. Wide candidate pools (try K=50) expose
irrelevant but diverse vectors in the MMR geometry. Old regulations and wrong
entities are intentionally retained as stress-test candidates; real serving
eligibility policies should filter inapplicable records before neural scoring.

## Timing contract and evidence files

The measured grid uses the `deadline` query, candidate K=3/5/10/20/50 that support
the configured final k, one warm-up per configuration, and repeated warm serial
measurements. Model batches are 1/8/16. The same query/settings produce every
quality/latency point. This is separate from the four-query quality table.
Model loading is recorded separately. CUDA branches synchronize before/after
measurement; they require actual GPU validation before claiming GPU results.
The loading field measures the cross-encoder constructor after library imports;
optional bi-encoder initialization is outside inference timing and is not itself
timed. It is not a complete cold-start startup measurement.

Retrieval time includes query transform/encoding, exact scoring and sorting over
60 pre-indexed documents. Reranking includes tokenization, length validation and
pair inference. MMR includes scaling and greedy selection. Compression includes
selected-document sentence scoring and budgeted packing, rather than timing only
an already scored lookup. Static fixture segmentation and document representations
are prepared outside timing. In synthetic mode, the reranking stage times a
score-array lookup and must not be compared with neural throughput as an SLA.

The Pareto frontier maximizes fixture nDCG and minimizes the median sum of
separately measured stages. It is a descriptive observed frontier without
uncertainty estimates, not a deployment recommendation. Results can change with
hardware, thermal state, package versions, lengths and batching. No provider
pricing simulator or real-world cost claim is included.

Each run preserves `run.json` (hypothesis, exact settings, versions, model IDs,
loading time, actual mode/errors and artifact hashes) and `calculated_data.json`
(scores, labels and spans). All full outputs remain ignored. Fixed seeds make
inputs and synthetic calculations deterministic; measured wall-clock times and
timestamps are intentionally not deterministic. Earlier analytical runs in
[notes.md](notes.md) remain separate.

## Validation and author review

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/84-reranking
node --check 06-rag-semantic-search/84-reranking/lab_controls.js
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
git diff --check
```

Tests use independent toy calculations, full-universe nDCG agreement with
scikit-learn, candidate/oracle constraints, deterministic MMR traces, source
offsets, invalid arguments, real cached eager attention and actual temporary
PNG/GIF/HTML/CSV exports. Pillow may merge repeated GIF frames while preserving
their complete duration. Browser verification checks client-side controls and
Python/JavaScript numerical parity separately from file generation.

Execution results, preview selections and their local verification evidence are
recorded below only after inspection. Interpretation, fixture labeling and public
preview selection require author review. No LLM is run, no generated answer is
evaluated, and improvements in retrieval metrics do not establish answer
faithfulness, legal applicability or production performance.

## Executed local records — 2026-12-01

### Real pretrained CPU inference and warm timing

The full run `model-20261201T194755865213Z` generated **44 artifacts across all
twelve groups**, plus the run and calculated-data JSON records. Actual mode was
`model`; the error list was empty, and all attention displays used real eager
self-attention. Both pinned models were already cached. No new download,
training or paid API was used. This run uses dense first-stage retrieval; the
separate synthetic run uses TF-IDF first-stage retrieval and designed scores.

**Hypothesis/configuration.** On 60 fictional documents and four queries, test
whether reranking and MMR improve different dimensions while keeping candidate
K=10, final k=3, lambda=0.5 and a 60-unit context budget fixed. Evaluate all four
queries under all four ranking methods. Warm timing uses only the `deadline`
query, K=3/5/10/20/50, batches 1/8/16, three repetitions and one excluded warm-up
per configuration: **45 measured rows**. CPU, one PyTorch thread, seed 84,
batch 8 for the general score grid. Model loading took 314.45 ms, measured
separately for the cross-encoder constructor after imports; it is not included
in warm stage timing and does not measure dense-encoder startup.

Versions: Python 3.11.14, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1,
Matplotlib 3.11.2, Pillow 12.3.0, Plotly 6.9.0, sentence-transformers 5.7.0,
PyTorch 2.15.0+cpu and Transformers 5.15.1. Platform/processor, exact source and
input hashes, model revisions and every artifact hash are retained in `run.json`.

**Observed four-query means**, before budgeted context admission:

| Method | Recall@3 | MRR@3 | nDCG@3 | Designated-source coverage | Mean cosine redundancy |
|---|---:|---:|---:|---:|---:|
| Dense retrieval | 0.50000 | 1.00000 | 0.83706 | 0.7500 | 0.75824 |
| Cross-encoder | 0.66667 | 1.00000 | 0.90814 | 0.8125 | 0.72132 |
| Retrieval + MMR | 0.58333 | 1.00000 | 0.84588 | 0.7500 | 0.71047 |
| Cross-encoder + MMR | 0.54167 | 1.00000 | 0.82100 | 0.7500 | 0.64090 |

**Observed warm timing subset**, `deadline`, final k=3, lambda=0.5. Values below
are medians of three samples. Median total is computed from per-sample sums,
so it need not equal the sum of the displayed stage medians.

| Candidate K | Batch | Dense retrieval ms | Cross-encoder ms | MMR ms | Sentence scoring + packing ms | Total ms | Selected nDCG@3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 8 | 18.542 | 65.660 | 0.234 | 85.397 | 171.343 | 0.5807 |
| 5 | 8 | 22.527 | 106.388 | 0.235 | 96.049 | 225.135 | 0.8129 |
| 10 | 8 | 18.683 | 206.897 | 0.249 | 92.543 | 318.170 | 0.5419 |
| 20 | 16 | 22.705 | 404.026 | 0.279 | 98.373 | 519.132 | 0.5419 |
| 50 | 16 | 22.322 | 1100.345 | 0.404 | 109.319 | 1250.016 | 0.5419 |

At K=10, the median reranking stage was 368.216 ms with batch 1, 206.897 ms
with batch 8 and 191.703 ms with batch 16. These are local measurements on
this fixture, not expected service latency or a general batching law.

For the default `deadline` MMR selection, both naive and neighboring extraction
retained **zero of four designated source intervals** at every measured budget
15/30/60/90/120. The selected documents were `copy`, `agency-b` and `old`, so
the designated `appeal` and `outage` source intervals were absent before
compression. A duplicate answer in `copy` is not credited as the designated
`appeal` interval; this metric does not establish absence of all semantically
equivalent facts. The dedicated compression panel separately fixes documents
`appeal`, `outage` and `ban` to isolate losses caused by sentence selection.

**Interpretation candidates — author review required.** In these fixture cases,
the cross-encoder improves mean nDCG, while the chosen MMR policy lowers mean
redundancy and also lowers mean nDCG relative to pure reranking. MRR saturates
at one and does not capture the remaining quality differences. Adding more
candidates does not guarantee better final context: selection and within-pool
score scaling also change. More compression budget cannot recover a required
source excluded before compression. None of these observations validates a
legal-search system, generated answers or a production deployment.

**Compatibility and limitations.** The first requested dense run fell back to
explicit synthetic mode because snapshot resolution requested unprepared
auxiliary repository files. The loader was corrected to request the exact
pinned encoder file contract; the successful neural run above uses that fix.
The failed request remains recorded in `synthetic-20261201T193948422770Z` and
is not counted as neural evidence. No CUDA, cross-platform execution,
held-out evaluation, multilingual study or LLM generation was executed.

**Browser evidence.** Chrome 158.0.8127.89, headless desktop at 1500×1150,
offline: 511 checks including 48 Python/client parity cases passed on the full
model gallery. Query/method/depth/lambda selection, metrics, compression span
order, all twelve groups, layer/head/document/direction slices and playback
were exercised. There were no JavaScript errors or external requests. Software
WebGL/Canvas performance warnings were recorded; these checks do not establish
cross-browser, mobile, full accessibility or GPU rendering quality.

### Offline synthetic run

The separate full run `synthetic-20261201T195518443931Z` generated 44 artifacts:
15 PNGs, eight GIFs, fifteen HTML files including `index.html`, and six CSVs,
plus the two JSON evidence records. It used TF-IDF retrieval, synthetic 3D
geometry, explicit designed scores, synthetic interaction schematics, whitespace
word budgets and fifteen local timing rows. It imported no neural models and
performed no downloads. Its default settings were K=10, k=3, lambda=0.5, seed 84,
budget 60, four frames/second and three timing repetitions.

For the same four fixture queries, mean nDCG@3 was 0.81527 for TF-IDF retrieval,
0.97414 for designed-score reranking, 0.74590 for TF-IDF + MMR and 0.92135 for
designed-score reranking + MMR. These scores deliberately depend on the fixture
grades. Their ordering is a mathematical illustration, **not learned model
performance**, and it must not be compared with the neural run as a model
benchmark. The original analytical dataset and its 36 configurations are a
third, distinct scope.

Both complete galleries passed 511 local browser checks each, including 48
Python/client parity scenarios per mode. The synthetic gallery correctly labels
its attention matrices as schematics. These are 96 checked query/strategy/lambda
scenarios, not 96 independent queries or a retrieval benchmark.

### Selected preview candidates

The intentional five-file selection totals **5,632,647 bytes (5.37 MiB)**;
only 381,583 bytes of GIFs are embedded in the topic README. Every file is a
deliberately unignored Git candidate, with exact source run, dimensions/frame
timing where applicable, size and SHA-256 in the
[selection manifest](assets/preview_manifest.json).

| Preview | Source and purpose | Bytes |
|---|---|---:|
| [Actual reranking animation](assets/04_reranking_animation.gif) | `model-20261201T200110447090Z`: single-section CPU dense/cross-encoder execution; computed ranks, not forced improvements | 207,953 |
| [Interactive MMR geometry](assets/05_mmr_3d_interactive.html) | Full synthetic run; adjustable K/k/lambda, rotatable 3D and candidate objectives | 5,084,385 |
| [Relevance/diversity sweep](assets/06_mmr_relevance_diversity.png) | Full synthetic run; actual greedy selection across 101 lambdas | 62,355 |
| [Candidate ceiling](assets/07_candidate_recall_ceiling.gif) | Full synthetic run; fixed final k and full-universe recall | 104,324 |
| [Compression and condition retention](assets/09_contextual_compression.gif) | Full synthetic run; lexical sentence scoring, explicit word budgets and source offsets | 173,630 |

The single-section model command was actually executed:

```powershell
python 06-rag-semantic-search/84-reranking/visualization_lab.py --mode model --visualization reranking --device cpu --dense
```

It generated four artifacts and its own two JSON records. It recalculates model
scores and exports the revised explanatory animation; it does **not** rerun the
45-row timing experiment. Its constructor time and timestamp are a separate
record, not replacements for the full model run. The full model run predates
minor export refinements adding a query caption, a distinct score-disagreement
panel and additional projection wording; its numerical observations remain
dated evidence from the original source hashes.

The 4.85 MiB HTML bundles the runtime and data to make MMR adjustable offline
without Python or a server. This fits the repository's standalone HTML target
and is linked rather than embedded. Larger attention galleries and all alternate
outputs remain ignored. Download the HTML before opening it; GitHub's file view
shows source. PNG and representative first/middle/final GIF states were visually
inspected, and playback durations were checked. Transitions interpolate positions;
only endpoints define rankings. Passing validation and this technical selection
do not constitute author approval of labels, interpretation or publication.

The local software verification comprised **61 passing tests without skips**
(37 analytical, sixteen visual numerical/model and eight export/argument cases).
The eight export/argument cases were rerun after the final caption/plot
refinement and passed. Rendering tests use temporary directories and leave
previews and historical run records intact. Node parsing of the controls also
passed. Final repository parsing covered 643 Python files, internal links covered
2,458 links across 385 Markdown files, and offline dependency checking found 103
compatible packages. `git diff --check` and whitespace checks on all fifteen
topic Python/Markdown/JavaScript files passed. All 92 artifacts in the two full
runs and single-section model run had their existence, size and SHA-256 checked;
the five public preview hashes and sizes also matched the selection manifest.

The exact copied public MMR HTML was opened separately offline. Its K=50,
lambda-zero selection at k=3 and lambda-one selection at k=5 matched Python;
physical pointer interaction changed the 3D camera, with no JavaScript errors.
At lambda zero the sequence was `copy`, `memo-00`, `ban`: an irrelevant but
diverse memorandum was admitted. This is a fixture demonstration, not a quality
claim. The complete galleries' 96 parity scenarios and this focused public-file
check are local browser evidence only. CI and production were not executed.
