# Interactive chunking learning laboratory

The visual phase is separate from the [analytical study](README.md) and its
dated 138-word-corpus records. This lab uses **nine authored synthetic
documents**, seven domains, old/private policy variants, headings, paragraphs
and ten questions. Exact source quotes define gold evidence independently of
chunk boundaries. Repeated background paragraphs are intentional educational
templates; this is not a relevance benchmark, legal corpus or real access system.

## Install and run

Python 3.11+; dependencies are maintained only in
[pyproject.toml](../../pyproject.toml). Install in an isolated environment:

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --all --quick
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --all
```

The standalone generator never imports Streamlit. Default TF-IDF runs require
no network, model, GPU, API key, database or service. `--quick` reduces raster
DPI while retaining the full corpus, parameter sweep and numerical policies.
Full mode generates higher-resolution GIFs and PNGs. Both target approximately
16-second or longer animation loops; GIF encoding rounds frame durations.
No animation simulates a generator's output.

By default, a new timestamped run is created under `visualizations/`, containing
`animations/`, `figures/`, `interactive/`, `results/` and a local `index.html`.
Use `--output-dir` to choose an **empty** destination. Existing nonempty runs
are rejected to preserve evidence. `--show` opens the new local gallery.

```powershell
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --animation sliding-window --quick
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --animation semantic-boundaries
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --animation parent-child
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --experiments --embedding tfidf --output-dir .local/day82-my-experiment
```

`--animation` accepts `sliding-window`, `granularity`, `hierarchy`,
`semantic-boundaries`, `embedding-space`, `dilution`, `parent-child`, `metadata`,
`coverage`, `heatmaps`, `amplification`, `tradeoffs`, and `pipeline`.
Some groups also generate their associated PNG/HTML outputs. Running with
`--embedding tfidf` alone generates the full suite. `--experiments` alone
generates CSV/JSON evidence without rendering; `--all --experiments` does both.

## Reading each visualization

| Output | What to inspect | Interpretation boundary |
|---|---|---|
| `01_sliding_window.gif` | Purple current window, source-index strip, red missing/teal covered gold and orange repeats across four actual configurations | Boundary protection and indexed work; no measured quality gain is guaranteed |
| `02_chunk_granularity.gif` | Same query with 8/32/128-word windows and section-aware chunks; scores, context and gold omissions | Top-k 1 is an explicit diagnostic constraint |
| `03_document_hierarchy.gif` | Actual section/paragraph/sentence split decisions, hierarchy and final intervals versus fixed windows | Hierarchy display is schematic; decisions and offsets come from the splitter |
| `04_semantic_boundaries.gif` and `.html` | Sentence sequence, actual adjacent similarities/distances, thresholds, chunks and lengths; HTML controls change thresholds, limits and sentence windows | TF-IDF is lexical segmentation; distance-triggered and forced maximum-size boundaries differ |
| `05_chunk_embedding_space.html` | Rotate the shared PCA view; change query, strategy and top-k; inspect original-space ranks, scores, text and source IDs | One joint PCA fit for all strategies and queries; distorted 3D distances do not determine ranks |
| `06_semantic_dilution.gif` | Measured similarity and shared 2D trajectory as related or unrelated paragraphs are appended | No monotonicity is imposed; lexical results do not establish dense behavior |
| `07_parent_child_retrieval.gif` | Child hits, parent lookup, repeated parent references, unique parents and budget admission | Expansion can improve coverage while reducing precision or overflowing context |
| `08_metadata_filtering.gif` | Candidate counts and hits with version, date, group, department filters; separate heading enrichment | Eligibility is a simplified authorization simulation; parents are rechecked |
| `09_evidence_coverage.gif` | Incremental selected context, union coverage, missing gold, distractors and repeated body words across four strategies | Word position sets avoid double counting; unsupported recall is undefined |
| `10_chunking_heatmaps.png` and `.html` | Seven metrics over sizes 16/32/64/128/256 and overlap 0/10/20/30/50% | Actual 25-cell sweep; requested ratios are rounded down to integer overlap words |
| `11_overlap_amplification.png` and `.gif` | Exact finite indexed work at three lengths and three caps against the long-source approximation | Raw vector storage is a float32 384D estimate, not measured RAM or database storage |
| `12_chunking_tradeoffs.png` and `.html` | All 29 configurations; marker size is indexed vector count; non-dominated points consider recall, precision and amplification | Pareto dominance does not identify a universal optimum; no latency was measured |
| `13_end_to_end_pipeline.gif` | Fifteen stages using actual chunks, vector dimensions, candidates, child hits, parents and final context | Parsing is extraction of authored Markdown structure, not OCR/PDF parsing; final text is a generator input candidate |

Teal represents evidence, blue chunks, orange repetition, red missing evidence,
purple parents and gray ordinary/unselected content. The 3D geometry view uses
domain colors and strategy symbols, with a distinct query marker. Plotly JS is
embedded in each HTML; local native controls require no server or internet.

## Shared implementation and comparison policy

[chunking_lab.py](chunking_lab.py) reuses the analytical source-position metrics,
word-window stopping rule and whole-unit packer. It adds bounded structural
parents, recursive splitting, sentence-window distance grouping, metadata
eligibility and optional heading enrichment. [visualize_chunking.py](visualize_chunking.py)
renders actual outputs from that core rather than separate illustrative scores.

The experiment table uses one TF-IDF vocabulary/IDF fitted on the original nine
documents, English stopwords, smoothed IDF and L2 normalization. It holds top-k
at 3 and the **body-word cap at 160**, with current (`v2`), public documents
eligible. Index costs count the full indexed corpus, including ineligible
variants; eligibility restricts search and expansion. All strategies use exact
cosine and deterministic chunk-ID tie breaks. Zero scores are excluded without
claiming calibrated abstention. The geometry view deliberately displays all
versions without eligibility filtering, and ranks within each strategy.

Context packing follows hit order, deduplicates exact IDs, skips whole units
that do not fit and continues to later units. Overlapping units retain repeated
words, charged in full against the cap. Gold coverage uses unique
`(document_id, version, word_index)` positions. Query means include nine
answerable questions; empty-context precision is treated as zero for that mean.
The unsupported question has `null` recall, is excluded from recall means and
has a separate `unsupported_context_words` measurement. Equal caps do not imply
equal utilization. Word lengths are never labeled model token counts.

Recursive splitting descends through sections, paragraphs, sentences and word
fallbacks, packing small adjacent siblings within their parent. Semantic grouping
uses strict distance thresholds or interpolated percentiles. Minimum size is
soft at forced boundaries and the final tail; maximum size is a hard word cap
and can split a sentence. A zero vector has cosine zero by convention. The
punctuation-based sentence heuristic does not handle every abbreviation, OCR
artifact or language. Metadata titles are retained even when a child does not
include a heading's literal source words.

## Optional dense mode

```powershell
python -m pip install -e ".[dev,embeddings]"
# Explicit network preparation only if the pinned cache is not already present:
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --prepare-model
python 06-rag-semantic-search/82-rag-chunking-strategies/visualize_chunking.py --embedding dense --all --quick
```

The pinned model is `sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`: 384 dimensions and a 256-token
input contract. The default cache reuses the existing Day 78 model cache;
`--model-cache` changes it explicitly. Ordinary runs use `local_files_only=True`
and fail clearly if the model is absent. Initial preparation may download model
weights. No preparation or download occurs during a test or dashboard rerun.

For word chunks exceeding the model limit, the encoder constructs nonoverlapping
subwindows of at most 250 tokenizer IDs, decodes and checks their actual encoded
lengths including special tokens, averages their normalized embeddings, and
normalizes the mean. Oversized decoded windows fail explicitly. This avoids
silent truncation but is a **teaching aggregation policy**, not the model's
native long-document encoding. It changes long-input semantics. Dense and sparse
runs have separate records and separate PCA fits; their coordinates cannot be
compared directly. Cached text representations avoid repeat encoding.

## Optional local dashboard

```powershell
python -m streamlit run 06-rag-semantic-search/82-rag-chunking-strategies/chunking_dashboard.py --server.address=127.0.0.1 --server.fileWatcherType=none --browser.gatherUsageStats=false
```

[chunking_dashboard.py](chunking_dashboard.py) offers chunk strategy, cap,
overlap, boundary mode/threshold, sentence window, parent/child sizes, top-k,
context budget, query, version/group/department/date, enrichment and representation
controls. Four views expose source intervals and gold, current-view PCA,
boundary distances and parent references. Only the selected view is rendered.
The model/core resource is cached; encoding and bounded chunk caches are shared
across reruns. Changing a parameter recomputes the relevant result. The dashboard
PCA refits on the current view and is explicitly not comparable across reruns.

## Evidence and validation

Each run contains `results/run_record.json` with UTC date, corpus, questions,
configuration, dependency versions, source hashes, measurements and artifact
fingerprints. `results/chunking_experiments.csv` contains the 25 requested sweep
rows plus four additional strategy rows. `query_measurements.json` preserves
per-query window results; dilution and amplification have separate CSVs.
Full outputs remain ignored; a small inspected preview set may be versioned.

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/82-rag-chunking-strategies
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
git diff --check
```

[Numerical tests](tests/test_visual_core.py) cover source coverage, offsets,
caps, exact amplification, similarity agreement, eligibility and parent integrity,
set metrics, experimental rows and Pareto direction. [Export tests](tests/test_visual_exports.py)
generate real temporary GIF/PNG/HTML/CSV outputs. [App tests](tests/test_visual_app.py)
exercise Streamlit controls; they do not establish browser rendering or accessibility.

## Dated visual execution records — 2026-12-01

The final full TF-IDF gallery is the ignored run
`visualizations/full-2026-12-01-03/`, recorded at 14:48:04 UTC. It contains ten
GIFs, three PNGs, four standalone HTMLs, three CSVs, query details, a manifest
record and a local gallery index. Its 21 generated visual/data artifacts total
26,421,071 bytes, excluding the record and index. Earlier development runs stay
ignored and are not the recommended gallery. The final TF-IDF CSV is byte-identical
to the preceding inspected development sweep; rendering corrections did not
change its measurements.

**Executed hypothesis/configuration:** segmentation and context expansion can
change evidence admission and indexed work under a shared word cap. The 29
TF-IDF configurations and the separate 29 dense configurations use the
comparison policy above. Each sweep also records 250 per-query window results;
the four additional strategy rows are aggregate measurements. The original
analytical 138-word-corpus records remain separate and unchanged.

**Observed results:** TF-IDF mean evidence recall ranges from 0.000 to 0.888889
across the 29 configurations. At the 160-word cap, every 256-word setting has
zero annotated evidence in its admitted context. Some settings still admit
short irrelevant tail chunks; zero evidence recall does not imply zero returned
text. In the 16-word sweep, indexed words rise from 8,550 without overlap to
16,990 with 50% overlap. Recall does not increase monotonically with overlap.

The parent-child animation intentionally uses a separate illustrative setting:
8-word children, 96-word parents, top-k 2 and a 96-word cap. The actual hits have
recall 0.600 and precision 0.750; expansion yields recall 1.000 and precision
0.208333, increasing body length from 16 to 96 words. Two child references resolve
to one unique parent. The shared 3D TF-IDF PCA explains 13.481%, 11.522% and
8.835% of variance, totaling 33.838%; rankings remain in the full vector space.
In the dilution probe, query cosine changes from 0.553846 to 0.413122 with four
related additions and to 0.236461 with four unrelated additions. Those observed
decreases are specific to these authored texts and this representation.

The separate CPU dense run is
`visualizations/dense-2026-12-01-02/`. It executed all 29 configurations using
the already-cached pinned model, with no download. Mean evidence recall ranges
from 0.000 to 1.000. This is a synthetic diagnostic, not a validated model ranking.
The record identifies 108 unique encoded texts above the 256-token limit and a
maximum original length of 298 tokens including special tokens. Every decoded
subwindow sent to the encoder passed the 256-token check. The tokenizer emitted
a length warning while inspecting raw input IDs; that long raw sequence was
not sent directly to the encoder. Full dense galleries were not generated.

Observed runtime versions: Python 3.11.14, NumPy 2.4.6, pandas 3.1.1,
scikit-learn 1.9.1, Matplotlib 3.11.2, Plotly 6.9.0 and Pillow 12.3.0. The dense
run additionally records Sentence Transformers 5.7.0, PyTorch 2.15.0+cpu,
Transformers 5.15.1 and Hugging Face Hub 1.33.0. These are execution versions,
not a new dependency lock or requirements file.

**Interpretation candidates — author review required:** small-window overlap
can change which gold words survive retrieval while increasing indexed work;
whole-unit budgeting can erase evidence from a larger hit; parent expansion can
recover incomplete evidence at lower word precision. Sparse/dense differences
and the four non-dominated TF-IDF configurations do not establish a universal
winner. The corpus is templated, annotations are authored with the questions,
and no held-out or production evaluation supports generalization.

## Recommended README previews

The three selected candidates total **1,650,290 bytes**. Each was inspected and
deliberately unignored; all other outputs remain regenerable local artifacts.

- [01 sliding window](assets/01_sliding_window.gif): the clearest introduction to source offsets, stride and repeated indexing work.
- [07 parent-child retrieval](assets/07_parent_child_retrieval.gif): matched hits, recovered gold, deduplication and context precision in one trace.
- [10 measured heatmaps](assets/10_chunking_heatmaps.png): connects size, overlap, evidence and indexing work under one fixed cap.

The [preview manifest](assets/preview_manifest.json) records exact byte counts,
source filenames and SHA-256 hashes. No public link points into ignored galleries.

Automated validation and browser inspection are separate evidence types. The
topic test command passed 81 cases across four isolated files. After adding the
offline subset-cache regression case, the numerical file passed 34 cases:
82 distinct test cases were exercised across those overlapping runs, with no
test skips or warnings. Tests include real temporary exports and Streamlit
controls.

The final four offline HTMLs passed **27 real-browser checks** in local Chrome
158.0.8127.89, including actual threshold/percentile and word-limit changes,
sentence windows, original-space top-k, fixed PCA coordinates across queries,
camera rotation, measured heatmap cells, strategy legend toggles and current
axis-title rendering. The live Streamlit flow passed **14 browser checks**:
eligibility changes, parent view, tight/larger budgets, boundary chart,
undefined unsupported recall, lexical paraphrase miss, cached dense recovery
and dense 3D rendering. Both audits recorded zero JavaScript/console errors and
zero external HTTP requests. Canvas readback and software-WebGL `ReadPixels`
performance warnings were observed; they are rendering limits, not measured
retrieval latency. The local dashboard server was used only for validation.

Browser execution evidence is limited to the local inspected
flows and does not establish cross-browser, mobile, accessibility, GitHub
rendering, scientific validity or production behavior.

**Author review required** for annotations, experimental fairness and all
interpretations. This lab measures no generated-answer quality, hallucination
rate, production performance, managed-service cost or real authorization security.
