# Day 83 — Interactive retrieval laboratory

This separately requested visual phase extends the ten-document analytical study
with **100 fictional English retrieval units across ten domains** and twelve
fixed evaluation queries. It preserves the analytical source files and dated
[original diagnostic](notes.md). Results from these two populations must not be
combined into one comparison.

The lab explores how lexical evidence, semantic proximity, eligibility and
candidate budgets interact. All relevance labels are specified by the assistant
before scoring and remain **pending author review**. No real legislation,
proprietary document, external evaluation dataset or paid service is used.

## Run locally

Install the canonical dependencies from the repository root in an isolated
Python 3.11+ environment:

```powershell
python -m pip install -e ".[dev,embeddings]"
```

Base dependencies already include NumPy, pandas, Matplotlib, Pillow, SciPy,
scikit-learn and Plotly. No new framework or dependency declaration is needed.
The default model and cache are the same pinned MiniLM resources as the
[analytical example](README.md#run-from-the-repository-root). Prepare only when
needed, explicitly online:

```powershell
python 06-rag-semantic-search/83-retrieval-strategies/visualization_lab.py --prepare-model
```

Ordinary execution is local-only and fails clearly when the pinned cache is
missing. It never substitutes random vectors. From the topic directory:

```powershell
python visualization_lab.py
python visualization_lab.py --module all --quick
python visualization_lab.py --module dense --no-gif --show
python visualization_lab.py --module sparse
python visualization_lab.py --module bm25
python visualization_lab.py --module comparison
python visualization_lab.py --module hybrid
python visualization_lab.py --module rrf
python visualization_lab.py --module filtering
python visualization_lab.py --module starvation
python visualization_lab.py --module evaluation
python visualization_lab.py --module pipeline
```

All commands save by default; `--save` is an explicit synonym. `--quick` keeps
the same corpus and actual encoder, using 12 animation frames, 500 simulation
trials per cell and three warm timing repetitions instead of 30 frames, 5,000
trials and fifteen repetitions. `--no-gif` omits GIF exports. `--seed`, `--top-k`,
`--candidate-k` and `--output-dir` expose the principal configuration. Choose
an empty output directory: the CLI rejects nonempty directories to preserve
historical runs. Individual module commands still compute the shared dataset,
encoding and evaluation bundle, then render only the requested export group.

Open the generated `index.html` directly. It bundles Plotly and its data, needs
no server and supports query/module selection, strategy, top-k, depth, BM25
parameters, alpha, RRF constant, metadata and pre/post filtering. It displays
current eligible result text, metadata, raw scores, normalized scores and metrics.
The recorded evaluation panel stays frozen to its run; the metric strip and
result table always follow the current controls. A module-specific plot may
illustrate its named mechanism independently of the selected global strategy.

Alternative models require explicit `--embedding-model`, a matching immutable
40-character `--model-revision`, and a separate `--model-cache`. Prepare and run
with the same arguments. They still execute on CPU and reject overlong input.
The generic alternate-model path uses a shared `encode` method without prompts;
models requiring asymmetric prompts or routing need an explicit adaptation and
fresh validation. No multilingual model has been evaluated by merely providing
this configuration path.

## Sources and modules

| Source | Responsibility |
|---|---|
| [lab_data.py](lab_data.py) | Corpus, metadata, independent graded qrels and fixed development/reserved split |
| [lab_core.py](lab_core.py) | Eligibility, normalization, shared retrieval, graded metrics and seeded filtering simulations |
| [lab_render.py](lab_render.py) | Bounded PNG/GIF exports and the bundled offline gallery |
| [lab_ui.js](lab_ui.js) | Browser controls and a numerical companion checked against Python |
| [visualization_lab.py](visualization_lab.py) | Model/cache contract, real encoding, document-fit PCA, measurement and CLI |
| [tests/test_visual_lab.py](tests/test_visual_lab.py) | Numerical, relevance-denominator and eligibility invariants |
| [tests/test_visual_exports.py](tests/test_visual_exports.py) | Actual temporary image and offline HTML exports |

Python retrieval reuses BM25, cosine, deterministic ranking and RRF from
[from_scratch.py](from_scratch.py). The browser consumes the fixed original-space
cosine arrays and corpus term counts. Its small JavaScript numerical companion
allows offline changes to BM25/fusion parameters; browser validation compares its
results with Python. PCA is fitted once on document embeddings and then applied
to queries. Neither Python nor the browser retrieves neighbors from the projection.

| Group | Learning question and exports |
|---|---|
| 01 Dense | Which neighbors are admitted in original space? Rotatable PCA 3D, scored ranking PNG and staged retrieval GIF |
| 02 Sparse | How do terms activate postings? Binary/raw TF matrices, smoothed TF-IDF, vocabulary IDF, tokenizer contrast and inverted-index GIF |
| 03 BM25 | How do saturation, length and rarity contribute? k1/asymptote curves, b comparison, IDF curve, adjustable 3D factor surface and additive scoring GIF |
| 04 Comparison | Where do lexical and dense signals disagree? Query-selectable landscape, synchronized raw-rank chart and query-cycling GIF |
| 05 Weighted fusion | When do weighted scores cross? Adjustable alpha, stacked contributions, line crossovers and moving rank bars |
| 06 RRF | How do rank position, absence, agreement and depth contribute? Stacked rank contributions, c curves, fusion comparison and staged scoring flow |
| 07 Filtering | Which close neighbors are ineligible? Metadata-aware 3D, pre/post controls and depth-sweep GIF with final IDs |
| 08 Starvation | When does post-filtering underfill? Analytical expectation/probability heatmaps, binomial surface and independent versus rank-correlated Monte Carlo |
| 09 Evaluation | Do candidate coverage and final ordering agree? Executed CSVs, per-query heatmap, aggregate metrics, top-k/depth/alpha curves and timing distributions |
| 10 Pipeline | Where do IDs enter or leave? Actual candidate counts/IDs through retrieval, with reranking and generation visibly conceptual |

Each chart includes its interpretation boundary. The interactive 3D query is a
red diamond with “★ Query” text because Plotly's 3D scatter lacks a star marker;
the Matplotlib GIF uses a star. Projection can distort distances, neighborhoods
and apparent topic clusters. Normalized scores are not calibrated probabilities.

## Data, eligibility and evaluation conventions

Ten domains each have canonical, paraphrased, keyword-inventory, short, long,
repeated-keyword, near-duplicate and ineligible variants. Metadata includes topic,
tenant, jurisdiction, type, year and status. The normal policy yields 70 eligible
units. Query constraints are mandatory and override a conflicting document-type
choice in the interface. All final returned IDs pass the complete policy; the
unrestricted intermediate pool exists only to demonstrate post-filter loss.

Binary relevance uses positive grades. Graded nDCG uses gains $2^{grade}-1$,
discount $\log_2(rank+1)$ and an ideal ranking over all eligible documents.
Precision has requested k as denominator; recall and candidate coverage use
all relevant eligible IDs. RR@k is per query; MRR@k averages RR@k over queries
with positive eligible qrels. Empty-positive queries keep zero precision and
undefined recall, hit, RR, nDCG and coverage, stored as null and excluded from
answerable means. Returned counts remain visible. Retrieval does not abstain.

BM25 uses full-corpus IDF and positive-score lexical candidates. Weighted scores
normalize both branches on all eligible documents, assigning zero to constant
arrays; only the union of depth-limited branch candidates can be admitted.
Ineligible points may fall outside [0,1] in diagnostic plots because normalization
is not refitted to them. Pre/post comparisons keep this normalization population
and the underlying raw scores fixed. Post-filtering retrieves unrestricted
depth-L branch lists, fuses them, removes ineligible IDs and returns up to K.

The six development queries select alpha from 0/.25/.5/.75/1 and c from
1/10/30/60/100 by mean nDCG@k, resolving ties by the first grid value. k1, b and
candidate depth are not tuned. The six reserved queries include one unsupported
request; five contribute to answerable aggregate metrics. Sensitivity curves on
reserved queries are diagnostics and do not select another configuration.
The `rrf` and `hybrid-pre` rows deliberately use the same eligible RRF algorithm;
their equality is a control rather than two independent methods.

Timed samples follow two warm-ups per query/strategy. They include original-space
cosine, exhaustive BM25, normalization, ranking/fusion and metric bookkeeping.
The educational implementation computes shared dense/sparse diagnostic views
even for single-branch outputs, so these distributions are **not optimized engine
comparisons**. Loading and one batch embedding pass are recorded separately in
seconds. These are local CPU observations, not serving latency or cost evidence.
ANN recall is not computed because search is exact.

## Analytical models and simulations

The BM25 surface excludes IDF and evaluates the TF/length factor directly.
The independence model uses $E[X]=Lp$ and
$P(X\ge K)=\operatorname{BinomialSF}(K-1;L,p)$.
Monte Carlo uses seeded Bernoulli/binomial draws and reports observed means,
success frequencies and Monte Carlo standard errors separately from theory.

The second model makes eligibility less likely near the first ranks of a fixed
100-position population while retaining mean probability p across that population.
It models rank-dependent independent Bernoulli trials, not document interactions
or an actual ANN execution plan. Its top-L count is not Binomial(L,p).
The simulation does not assign semantic relevance; success means enough eligible
documents. It cannot establish evidence sufficiency or answer groundedness.

## Executed records — December 1, 2026

Codex executed a quick all-module run and a full all-module run on Windows x64
using the existing pinned local MiniLM cache. No model download or fallback was
performed. The full run used Python 3.11.14, NumPy 2.4.6, pandas 3.1.1,
Matplotlib 3.11.2, Pillow 12.3.0, scikit-learn 1.9.1, Plotly 6.9.0,
SciPy 1.17.1, Sentence Transformers 5.7.0, PyTorch 2.15.0+cpu and Transformers
5.15.1. The longest input was 167 tokens, below the 256-token limit.

**Hypothesis:** lexical and semantic evidence can complement or harm each other;
candidate coverage does not determine final ranking quality; rank-correlated
eligibility can invalidate an independent binomial expectation.

**Full configuration:** seed 83, CPU eager attention, one PyTorch thread, 100
documents, twelve queries, normal policy with 70 eligible documents, final K=5,
branch depth 15, k1=1.5, b=.75. Six development queries selected alpha=.75 and
c=10. Interactive controls and explanatory animations start at alpha=.5/c=60;
the measured evaluation panel explicitly uses the development-selected settings.

The full record was created at `2026-12-01T17:10:01.899743+00:00` under the
ignored `outputs/visual-full-2026-12-01-01/`. Its fixture SHA-256 is
`b76651c30c0bb9e0ba2718f0855a9f99d800d35585a9adeded274da7b4aee0b3`.
The bundle stores actual per-query results, independent qrels, exact source
hashes, PCA explained variance, timing samples and simulation observations.

**Results:** mean metrics across the five answerable reserved queries. All
strategies returned five documents per query at this configuration. Hit rate
and MRR@5 were 1.0 for each strategy; these alone hide differences in coverage
and graded ordering.

| Strategy | P@5 | Recall@5 | nDCG@5 | Candidate coverage |
|---|---:|---:|---:|---:|
| Dense | 1.000 | 0.900 | 0.927 | 1.000 |
| BM25 | 0.680 | 0.620 | 0.687 | 0.800 |
| Weighted union | 0.960 | 0.867 | 0.892 | 1.000 |
| RRF | 0.800 | 0.727 | 0.782 | 1.000 |
| Hybrid pre-filter | 0.800 | 0.727 | 0.782 | 1.000 |
| Hybrid post-filter | 0.840 | 0.760 | 0.805 | 1.000 |

The unsupported Q12 still returned five documents with zero precision and
undefined positive-label metrics. None of these strategies implements abstention.
For identifier Q07, dense Recall@5 was 1.0 and BM25 0.8; Q08 showed the same
recall values. **This fixture does not demonstrate a lexical win on identifiers.**
Its keyword inventory/repetition and analyzer choices matter; no expected sparse
advantage is reported as an observed result. Tokenizer splitting/preservation is
demonstrated directly, without changing qrels to favor a retriever.

At p=.25, L=20 and K=5, the independent model predicted mean count 5.0 and
success probability .585158. Across 5,000 trials, observed mean count was 4.9686
and success frequency .578 (Monte Carlo SE .006985). The rank-correlated model
had expected count 1.767677, observed mean 1.8106 and success frequency .026.
The two models deliberately have different top-L eligibility propensities;
this is a model-assumption diagnostic, not evidence of ANN performance.

One local model load took 11.954 seconds and the 112-text batch embedding pass
2.446 seconds. Warm scored-pipeline distributions are retained in the latency
CSV and plot with fifteen samples per query/strategy after two warm-ups. These
observations include the shared diagnostic path and cannot rank production
engines by efficiency.

**Interpretation candidates — author review required:** dense-only had the
strongest aggregate final metrics in this fixture. Fusion did not improve them,
even when its candidate union covered all judged relevant documents. Post-filtered
RRF happened to have higher final recall than pre-filtered RRF at depth 15;
changed ranks/consensus can improve ordering while lower depths still risk
underfill. No universally preferred filtering or retrieval policy follows.

**Limitations:** five answerable reserved queries, assistant-authored relevance,
shared templates and near-duplicates, no confidence claim about retrieval quality,
no multilingual evaluation, production access-control implementation, reranker,
LLM or answer-quality benchmark. The reserved split separates parameter selection
from reporting but is not an independent real-world query population.

The full run generated 10 GIFs, 23 PNGs, one HTML, four CSVs, a JSON bundle,
normalized embeddings and a manifest: 41 files totaling 8,859,725 bytes. Identical
animation frames are coalesced by Pillow while preserving stage durations;
30 requested frames need not mean 30 stored frames. The initial quick directory
is retained as a separate exploratory record.

After inspecting the default filtering animation, Codex ran the `filtering`
module separately with the renderer's explicitly labeled **year ≥ 2024**
demonstration policy. That narrows the eligible population to 30 documents and
makes result starvation visible at small candidate depths. Its record is under
`outputs/visual-filtering-2026-12-01-02/`; the earlier full record and default-policy
assets remain unchanged. The selected filtering preview comes from this second
run; the aggregate table above continues to describe the first full run only.

Browser review of the full gallery used Chrome 158.0.8127.89 on Windows,
offline with software WebGL. It passed 479 assertions, including 66 Python/browser
scenario comparisons of IDs, candidate lists, score normalization and metrics;
ten module render checks; keyboard BM25-surface updates; simulation-probability
selection; and actual 3D camera dragging. No JavaScript/console errors or external
HTTP requests were observed. One Canvas2D readback warning and four WebGL
ReadPixels performance warnings were recorded. This is local interaction
evidence, not native-GPU or cross-browser validation.

Initial attempts to run the Playwright CLI could not write its default profile
outside the workspace. Browser checks subsequently used the cached Playwright
library with an explicit workspace profile. An early Python syntax error and
an interpreter path invoked from the wrong directory were corrected before
the successful runs; neither is presented as a successful check.

A final browser review reproduced an invalid year interval being silently treated
as an empty eligible set. The UI now reports the invalid range, clears returned
context IDs and recovers after correction. The current HTML was regenerated
from the preserved full-run bundle under `outputs/visual-gallery-2026-12-01-03/`;
`derivation.json` records its source-bundle and UI hashes. This was an HTML-only
refresh, with no new embeddings, simulations or latency measurements.

That refreshed gallery passed **482 browser assertions**, including all 66
Python/browser scenarios again plus explicit invalid-range reporting, cleared
context and recovery. It retained zero JavaScript/console errors and external
requests, with the same five Canvas/WebGL performance warnings. The initial
479-assertion report remains preserved separately. New normal CLI runs use this
corrected UI automatically.

Final scoped Python verification passed **70 tests in three isolated files**:
47 analytical/model tests, 22 visual-core tests and one real-export test. There
were no skips or test warnings. Repository syntax parsed 634 Python files;
internal links, JavaScript syntax, dependency compatibility for 103 packages and
`git diff --check` were also checked. Git emitted only its existing LF/CRLF
normalization notices. Preview hashes and source bytes matched their manifest;
all 33 original image exports were decoded. CSVs contained 72 evaluation rows,
1,080 timing samples, 480 sensitivity rows and 25 simulation cells in the full
record. These checks do not constitute a complete curriculum/CI execution.

## Selected public previews

All six candidates were decoded and technically inspected; representative GIF
states were reviewed visually. They total **1,013,270 bytes**, within the repository
preview budgets. Originals were copied byte-for-byte without lossy re-encoding.
Pillow already coalesces identical frames in the original exports.

| Preview | Learning question | Bytes |
|---|---|---:|
| [Dense retrieval](assets/01_dense_retrieval.gif) | How does original-space search map into a fixed PCA view? | 112,135 |
| [BM25 foundations](assets/03_bm25_foundations.png) | How do saturation and length normalization differ? | 110,669 |
| [Weighted rank motion](assets/05_hybrid_ranking_animation.gif) | Which candidates overtake each other as alpha changes? | 550,388 |
| [RRF flow](assets/06_rrf_ranking_flow.gif) | Where do separate reciprocal-rank contributions enter? | 86,737 |
| [Filtering depth](assets/07_pre_vs_post_filtering.gif) | How does year-constrained post-filtering underfill? | 106,940 |
| [Measured evaluation](assets/09_retrieval_evaluation.png) | Which final metrics differ despite perfect hit rate/MRR? | 46,401 |

The [manifest](assets/preview_manifest.json) records each source run, hash,
dimensions, stored frame count and playback duration. Five previews originate
from the first full run; filtering originates from the second module-only run.
For Q01 with year ≥ 2024, L=1 returned one pre-filtered candidate and zero
post-filtered candidates; at L=9 the counts were five versus two. Scores were
held fixed while filtering and depth changed. The normal-policy aggregate table
is a separate comparison and must not be used as this restrictive-filter result.

**Author review required:** synthetic relevance labels, interpretation candidates,
and the final choice of public previews. Technical inspection and local automated
success do not constitute the author's approval or permission to publish.

## Output and verification policy

Each fresh output directory stores `bundle.json`, normalized embeddings in
`embeddings.npz`, evaluation/latency/sensitivity/simulation CSVs, `index.html`,
PNG/GIF exports and a SHA-256 manifest. Full galleries, caches and measurement
records stay ignored. Selected public previews have a separate bounded allowlist;
the full output directory is not a public documentation link.

From the repository root:

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/83-retrieval-strategies
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
git diff --check
```

Browser verification is separate from Python tests, image decoding and author
interpretation review. It must exercise actual controls and 3D interaction,
compare numerical outputs with Python, and inspect console errors and external
requests. Local checks do not establish clean Linux CI, cross-browser behavior,
complete accessibility, native-GPU performance, GitHub rendering or production
authorization. Synthetic template overlap and a tiny reserved query set preclude
general retrieval conclusions, even when the numbers favor a strategy.
