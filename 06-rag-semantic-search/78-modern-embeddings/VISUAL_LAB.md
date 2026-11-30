# Modern embeddings: visual laboratory

[Topic overview](README.md) · [Analytical record](notes.md) · [Corpus and provisional judgments](visual_data.py)

This separate visual phase connects calculated geometry to real sentence-model
outputs. It does not turn the earlier seven-document study into a benchmark.
The visual corpus contains **48 synthetic English sentences**, eight manually
assigned categories, 12 semantic probes and eight judged queries. Judgments
are provisional demonstration labels authored during implementation, requiring
author review. The corpus includes paraphrases, negation, identifiers and topical
distractors. No private dataset, paid API, GPU or cloud account is required.

## Install and run

Use the canonical [project extras](../../pyproject.toml), stable Python 3.11+ and
commands from the repository root. This phase uses existing NumPy, scikit-learn,
Matplotlib, Pillow, Plotly, Torch, Sentence Transformers and Streamlit dependencies.
No per-topic requirements file or new framework is needed.

```powershell
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,nlp,embeddings]"
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --prepare-model
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --list
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --all --quick
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --all
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --all --skip-model
```

`--prepare-model` is the explicit online step. It prepares the pinned sentence
encoder and the optional MiniLM cross-encoder reranker, each about 90 MB of
weights plus small tokenizer/configuration files. Both use Apache-2.0 weights,
kept in the ignored topic-local `outputs/model-cache/`. Normal execution uses
local files only; missing resources fail rather than initiating a download.

```powershell
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --demo geometry
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --demo normalization
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --demo semantic-space
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --demo contrastive-learning
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --demo concentration
python 06-rag-semantic-search/78-modern-embeddings/visualizations.py --demo semantic-search
python -m streamlit run 06-rag-semantic-search/78-modern-embeddings/app.py --server.address=127.0.0.1 --server.fileWatcherType=none
```

Multiple `--demo` arguments can be supplied. Available controls include
`--seed`, `--samples`, `--frames`, `--fps`, `--resolution` (DPI), `--top-k`,
`--model`, `--model-revision` and `--output-dir`. Relative output paths resolve
against the topic directory. A run requires a **new directory** to protect
historical records. Default outputs have unique UTC timestamps and a local
`index.html` gallery. HTMLs contain Plotly.js and support offline viewing.

| Configuration | Quick default | Full default |
|---|---:|---:|
| Seed | 78 | 78 |
| Independent random pairs per dimension | 1,500 | 10,000 |
| Animation frame budget | 15 | 36 |
| Raster DPI | 72 | 96 |
| Nominal FPS | 8 | 8 |
| Contrastive SGD steps | 60 | 180 |
| Top K | 5 | 5 |
| Anisotropy population/dimension | 256/32 | 256/32 |

The fixed concentration sweep has nine dimension states, and token pooling has
one state per included token. Pauses duplicate or extend actual states rather
than inventing intermediate model outputs. FPS is nominal: first/final GIF
frames deliberately pause for reading. Synthetic calculations and model
inference are serial, CPU-compatible and bounded. Agg is used for raster exports.
Independent random-vector batches contain at most 256 pairs to bound memory.
The local launch command disables source watching: the installed Streamlit
watcher otherwise introspects Transformers' lazy vision modules and logs
missing optional vision dependencies unrelated to this text-only app. Restart
the app after source edits with this flag; no global setting is changed and
inference/model exceptions are still reported.

`--skip-model` executes geometry, 3D geometry, surfaces, normalization, metric
ranking, actual synthetic contrastive optimization, concentration, anisotropy
and engineering estimates. It omits the six experiments needing pretrained
models, and records their names as skipped. Torch is still needed for synthetic SGD.

The default encoder revision remains
`sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
Its chain is Transformer → mean Pooling → Normalize, 384D and 256 tokens.
Reranking uses
`cross-encoder/ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a`.
Local cache keys include text, model/revision and package versions. A custom
prepared encoder requires an explicit revision and local compatible files;
the pooling equivalence demonstration intentionally supports only the documented
default module chain. Custom representations are not silently mixed with the
default cached embeddings.

## Fifteen questions and how to read the outputs

Every experiment is marked as analytical, synthetic, real model output or
architecture near its figure. These categories describe evidence, not quality.

1. **Direction versus magnitude — analytical.** `01_cosine_similarity_*`
   keeps A=(1,0), with B orange and A blue. Cartesian x/y axes, unit circle,
   angular arc and green projection accompany actual coordinates and scores.
   Change angle and positive magnitude independently, then normalize B. Cosine
   remains unchanged under positive radial scaling; dot and endpoint distance
   can change. This does not establish relevance or behavior at a zero norm.
2. **Three-dimensional vectors — analytical.** `02_vector_geometry_3d.html`
   shows a transparent unit sphere, reference, fixed candidate, movable candidate,
   projection and endpoint-distance segment. Change azimuth, elevation and
   magnitude, or rotate the camera. The numeric angular relationship is to A,
   not the camera. The same inner-product identities extend to any dimension;
   3D does not fully represent a learned 384D embedding space.
3. **Metric surfaces — analytical.** Four `03_*_surface.html` files use angle
   in degrees on x, original positive radius on y and the named metric on z.
   The checkbox switches to unit vectors; the GIF interpolates effective radius
   toward one. Cosine surfaces do not depend on radius, while raw dot/Euclidean
   surfaces do. Axis meaning remains fixed; these are formulas, not simulations
   of encoder quality or measured search latency.
4. **Radial normalization — synthetic.** `04_l2_normalization.gif` and
   `04_unit_sphere_interactive.html` move seven actual vectors radially to the
   unit sphere. Labels show each norm, and the interactive slider exposes α.
   `04_normalization_vector_field.png` plots the displacement v/||v||−v in a 2D
   slice, excluding zero. Directions and cosine remain fixed. Normalization
   neither standardizes individual features nor removes anisotropy.
5. **Exact ranking equivalence — synthetic/analytical.** `05_ranking_*` uses
   the original four-vector control and recomputes scores during normalization.
   Colors track candidate identity, not relevance; cosine/dot maximize and
   Euclidean minimizes. `05_metric_relationships.png` displays the unit-vector
   identity and its score transformations. Exact ties preserve input order;
   near ties and approximate-index candidates can differ.
6. **Real semantic space — model output.** `06_semantic_embedding_*` uses
   48 real encoder vectors from synthetic text. Axes are document-fitted PCs;
   titles display explained variance and colors are manual categories. The
   PNG includes document IDs; HTML hover includes text, category, norm,
   original dimension and coordinates. The GIF rotates only the camera. Compare
   selected original/PCA pair scores in the run record: visible proximity is
   not a replacement for full-dimensional retrieval or discovered category labels.
7. **Similarity, negation and context — model output.** `07_*` contains a
   complete annotated 12×12 original-space cosine heatmap, full-text hover,
   ranked distinct pairs and an independently fitted 3D probe PCA. Heatmap colors
   encode cosine from −1 to 1. Inspect the actual negation, bank-sense and article
   scores before proposing explanations. Semantic/topic similarity, answering a
   query, logical equivalence, entailment and factual truth are different claims.
8. **Contextual tokens and pooling — model output.** `08_*` extracts actual
   backbone hidden states on a padded two-sentence batch. Heatmap rows show token,
   ID and mask; columns show 24 selected hidden dimensions. The GIF accumulates
   only included tokens. The comparison includes unmasked padding contamination
   and error against the complete Sentence Transformers output after Normalize.
   The lookup embeddings are extracted separately; contextual states are not
   the original lookup table. This experiment does not implement encoder training.
9. **Contrastive optimization — synthetic.** `09_*` runs real float64 CPU SGD
   on six learnable 3D vectors with a three-anchor InfoNCE objective. Blue anchors
   pair with orange positives; green lines are positives, magenta dashed lines
   mark A1/P2, an initially hard negative, and gray marks another negative. The
   animation follows actual stored optimizer states. Three temperatures share
   the same initial coordinates, optimizer and step budget. Loss, positive,
   negative and hard-negative curves show what actually changed. Directly
   optimizing vectors does not reproduce Transformer training or establish a
   universally optimal temperature.
10. **Concentration — synthetic.** `10_*` samples independent Gaussian vectors,
    normalizes them and calculates pairwise cosine for dimensions 2, 3, 8, 32,
    128, 384, 768, 1536 and 3072. All histogram boundaries and animation axes
    are shared. The log-log chart compares empirical SD to 1/√d; the JSON
    retains mean, variance and SD. The dimension selector shows measured density.
    This isotropic random-direction model does not describe every trained encoder.
11. **Anisotropy and hubness — synthetic.** `11_*` compares identical Gaussian
    draws before/after adding a common direction and normalizing both conditions.
    n, d and k match; self-matches are excluded. Original-space mean cosine,
    shared-bin distributions, centered PCA ratios, neighbor counts and count
    skewness are measured. 3D views use separate PCA bases and color by neighbor
    occurrence count. A common direction can remain after normalization; this
    synthetic result is not a diagnosis of the real encoder or every source of hubness.
12. **Semantic search — model output.** `12_*` uses original-dimensional cosine
    for rank, threshold and top K, with optional manual-category filtering.
    Documents are gray, the query blue and retrieved documents orange. Connection
    lines identify returned IDs, not nearest projected distances. PCA is fit only
    on documents and then transforms queries. Static HTML supports listed
    precomputed queries only; `app.py` accepts arbitrary text with real local
    inference and reports projected/original ranking disagreement. No arbitrary
    inference is simulated in the static page, and similarity thresholds are uncalibrated.
13. **Dense versus sparse — model/lexical output.** `13_*` compares TF-IDF and
    dense components, dimension, zero fraction, norms and nonzero-value
    distributions on the same corpus. Side-by-side rankings and Precision/Recall@K
    use explicit provisional query judgments. RRF combines ranks with constant
    60; it does not average incompatible score scales. These authored probes
    support error inspection, not a held-out model-selection benchmark or universal winner.
14. **Bi-encoder versus cross-encoder — architecture/model output.**
    `14_biencoder_vs_crossencoder.png` separates offline document encoding,
    online query search and joint scoring of candidates. The GIF transitions
    between actual retrieved and reranked endpoint positions; interpolation is
    presentation, not training. The HTML includes dense rank, cosine, raw joint
    model logit and final rank. Identity activation keeps logits uncalibrated.
    The candidate set is fixed: reranking cannot recover absent documents.
15. **Engineering arithmetic — analytical.** `15_*` estimates raw storage via
    N×d×bytes for float32/float16/int8, with decimal GB and binary GiB displayed
    separately. The second surface estimates exhaustive component multiplications
    N×d per query. Indexes, metadata, replicas, quantization metadata and system
    overhead are excluded. These are formulas, not measured RAM, throughput,
    latency, quantization quality or ANN recall.

## Calculation and validation contracts

Reusable math stays in [visual_core.py](visual_core.py) and the existing
[from_scratch.py](from_scratch.py). [visual_html.py](visual_html.py) and
[visual_render.py](visual_render.py) render the calculated states;
[visualizations.py](visualizations.py) owns the serial CLI, gallery and unique
execution record. [app.py](app.py) caches the encoder and document PCA, and
keeps live-query submission separate from cheap filter changes.

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/78-modern-embeddings
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

Tests include the existing numerical contracts plus radial invariance,
independent concentration theory, self-exclusion, occurrence totals, actual SGD
reproducibility, precision/recall denominators, RRF permutations, document-only
PCA query transformation, actual masked pooling equivalence, real temporary
GIF/HTML exports, CLI bounds/history protection and live-query AppTest behavior.
Neither rendering nor test success grants author interpretation approval.

## Execution and preview review record

Three separate local runs completed on 2026-11-30; their manifests and galleries
remain ignored and are not linked as public assets:

| Local output directory | Actual scope | Visual artifacts | Artifact bytes |
|---|---|---|---:|
| `outputs/visual-20261130-quick-01` | All 15 groups; 1,500 pairs/dimension, 15-frame budget, 72 DPI, 60 SGD steps | 10 GIF, 16 PNG, 20 HTML | 102,490,488 |
| `outputs/visual-20261130-full-01` | All 15 groups; 10,000 pairs/dimension, 36-frame budget, 96 DPI, 180 SGD steps | 10 GIF, 16 PNG, 20 HTML | 111,249,689 |
| `outputs/visual-20261130-skip-model-01` | Nine model-independent groups in quick mode; six model groups explicitly skipped | 6 GIF, 9 PNG, 13 HTML | 67,224,606 |

Artifact totals exclude each small execution manifest and gallery. The final
full visual exports total about 106.10 MiB. Offline HTMLs bundle their runtime,
which dominates the complete local gallery size. They remain regenerable
local artifacts; they are not all public preview candidates.

Environment: Windows, Python 3.11.14, NumPy 2.4.6, scikit-learn 1.9.1,
Matplotlib 3.11.2, Pillow 12.3.0, Plotly 6.9.0, Torch 2.15.0+cpu,
Sentence Transformers 5.7.0 and Transformers 5.15.1. The quick run used the
deprecated `tokenize` alias; the final run uses `preprocess`, after inspecting
the installed implementation. Historical manifests and outputs were preserved.

### Measured results and pending interpretations

The hypotheses were defined by the experiment questions and mathematical
contracts above; the CLI retains explicit hypotheses in new records. These
new visual runs are distinct from the analytical seven-document example.

| Experiment | Observed local result | Interpretation candidate — author review required | Limitation |
|---|---|---|---|
| Real corpus/PCA | 48×384 embeddings; first three variance ratios 0.098204, 0.083738, 0.073194; total 25.51% | Three components lose substantial information in this fixture | Manual categories, one encoder, no discovered-cluster claim |
| Pair probes | Deadline assertion/negation cosine 0.869728; Article 112/113 cosine 0.964038 | High geometric similarity here does not separate these meaning/identifier changes | Selected synthetic probes, not entailment or legal evaluation |
| Projection comparison | D07/D08 original cosine 0.813463; centered 3D PCA cosine 0.998130 | A visually aligned projection can exaggerate angular similarity | PCA centers the origin as well as dropping components; projected cosine is not the retrieval metric |
| Contextual pooling | Manual masked mean plus Normalize differed from Sentence Transformers by at most 7.119921e-8 | The documented three-module chain is reproduced numerically on this padded batch | Two sentences; selected hidden dimensions shown; not every pooling architecture |
| Matched anisotropy | Mean off-diagonal cosine −0.001465 versus 0.901026; neighbor-count skew 0.326458 versus 1.908504; maxima 12 versus 30 | A shared dominant direction survives unit normalization and changes this fixture's neighbor occurrences | Same 256 draws, d=32, k=5; not a diagnosis of trained embeddings |
| Concentration | At d=2, empirical SD 0.705630 versus theory 0.707107; at d=3072, 0.017880 versus 0.018042 | The observed narrowing is consistent with independent isotropic directions | 10,000 pairs/dimension; finite Monte Carlo error; trained vectors need not be isotropic |
| Reranking | Dense D08,D07,D12,D10,D01 became D08,D07,D10,D12,D01 | Joint scoring changes order inside the same retrieved set | Five candidates, one synthetic query; logits are not probabilities and missing documents stay absent |

The complete 12×12 probe matrix and all eight provisional-query metric records
are in the local full manifest. Binary relevance is explicitly authored and
pending review. Dense/TF-IDF/RRF comparisons are controlled demonstrations;
no method is declared a general winner. The original analytical study still
has no author-approved relevance judgments.

Matched synthetic SGD used 180 steps, learning rate 0.08 and identical initial
six-vector coordinates:

| Temperature | Initial InfoNCE | Final InfoNCE | Final mean positive cosine | Final hard-negative cosine |
|---:|---:|---:|---:|---:|
| 0.05 | 1.344909 | 0.000336 | 0.943079 | 0.619816 |
| 0.20 | 0.532676 | 0.005382 | 0.977775 | −0.043128 |
| 0.80 | 0.638547 | 0.271255 | 0.999823 | −0.388786 |

**Interpretation candidate — author review required:** loss scale and geometric
separation respond differently to temperature in this direct-vector setup.
Comparing final loss across temperatures does not identify the best retrieval
temperature. These are actual SGD updates, not manually specified endpoints,
and they do not train or benchmark a Transformer.

### Selected preview candidates

First/middle/final GIF frames, the final PCA/heatmap and a contact sheet of all
16 full-run PNGs were inspected locally. Six files were copied byte-for-byte
from the final run into `assets/`, deliberately unignored and verified as Git
candidates. This is review preparation, not author approval or publication.

| Candidate | Actual bytes | Technical question / curation decision |
|---|---:|---|
| [Cosine geometry](assets/01_cosine_similarity_geometry.gif) | 833,347 | Angle versus magnitude, with calculated score annotations; inline |
| [L2 normalization](assets/04_l2_normalization.gif) | 1,565,362 | Radial motion, vector directions and original/current norm table; linked |
| [Real 2D PCA](assets/06_semantic_embedding_space_2d.png) | 60,386 | Actual encoder geometry, manual labels and retained variance; inline |
| [Semantic probe heatmap](assets/07_semantic_similarity_heatmap.png) | 104,200 | Actual original-space similarities for negation, identifiers and paraphrases; inline |
| [Contrastive SGD](assets/09_contrastive_learning.gif) | 1,929,512 | Actual trajectory alongside matched-temperature loss curves; linked |
| [Concentration](assets/10_similarity_concentration.gif) | 166,831 | Same bins/axes across all nine dimensions; linked |

Selection total: **4,659,638 bytes (4.44 MiB)**. Inline total: **997,933 bytes**,
below the 3 MiB target; the whole set stays below the 6 MiB target. The
normalization and contrastive GIFs exceed the default 1 MiB individual target.
Those exceptions preserve legible norm tables, synchronized optimizer/loss
panels and 36 sampled states at full resolution. Their learning questions
require motion; the small PNGs serve different questions. No unverified
compression or altered playback is claimed. Large surfaces, rotation GIF,
supplementary images and all 20 offline HTMLs remain ignored.

### Browser and runtime evidence

The 20 final offline HTMLs were exercised in headless Chrome with software
WebGL: **37 checks passed**, including angle/magnitude/normalization, 3D camera
rotation, all four surfaces, the unit-sphere slider, real corpus/probe contents,
actual optimization playback, dimension selection, precomputed search filters,
threshold exhaustion and storage precision. There were zero JavaScript/console
errors and zero external HTTP requests. The successful audit recorded 13
Canvas2D readback advisory warnings. An earlier attempt exposed an exact-label
selector issue in the audit harness; it was corrected using the observed
combobox accessible name and the audit was repeated.

The app's `AppTest` checks real query submission, category filtering, an empty
threshold result and blank input. A running loopback server was also inspected
through the installed Streamlit agent OpenAPI and four actual interactions:
an arbitrary bread query, Cooking/top-2 filtering, threshold=1 exhaustion and
blank-query rejection. All reached `ready` without app exceptions. The first
server run exposed watcher introspection of optional vision imports; the
documented watcher-disabled launch avoids that unrelated traversal. Type
checking the app with `ty` passed after explicitly handling an optional text
input return value. The type-check tool ran separately from runtime dependencies.

The running app also passed **eight browser checks** for arbitrary query
submission, the 48-document 3D scene, original-space score hover, visible count,
projection disagreement diagnostic and blank-input rejection. No JavaScript/
console errors or external HTTP requests occurred; three Canvas2D/software-WebGL
readback advisories were recorded. The loopback server and both browser test
sessions are stopped after validation; launching the app remains a manual command.

These are inspected local desktop flows. No cross-browser, mobile, accessibility
audit, hardware GPU, GitHub math/image rendering, deployment, production load
or scientific author approval is claimed.

Final focused verification executed with the repository's stable interpreter:
`python scripts/validate_repo.py tests --scope
06-rag-semantic-search/78-modern-embeddings` passed **56 cases across four
isolated files**, with no skips, deselections or pytest warnings. Syntax parsing
passed for 587 public Python files, internal links for 2,212 links in 355 Markdown
files, and `git diff --check` passed. Explicit-interpreter offline `uv pip check`
reported 102 compatible installed packages. This was the full Day 78 topic
scope, not a full-curriculum or executed GitHub Actions run. Custom nondefault
encoders and multilingual quality were not evaluated.

A new ignored consolidated review record retains explicit hypotheses,
configuration, results, interpretation candidates and limitations for all 15
groups, plus preview hashes and browser evidence. It references the full
manifest by hash and does not rewrite historical records. The private raw-study
source retained its original SHA-256; no LinkedIn draft was edited.

### Proposed root README update — pending author approval

Replace the existing Day 78 evidence description after approval of implementation
and preview selection; do not add a duplicate day or change the count of 78:

> Tested dense-vector geometry and pinned CPU embeddings; separate 15-experiment
> visual lab with six curated previews, real token pooling and cross-encoder
> reranking, synthetic contrastive SGD, concentration/hubness and live local
> search. Synthetic English fixtures and provisional judgments; no general
> retrieval benchmark or production claim; author interpretation review pending.

Suggested Portuguese wording:

> O Dia 78 inclui um laboratório visual separado com 15 experimentos e seis
> previews selecionados: geometria, pooling real, treino contrastivo sintético,
> concentração, hubness, reranking real e busca local ao vivo. As consultas e os
> julgamentos são sintéticos e provisórios; interpretação do autor pendente,
> sem benchmark geral ou validação em produção.

Review the six candidates, confirm provisional judgments and interpretations,
then approve the root wording. Inspect `git diff` and the deliberate asset list
before staging. Commit/push only through a later explicitly authorized action.

The root EN/PT visual evidence description remains unchanged during this phase,
as requested. A proposed entry will be supplied for author review after the
implementation and preview set are concrete. No commit, push or publication
occurs automatically.
