# Day 81 — Local RAG architecture visual laboratory

**Status: local implementation for author review; publication is not approved.**
All source material and labels are synthetic. Commercial product names appear
only in fictional scenarios, not vendor specifications. No personal information,
cloud account or paid API is used. The earlier four-document analytical study
and its December 1 record remain separate and unchanged.

## Start locally

From the repository root, use the canonical runtime and test dependencies:

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/81-rag-architecture/rag_architecture_visualizations.py --all --quick --output-dir 06-rag-semantic-search/81-rag-architecture/outputs/my-quick-run
python 06-rag-semantic-search/81-rag-architecture/rag_architecture_visualizations.py --all --output-dir 06-rag-semantic-search/81-rag-architecture/outputs/my-full-run
python 06-rag-semantic-search/81-rag-architecture/rag_architecture_visualizations.py --visualization chunking --output-dir 06-rag-semantic-search/81-rag-architecture/outputs/my-chunking-run
python 06-rag-semantic-search/81-rag-architecture/rag_architecture_visualizations.py --visualization retrieval --output-dir 06-rag-semantic-search/81-rag-architecture/outputs/my-retrieval-run
python 06-rag-semantic-search/81-rag-architecture/rag_architecture_visualizations.py --experiments --output-dir 06-rag-semantic-search/81-rag-architecture/outputs/my-experiments
python -m streamlit run 06-rag-semantic-search/81-rag-architecture/app.py --server.address 127.0.0.1 --server.fileWatcherType none --browser.gatherUsageStats false
```

Each export requires an empty destination to preserve previous runs. Normal
baseline execution is offline. Run the dashboard from the root so recorded CSV
files are found consistently. The small topic `requirements.txt` delegates to
the root dependency contract; run `python -m pip install -r requirements.txt`
from this topic directory only. Streamlit is already in the repository runtime;
the pure computational module does not import it.

Standalone HTMLs include Plotly JavaScript. Serve an output directory over a
loopback HTTP server, then open its HTML files:

```powershell
python -m http.server 8581 --bind 127.0.0.1 --directory 06-rag-semantic-search/81-rag-architecture/outputs
```

The 3D embedding page includes arbitrary TF-IDF queries, predefined dense queries
when generated with `--dense`, category filtering, top-k and a synthetic geometry
mode with movable coordinates and optional normalization. The configuration page
filters measured points by backend, strategy, k and metric. Both work offline.

## Optional dense retrieval

Install the existing `.[embeddings]` extra. Preparation is an explicit online
operation owned by the Day 78 example:

```powershell
python -m pip install -e ".[dev,embeddings]"
python 06-rag-semantic-search/78-modern-embeddings/example.py --prepare-model
python 06-rag-semantic-search/81-rag-architecture/rag_architecture_visualizations.py --all --dense --output-dir 06-rag-semantic-search/81-rag-architecture/outputs/my-dense-run
```

Normal dense execution uses only the existing Day 78 cache for
`sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384 dimensions, 256 model tokens,
CPU, normalized embeddings. It checks required model files and rejects input
that exceeds the token limit. Missing dependencies/cache produce an explicit
error; the application never downloads on widget interaction. The dashboard
caches encoder/index resources. Standalone HTML cannot run the Python encoder:
dense query selection there uses precomputed annotated queries; arbitrary dense
queries are available through the local dashboard.

## Computation and evidence contracts

[visual_corpus.py](visual_corpus.py) defines 16 documents spanning eight
categories, plus 12 questions: 10 answerable and two unsupported probes.
Questions include keywords, exact identifiers, semantic paraphrases, ambiguity
and multiple evidence requirements. JOB-42 requires two adjacent sentences.
Annotations identify unique canonical spans, not chunk IDs.

[rag_visual_core.py](rag_visual_core.py) owns preprocessing, actual chunk
boundaries, original-space cosine, source-aware deduplication, prompt budgets,
span-derived labels, simulator behavior, failure injection and experiments.
[rag_architecture_visualizations.py](rag_architecture_visualizations.py) renders
these computations; [app.py](app.py) recomputes them under user controls.

- A chunk is relevant for retrieval metrics if a correct canonical evidence
  word at the same source/version/offset appears in it. This **overlap label**
  can include incomplete evidence. Recall's denominator is all such chunks in
  the current corpus segmentation. Precision divides by requested k; shortfalls
  are penalized. RR and hit are truncated at k. Dataset means use the ten
  answerable questions. Category filtering does not redefine the ground truth.
- Evidence coverage is the fraction of canonical evidence word positions
  retained with their correct text. It is measured before and after context
  assembly. Repeated indexed copies do not multiply coverage. It is not a
  semantic correctness or entailment score.
- Unanswerable questions have **NA** precision, recall, RR, hit and evidence
  coverage. Their admitted-context rate is reported separately. Arbitrary
  queries have no fabricated relevance scores or answer oracle.
- All budgets count whitespace words, including serialized system instructions,
  question labels, evidence metadata and bodies; output is reserved separately.
  These are approximate **word budgets, not model-token budgets**. An infeasible
  base prompt is rejected. Whole-chunk selection skips oversized candidates;
  retrieval-order and overlap-deduplicated policies can truncate. Passage offset
  maps preserve what actually survived.
- TF-IDF uses a corpus-fitted vocabulary and IDF; query transformation does not
  refit them. Sparse vectors are converted to dense numerical arrays for this
  small educational implementation. `index_vector_bytes` measures those allocated
  float arrays only, excluding vocabulary, metadata and process memory. It is
  not database storage or total index RAM.
- PCA is fitted only on document vectors. Every retrieval score is computed in
  the original representation space. Projection can distort distance and rank.
  The synthetic geometry mode uses authored coordinates, clearly separate from
  the real corpus representation.
- The response component is an **annotation-aware extractive simulator**. It
  knows the authored evidence requirements, reconstructs exact spans only from
  retained source positions, and abstains when a complete annotated answer is
  unsupported. This is an oracle teaching aid, not general question answering.
  Mixed versions trigger review; unsupported-generation claims are deliberately
  injected and flagged. No LLM backend or real hallucination rate is implemented.

## Questions answered by each visualization

Each entry states its representation, concept, controls, investigation,
limitation, production connection and a concise interview explanation.

1. **End-to-end pipeline — `01_rag_pipeline.gif`.** Actual documents, normalized
   text, chunks, vectors, index records, query scores, prompt and simulator
   response move through two lifecycles. In the dashboard, choose a stage and
   alter the shared configuration. Inspect where a representation changes.
   GIF panels are excerpts; the dashboard exposes complete records. Production
   ingestion and serving scale differently. Interview: “Preparation creates a
   versioned searchable snapshot; serving selects evidence and conditions a
   response on it.” The last stage explicitly identifies the simulator.

2. **Ingestion — `02_document_ingestion.gif`.** Known boilerplate is removed,
   whitespace normalized, repeated lines deduplicated and metadata extracted.
   Select preprocessing stages in the dashboard; inspect ART-17, uncertain
   ART-I7 and table units. Rules do not infer the intended OCR spelling and may
   be unsafe for other layouts. Production parsers must preserve reading order
   and provenance. Interview: “Information destroyed during extraction cannot
   be recovered reliably by a stronger embedding model.”

3. **Chunking — `03_chunking_animation.gif` and
   `03_chunking_comparison.png`.** Computed intervals visualize movement,
   overlap and the final partial window. Adjust size, overlap and fixed,
   sliding, sentence or document-aware grouping. Inspect whether the two-sentence
   requirement remains complete and compare indexed/unique words, redundancy
   and average length. Sentence and paragraph strategies pack up to the size
   limit, splitting overlong units without overlap. They are simple heuristics,
   not semantic parsers. Interview: “Word coverage is necessary but does not
   guarantee preservation of a complete assertion.”

4. **Geometry — `04_embedding_space_3d.html`.** Mode A illustrates direction,
   magnitude, normalization, cosine and Euclidean distance with authored 3D
   vectors. Move the query coordinates. Mode B shows PCA of actual corpus
   vectors; change query, category, k and available backend. Inspect neighbors
   and hover over source IDs/text/scores/ranks. Projection is explanatory and
   never drives ranking. Interview: “Visible proximity after projection cannot
   establish retrieval relevance in the original feature space.”

5. **Indexing — `05_indexing_and_search.gif` and
   `05_similarity_matrix.png`.** Actual metadata/vector records are compared
   with query vectors, scored and sorted. Inspect matrix cells through the
   dashboard heatmap and compare queries/backends. Exact in-memory search has
   no database lifecycle or ANN performance claim. Production requirements
   determine the index. Interview: “Encoding, indexing, database management and
   retrieval policy solve different problems.”

6. **Ranking — `06_retrieval_ranking.gif`.** Computed cosine bars distinguish
   selected chunks and annotated evidence overlap. Dashboard controls include
   arbitrary query, k, threshold, category and backend. Inspect P@k, R@k, RR@k
   and labeled-dataset hit rate; compare them with complete evidence coverage.
   Empty queries are rejected, zero-vector queries have no positive matches,
   and ties retain corpus order. Similarity is not probability. Interview:
   “Higher k can improve recall while admitting irrelevant context.”

7. **Context — `07_context_assembly.gif`.** A finite container accounts for
   instructions/query, source metadata, evidence and output reserve. Adjust k,
   capacity, included chunk length, reserve and three assembly policies. Inspect
   included, duplicate, truncated and budget-excluded decisions plus coverage.
   Offset-aware deduplication removes copied positions from the same source and
   version. Word budgets do not replace model tokenization. Interview:
   “Retrieving the right passage does not ensure it reaches the generator.”

8. **Generation — `08_grounded_generation.gif` and
   `08_generation_scenarios.png`.** Compare no context, correct, irrelevant,
   incomplete and conflicting evidence. Select the scenario and inspect the
   question, supplied passages, prompt and extracted claims. The simulator uses
   authored requirements; it cannot evaluate arbitrary language or model
   behavior. Production systems need independent answer/claim evaluation.
   Interview: “Source availability helps grounding but cannot guarantee truth.”

9. **Evaluation — `09_retrieval_metrics.png`, `09_experiment_results.csv`
   and `09_query_results.csv`.** The runner crosses size, valid overlap, k,
   strategy and requested backends. Inspect retrieval metrics, coverage,
   context, redundancy, numerical-array bytes, construction time and repeated
   warm retrieval latency. Curves are generated from CSV readback; line plots
   average nuisance settings within the displayed group. The backend bar
   averages the same configuration grid. Small authored fixtures are not a
   held-out benchmark. Interview: “Measure stages and define the evaluation
   unit before interpreting a score.”

10. **Trade-offs — `10_configuration_surface_3d.html`,
    `10_configuration_heatmap.png` and `10_quality_cost_tradeoff.png`.** Discrete
    measured points show the relationship among size, overlap and selected
    metric. Filter k, strategy, backend and metric. Missing combinations remain
    marked “not run”; no interpolated surface is fabricated. The Pareto view
    compares selected metric with prompt words, maximizing quality or minimizing
    cost/redundancy as labeled. Nondominance depends on these objectives and this
    finite grid. Interview: “There is no universally best configuration without
    a workload and explicit objectives.”

11. **Failure propagation — `11_failure_propagation.gif`.** The controlled
    JOB-42 task injects OCR corruption, missing sources, broken boundaries,
    high overlap, permuted query features, irrelevant retrieval, wrong category,
    truncation, conflicting versions and an unsupported claim. Select a failure
    in the dashboard; inspect the index, retrieval, prompt and oracle response.
    The origin is highlighted and downstream stages identified. Oracle context
    supplies exact evidence; an injected generation failure persists. This
    simulator cannot reproduce LLM behavior. Interview: “Replace upstream
    uncertainty with oracle evidence to isolate a downstream failure.”

## Reproducible experiment scope

The full baseline grid has 54 configurations: sizes 12/24/40; sliding overlaps
0, quarter-size and half-size; fixed/sentence/document modes at overlap zero;
k values 1/3/6. Dense adds the same 54 configurations. The quick grid uses
sizes 16/32 and 36 configurations per backend. All settings use the same corpus,
labels and 220-word total budget with 30 output words reserved. Default context
selection retains whole chunks up to an 80-word maximum.

Representation/index construction is measured once for each segmentation and
reused across its k sweep. Warm online retrieval includes query transformation,
similarity, filtering and sorting, excludes context assembly, and uses five
timing repetitions per question (three in quick mode) after warm-up. Reported
`retrieval_ms` is the mean of query medians; `retrieval_p95_ms` is the mean of
per-query p95 values, **not a pooled service p95**. Initial dense loading may be
included in the first construction cell. Timing is machine-dependent and not
deterministic; text, vectors and ranking calculations have deterministic inputs.
No latency, cost or scalability conclusion transfers to a deployed service.

`run_manifest.json` records corpus hash, source hashes, configuration, versions,
artifact hashes, hypothesis, interpretation candidate and limits. Full CSV/HTML
outputs remain ignored. Historical runs are preserved rather than overwritten.

## Validation and publication boundary

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/81-rag-architecture
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
git diff --check
```

Tests cover original-word preservation, offsets, valid windows, corpus-derived
labels across segmentations, trusted cosine agreement, stable ties, zero/empty
queries, budget accounting, provenance, simulator/oracle cases, Pareto dominance,
CSV readback, actual temporary GIF/PNG/HTML exports and eight-section AppTest.
They do not establish browser appearance, GitHub rendering, production behavior
or scientific author approval. Browser execution and dated results are recorded
separately below when actually completed.

Candidate previews for later review are the pipeline GIF, chunking comparison
and evaluation PNG. The larger failure GIF is useful as a local regenerable
artifact. No output has been unignored or linked as a public
asset. Root READMEs and module navigation are not changed in this visual phase;
publication and interpretation remain decisions for the author.

## Executed visual record — December 1, 2026

**Executor:** Codex, Windows CPU, stable Python 3.11.14. **Author review required**
for all interpretation candidates. The earlier analytical experiment and the
preliminary quick/full visual runs remain preserved in their original folders.

**Hypothesis:** evidence availability, retrieval and context inclusion can differ;
lexical and learned representations can rank the authored questions differently.

**Final execution:** `--all --dense --output-dir
06-rag-semantic-search/81-rag-architecture/outputs/visual-full-20261201c`, with
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, one OpenMP/OpenBLAS thread and the
local pinned model cache. The manifest completion timestamp is
`2026-12-01T13:17:35.631218+00:00`. All 108 configurations completed: 54 TF-IDF and
54 dense. Each configuration evaluated 12 questions, giving 1,296 per-query
records. Each online timing used five repetitions after warm-up.

**Versions:** NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, Matplotlib 3.11.2,
Pillow 12.3.0, Plotly 6.9.0, Streamlit 1.67.0, torch 2.15.0+cpu,
sentence-transformers 5.7.0, transformers 5.15.1, huggingface-hub 1.33.0.

**Observed aggregate results:** arithmetic means over the same 54 configurations
per backend. Retrieval metrics and evidence coverage use only the ten answerable
questions. They summarize this grid, not a tuned model comparison.

| Backend | Precision@k | Recall@k | MRR@k | Hit@k | Coverage before context | Coverage after context |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 0.547840 | 0.800895 | 0.906019 | 0.955556 | 0.834601 | 0.834601 |
| Pinned MiniLM | 0.560185 | 0.817932 | 0.935802 | 0.968519 | 0.871924 | 0.871924 |

**Interpretation candidate — author review required:** these authored fixtures
produce different rankings across representations. No claim of general dense
retrieval superiority follows from the aggregate. With the grid's 220-word
budget, context assembly did not further reduce already retrieved evidence
coverage. Budget-induced losses are controlled examples in the 115-word context
comparison and failure scenarios; they were not observed in the main grid.
The mean admitted-context rate on the two unsupported probes was 0.5 for
TF-IDF and 1.0 for dense retrieval with the positive-score rule. This is a
diagnostic of that selection rule, not a calibrated answerability estimate.

**Limitations:** no independent query population, held-out relevance benchmark,
real OCR, database service, LLM, human answer judgment or production workload.
Evidence-overlap relevance is a coarse label and its chunk-level denominator
changes with segmentation. Evidence-word coverage uses the same underlying
canonical spans and complements that changing denominator. Timing includes
implementation/runtime effects; the first dense construction can include model
loading. It is not an efficiency ranking of production architectures.

**Artifacts inspected:** eight 1440×900 GIFs, approximately 13.6–14.0 seconds each,
six PNGs, two self-contained interactive HTMLs and two CSVs. Together with the
manifest the final run occupies 24,386,052 bytes. All 18 artifact hashes and the
computation/rendering source hashes matched the final run at validation. The
dashboard has a separate current-source validation record, including removal
of a page-icon setting that requested an external font SVG. GIF frames
were inspected at the beginning, middle and end; selected static figures were
also opened. Full text is available in the dashboard when an animation panel
shows an explicitly labeled excerpt.

**Automated checks executed:** 77 passing topic cases across four isolated files
(35 analytical, 38 visual-core, three export/CSV and one AppTest); no skips or
warnings in that run. The 38 visual-core cases passed again after the final
conflicting-version index correction. Parsing and internal-link checks, offline
dependency compatibility and diff validation have separate command output.

**Live browser verification:** 87 assertions passed in local headless Chrome at
1500×1050, using software WebGL. The two final standalone HTMLs were exercised
alongside all eight dashboard sections. The audit compared all 24 annotated
query/backend cosine score sets against Python oracles in the original space;
checked movable synthetic vectors, zero-query selection, category filters and
3D dragging; exercised trade-off metric/backend/strategy/k controls and missing
cells; and checked failure selection, arbitrary-query NA metrics and the local
dense dashboard backend. There were **zero JavaScript/console errors and zero
external HTTP requests** after removing the external page-icon dependency.
Seven Canvas2D/WebGL readback/performance warnings were recorded. Cached
Playwright's CLI daemon did not remain usable in this environment, so the audit
used the already installed Playwright module directly. This establishes only
the inspected desktop Chrome flow, not cross-browser/mobile behavior, complete
accessibility, native-GPU performance, GitHub rendering, clean-install CI,
scientific validity or author interpretation approval.
An additional browser check waited for completed dense recomputation on the
same arbitrary query: two TF-IDF candidates became four selected dense
candidates, with no errors or external requests. AppTest also passed again
after the final page-icon removal.
