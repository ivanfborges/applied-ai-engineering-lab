# RAG Evaluation — offline visual learning laboratory

This laboratory exposes the mechanisms behind the metrics: rank contributions,
source–fact incidence, generated-claim denominators, missing required claims,
reverse-question geometry and template-group comparisons. All data and responses
are synthetic. Support and source truth are explicit AI-assisted annotations;
interpretations and annotation quality require author review.

The original three-question analytical fixture, its JSONL files and its dated
execution record are preserved. The visual phase adds a separate 168-case
template dataset and fixed A/B outputs, not real retriever or LLM execution.

## Run and explore

Use stable Python 3.11+ and the root `.[dev]` dependency contract. NumPy, pandas,
matplotlib, scikit-learn, Plotly and Pillow are already declared there; no new
framework, browser runtime download, credentials or model weights are required
to generate and open the lab. PillowWriter exports animations without FFmpeg.

```powershell
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --list-experiments
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --all
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --experiment faithfulness
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --experiment retrieval
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --experiment golden_dataset
python 06-rag-semantic-search/86-rag-evaluation/visualize.py --all --quick
```

Each run creates a new timestamped directory in `outputs/visual-lab/` containing
`index.html`, `animations/`, `figures/`, `interactive/`, `data/` and `reports/`.
Open the printed `index.html` path in a browser; every explorer bundles Plotly
and works offline, including 3D rotation/zoom. `--show` explicitly opens only
that gallery. No window opens automatically. `--output-dir PATH` changes the run
root; `--no-gif` omits animations. `--quick` samples three states per animation
and is a partial export, not a substitute for the complete sequence.

The HTML gallery provides the integrated learning surface; no optional Streamlit
app was added. The explorers expose stage, scenario, angle/count, ranking,
retrieved IDs, K, hypothetical token price, claim counts, metric filters,
aggregate weights, category mix, split, bootstrap unit, simulated judge error
probabilities and illustrative quality thresholds. Controls recompute local
calculations; they do not call APIs. Geometry controls apply to geometry mode
only; the lexical mode preserves its actual original-space measurements.

## Thirteen experiments

| CLI experiment | Mechanism, changing variables and fixed assumptions | Main artifact stems |
|---|---|---|
| `pipeline` | Follow seven stages for seven scripted failures. Ranking/answer annotations determine scores; stage position itself does not alter them. Inspect where evidence coverage, claim support or current truth fails. This is an architecture trace, not a running LLM. | `rag_evaluation_pipeline`, `rag_pipeline_interactive` |
| `faithfulness` | Keep supported count S fixed and add U insufficient/contradicted claims: F=S/(S+U). Connections link explicitly supported claims to source cards. Interactive omission and archive controls separate missing required facts and source truth. No semantic entailment is inferred. | `faithfulness_claim_grounding`, `faithfulness_degradation`, `faithfulness_interactive` |
| `relevance` | Change angle and vector count in known unit-vector geometry; compare manual reverse questions using TF-IDF. SVD is display-only; similarity uses original sparse features. Correct/incorrect answers share reverse questions deliberately. No LLM-generated questions or real semantic embedding evaluation. | `answer_relevance_3d`, `answer_relevance_cosine`, `answer_relevance_comparison` |
| `precision` | Reorder the same six IDs, holding three retrieved relevant items and five gold IDs fixed. Display each P@i contribution. P@6 and recall stay fixed; retrieved-relevant-normalized CP changes. CP=1 still permits missing evidence. | `context_precision_reranking`, `context_precision_comparison`, `context_precision_interactive` |
| `recall` | Toggle ten documents in an annotated source–fact matrix. Five relevant IDs cover four required facts; D5 duplicates D1/D2 evidence. Claim coverage can be complete while ID recall is partial. Equivalence is supplied, not discovered automatically. | `context_recall_coverage`, `context_recall_interactive`, `document_vs_claim_recall` |
| `retrieval` | Reveal a fixed ranked list for K=0..10. Calculate ordinary precision, CP, ID/fact recall, noise and assigned token counts. Facts saturate by K=6; ID recall saturates at K=7. Optional price is hypothetical USD per million assigned tokens. No latency, tokenizer cost or answer-quality measurement. | `top_k_tradeoff`, `retrieval_depth_interactive`, `precision_recall_tradeoff` |
| `completeness` | Ten required claims stay fixed; vary supported required/unrelated, insufficient and contradicted claims. Position is completeness/F; color is unsupported rate; marker size is generated claims. Shortening a faithful answer preserves F while dropping coverage. Empty F remains undefined. | `faithfulness_vs_completeness`, `faithfulness_completeness_space`, `faithfulness_completeness` |
| `diagnosis` | Inspect thirteen explicit retrieval/answer scenarios, a metric heatmap, paired radar profiles and per-claim evidence tables. Plausible inspection targets are explanations, not causal conclusions. Correctness and completeness use separate denominators. | `rag_failure_diagnosis_heatmap`, `rag_metric_profiles`, `rag_failure_comparison` |
| `space` | Explore CP/claim-recall/F in 3D, filter each metric and color by completeness or correctness. A separate surface varies CP/CR with fixed F and nonnegative normalized weights. Compare weighted arithmetic, weighted geometric, minimum and independent gates. These custom aggregates are illustrative. | `rag_evaluation_3d_space`, `rag_quality_surface_3d`, `composite_metric_limitations` |
| `golden_dataset` | Add categories, filter splits and change a descriptive exception-category weight. Inspect category/difficulty/answerability counts, annotation completeness, evidence IDs and score distributions. More synthetic categories do not establish real-query representativeness. | `golden_dataset`, `golden_dataset_coverage`, `golden_dataset_evolution`, `golden_dataset_dashboard` |
| `statistics` | Compare the same held-out questions under fixed A/B outputs. Inspect macro/micro F, median, P10, failure rate, category distributions, paired differences and question-pair/domain-group bootstrap intervals. The category filter affects boxplots only; intervals use all defined held-out pairs. Tiny group counts limit inference. | `aggregate_metrics_hidden_failures`, `paired_bootstrap_comparison`, `evaluation_uncertainty` |
| `evaluator` | Change hypothetical false-accept/reject probabilities over 120 reference labels and fixed seeded uniforms. Inspect a three-class confusion matrix, agreement, kappa, conditional error rates and category disagreements. These are simulated labels/predictions; no human annotation experiment or LLM judge ran. | `evaluator_confusion_matrix`, `evaluator_calibration`, `evaluator_bias_simulation` |
| `gates` | Compare A/B and vary minimum F/claim-recall/completeness/proxy, maximum assigned tokens and critical-case failure rate. B repairs noisy rankings while regressing on mandatory exceptions. Mean thresholds and critical gates answer separate questions; thresholds require domain validation. | `rag_regression_quality_gates`, `release_comparison_dashboard`, `quality_gate_summary` |

## Numerical and annotation contract

The [analytical definitions](notes.md) still apply. `from_scratch.py` supplies
precision, CP, coverage and support aggregation; [visual_core.py](visual_core.py)
adds controlled geometry, composition, custom aggregates, templates, paired
bootstrap and simulated evaluator counts. [visual_render.py](visual_render.py)
uses those functions for all PNG/GIF values. [visual_controls.js](visual_controls.js)
implements the same local control calculations for offline browsers; tests compare
its outputs with Python across every retrieval prefix, geometry and calibration.

Reference-based **claim correctness** is the fraction of generated normalized
claim IDs in the authoritative-true catalog. Extra true but unnecessary facts
remain correct; false or unestablished facts count zero under the fixture's closed
catalog convention. An unrelated true answer can therefore have correctness 1
and completeness 0. This is a claim-precision proxy, not full answer correctness,
task success or a semantic fact checker. No claims means undefined correctness.
Contradictory alternatives in one answer, duplicates, unknown IDs and conflicting
support labels produce explicit errors rather than silently favorable scores.

Empty retrieval has CP=0 by convention and undefined P@K. Empty references leave
recall/completeness undefined. Empty factual answers leave F undefined. Abstention
is evaluated separately; ambiguous questions in the visual dataset explicitly
require clarification/abstention. All undefined scores are JSON `null`/display
`N/A`, excluded from means with defined populations described. They are never
filled with perfect scores. The original analytical source labels a bonus fact as
insufficient; the visual correctness extension counts it zero because it is absent
from the authoritative catalog, which is an additional declared assumption.

Lexical TF-IDF is fitted only on source texts, never on candidate answers. Reverse
questions are authored explicitly. The template comparison sometimes copies a
question for a fully matching claim annotation; that creates a high proxy by
construction and is not an unbiased response-relevancy evaluation. Synthetic
token lengths are assigned integers, not measured tokenizer output. No cloud
cost or latency is collected.

## Golden set, comparison and uncertainty

The generated JSONL contains 168 coherent cases: seven categories × six domain
families × four sibling variants. Categories are direct, multi-document,
ambiguous, unanswerable, temporal, numerical and exceptions. Entire domain families
and all their category templates remain in one split: 84 development cases,
28 validation and 56 held-out cases. Fulfillment, returns and workplace belong
to development; retention to validation; warranty and engineering review to
held-out. This avoids placing the same family of source facts and question
templates on both sides of a split. It does not create a representative sample.

Each case includes required fields, explicit source facts, authoritative truth,
alternative false claims, provenance notes and a stable template-group ID. JSONL
stays in ignored run outputs and is regenerated from code; the analytical
`data/golden_dataset.jsonl` is not overwritten.

Both hypothetical configurations use the same cases. Scores are calculated from
their explicit retrieved IDs, generated claims and support annotations. A has
noisy rankings and direct/numerical unsupported additions; B repairs those while
adding unsupported assertions and omitting mandatory exception claims. Constructed
balances keep overall faithfulness means equal, while critical-category behavior
differs. Error allocation varies by domain so paired domain effects need not be
zero. This is a designed counterexample, not a tuning or model experiment.

Faithfulness macro means average defined question scores; micro F divides total
supported claims by total generated claims. Abstentions without factual claims
remain undefined. The held-out fixture has only **two domain groups**. Ordinary
question-pair bootstrap treats siblings as independent; grouped bootstrap
resamples whole domains and retains siblings. Both use seed 86 and 1,000 draws.
Neither provides credible population uncertainty from two designed domains.

The evaluator simulation uses three labels: supported, contradicted, insufficient.
Ambiguous examples are assigned insufficient by an explicit hypothetical rubric;
numerical and temporal inconsistencies are contradicted. False acceptance divides
unsupported claims incorrectly accepted by all unsupported reference claims;
false rejection divides supported claims rejected by all supported claims.
Kappa uses the full three-class marginals. Simulated error probabilities and
realized frequencies are different quantities.

The report and initial HTML calibration use false-accept probability .15 and
false-reject probability .10. The evaluator PNG is an explicitly titled sweep
snapshot at .20/.10; the GIF sweeps false acceptance from 0 to 1. Do not compare
these as repeated measurements of one configuration. Similarly, the relevance
PNG shows controlled angle 45°, while the HTML starts at 15° and exposes the angle
control; measured lexical scores are a separate mode.

Release thresholds apply to defined scenario means, a maximum synthetic token
count and critical exception failure rate. Critical failure means F<.95 or
completeness<1 in an exception case. A measurement unavailable for every case
fails its gate. All gates are pedagogical policies, not recommended thresholds.

## Validation and execution record

See the dated record below for the final run, actual exports, tests, browser
scope and recommended previews. Technical validation is separate from author
review, CI, GitHub rendering and production evidence.

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/86-rag-evaluation
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
node --check 06-rag-semantic-search/86-rag-evaluation/visual_controls.js
git diff --check
```

The mathematical suite also checks Python/browser numerical parity using a local
Node runtime. Rendering tests generate real temporary PNG/GIF/HTML files and do
not overwrite previews or historical runs. Browser control validation is a
separate local audit, not implied by parsing or export tests.

## Outputs and publication boundary

Exploratory galleries, JSONL, CSV, manifests, run records and browser captures
remain ignored. A small deliberately inspected preview set may be copied to
`assets/` and allowlisted, with exact hashes and sizes recorded. Public topic
documentation links only those selected Git candidates. Root EN/PT documentation
is intentionally left at its pre-visual state until the author's requested
review; implementation and preview inspection do not imply author approval.

Five preview candidates total **1,944,487 bytes (1.85 MiB)**. The README embeds
only pipeline and heatmap; the other animations are linked. Exact file hashes
and generation provenance are in the [preview manifest](assets/preview_manifest.json).

| Preview | Bytes | Distinct learning question |
|---|---:|---|
| [Pipeline](assets/rag_evaluation_pipeline.gif) | 1,412,823 | Which stage reveals the different evidence/answer failures? |
| [Claim grounding](assets/faithfulness_claim_grounding.gif) | 126,361 | Why does each unsupported addition change the denominator? |
| [Reranking](assets/context_precision_reranking.gif) | 130,480 | Which ranks contribute while ordinary precision and recall stay fixed? |
| [Top-K](assets/top_k_tradeoff.gif) | 179,720 | When does context grow after evidence coverage saturates? |
| [Failure heatmap](assets/rag_failure_diagnosis_heatmap.png) | 95,103 | Why do support, relevance, completeness and correctness need separate checks? |

The pipeline exceeds the default 1 MiB GIF review target: its 49 states preserve
seven stages across seven scenarios, including actual question/context/claim
cards and a moving stage marker. A still does not show those transitions. Its
1020×578 canvas and 500 ms state duration are retained for legibility; frames,
timing and pixels were not dropped merely to meet a byte target. The other
previews remain below their individual targets, and the whole selection stays
below the 3 MiB inline/6 MiB image-set budgets. No HTML runtime is copied into
the public preview set.

## Executed synthetic controls — 2026-12-01

**Hypothesis:** similar aggregate results can conceal different category failures,
and evaluator errors can inflate apparent support without changing reference
truth. **Configuration:** seed 86, 168 cases, fixed A/B outputs, 56 held-out
cases in two domain groups, 1,000 paired bootstrap draws. No model selection,
real users, measured retriever, LLM or human-annotation exercise was involved.

| Held-out measurement | A | B | Defined cases per configuration |
|---|---:|---:|---:|
| Macro faithfulness | 0.888889 | 0.888889 | 42 / 56 |
| Micro faithfulness | 0.897959 | 0.888889 | 42 cases with factual claims |
| Median faithfulness | 1 | 1 | 42 / 56 |
| P10 faithfulness | 0.666667 | 0.666667 | 42 / 56 |
| F < .95 rate | 0.238095 | 0.238095 | 42 / 56 |
| Exception-category faithfulness | 1 | 0.666667 | 8 / 8 exception cases |
| Mean completeness | 1 | 0.933333 | 40 / 56 |
| Mean lexical proxy | 0.769314 | 0.761905 | 42 / 56 |
| Illustrative equal-weight CP/CR/F aggregate | 0.943981 | 0.977778 | 40 cases with all three scores defined |
| Critical exception failure rate | 0 | 1 | 8 / 8 exception cases |

The paired macro-F difference B−A is 0 for the 42 defined pairs. Percentile
95% intervals are **[-0.063492, 0.063492]** under question-pair resampling and
**[-0.031746, 0.031746]** under whole-domain resampling. Two constructed domains
produce a sparse bootstrap distribution; a narrower grouped interval here does
not validate iid assumptions, superiority or generalization. Ambiguous cases and
correct abstentions without factual claims remain undefined, not scored as 1.

The default hypothetical evaluator (.15 false-accept / .10 false-reject
probabilities) produced confusion counts `[[20,0,0],[10,50,0],[4,0,36]]`, with
rows/columns ordered supported, contradicted, insufficient. Realized agreement
was 0.883333, kappa 0.818966, false acceptance 0.14 and false rejection 0.
Apparent support was 0.283333 versus reference support 0.166667. This is one
fixed simulation; the zero realized rejection rate does not mean the configured
probability was zero or that an evaluator was calibrated.

Default release gates reject both A and B for mean F below .90; A also exceeds
the 300 assigned-token cap. In the interactive counterexample, setting minimum
mean F=.85 and maximum tokens=310 lets A pass all remaining default gates. B
still fails the critical-category gate despite its higher custom aggregate.
These are transparent hypothetical policy choices, not recommended thresholds.

The final full generation record is **20261201T225130163429Z**, dated
2026-12-01 22:51:30 UTC / 19:51:30 America/Sao_Paulo. It is retained locally at
`outputs/visual-lab/20261201T225130163429Z/reports/run_record.json`, with input and
code hashes, per-group hypotheses/configuration/result locations, interpretation
candidates, limitations and exact package versions:
Python 3.11.14, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1,
matplotlib 3.11.2, Pillow 12.3.0 and Plotly 6.9.0.

All **13 groups executed**; no experiment was skipped or left failed in the final
run. It produced 12 GIFs, 13 PNGs, 14 interactive HTMLs plus the gallery index,
one 168-row JSONL, two CSVs and the run record: 44 artifacts totaling 75,918,030
bytes, plus a separate artifact manifest. Earlier development runs remain local
and are superseded by this record. All 154 GIF frames were decoded; representative
frames and selected previews were visually inspected. The five selected files
match their final run sources byte-for-byte, and each standalone HTML stays below
6 MiB. The optional Streamlit dashboard was not implemented; the offline HTML
gallery supplies the integrated navigation.

The topic tests returned **26 analytical + 23 visual numerical/parity + 1 real
temporary export test**, with no skips or warnings reported. The 23 numerical/
parity cases were also rerun after the title-object compatibility correction.
The real export test writes three groups to a temporary directory, including
three-frame GIFs, PNGs and standalone HTML; it does not touch selected previews.

The final browser audit inspected the exact final run in headless Chromium
158.0.8127.89 with software WebGL: **75 checks passed across all 14 interactive
pages**, with zero JavaScript/console errors and zero external HTTP requests from
the audited pages. It exercised ranking, evidence checkboxes, geometry/count,
actual 3D camera rotation, K/pricing, claim composition, metric filters, weights,
category/split controls, bootstrap units, simulated evaluator errors and release
thresholds. It also checked visible SVG plot/axis titles and a rapid input burst:
the final chart and rejection status agree after the latest update completes.

Seven warnings concerned Canvas2D readback and WebGL ReadPixels performance;
they are not evidence of hardware GPU behavior. An initial CLI launcher closed
before opening a page; the installed Playwright API was used successfully for
the complete audit. Captures and accessible snapshots remain local. This is
one Chromium/Windows flow, not cross-browser, mobile, accessibility certification,
GitHub rendering, CI or production evidence.

Final parsing checked 661 Python files; internal-link validation checked 2,538
links across 394 Markdown files. JavaScript syntax parsing and Git whitespace
checks passed. The raw study, original analytical data files and root EN/PT
README snapshots were verified unchanged by SHA-256. The 103 installed packages
passed an offline compatibility check with `uv pip check`. Topic documentation,
the module evidence paragraph and the selected-preview allowlist were integrated
in this visual phase; root navigation updates await the author's requested review.

**Interpretation candidates — author review required:** the constructed pairs
show why macro means, micro denominators, category regressions, evidence
availability, generated-claim coverage and evaluator agreement must be inspected
separately. The lexical proxy and scripted response/annotation choices constrain
the result. No production improvement, scientific validity, evaluator accuracy
on real traffic or author endorsement follows from these synthetic controls.
