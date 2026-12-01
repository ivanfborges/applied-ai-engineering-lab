# Interactive visual learning laboratory

This is the separately authorized visual phase of Day 85. The original
analytical code, labels and dated diagnostic remain intact. All policies are
fictional. Manual relations, calculated metrics, measured lexical scores,
scripted processing and simulated verifier probabilities are kept separate.
**Interpretations and preview candidates require author review.**

## Run and explore

From the repository root, use stable Python 3.11+ with the canonical dependencies:

```powershell
# Only if the existing environment is missing dependencies:
python -m pip install -e ".[dev]"

# Complete core laboratory: offline, CPU, no model downloads.
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment all

# Faster export checks or individual investigations:
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --smoke-test
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment semantic-space
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment similarity
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment attribution
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment metrics
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment threshold
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment temporal
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment pipeline
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment evidence-removal
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment risk-weighted
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --no-gif --show
```

Every invocation creates a new timestamped directory under ignored
`outputs/visual-lab/`. Open its `index.html` directly. `--output-dir PATH` changes
the parent directory; the timestamp still isolates each run. Plotly is bundled
in every interactive HTML. No web server, CDN, API key or FFmpeg is required.
`--show` opens the local index in the default browser only when requested.

Smoke mode retains all data and HTML controls but exports at most three frames
per GIF; it is not the full animation. Ordinary full exports use 18 rotation,
10 attribution, 10 metric, 21 threshold, 5 temporal, 84 pipeline and 4 removal
frames. PNGs use 160 DPI; GIFs use Pillow at 950×532 pixels and 1 FPS, except
the longer scripted pipeline at 1.5 FPS. No animation trains or calls a model.

The entry point prints paths and optional-model status. It writes all source
texts, claims, labels, settings, counts, versions, hashes and interpretation
status to `run_record.json`, plus two CSV diagnostics and an artifact manifest.
Those files remain local. The gallery links only files generated in that run.

## Shared data and evidence contract

[synthetic_data.py](synthetic_data.py) holds immutable source/claim objects.
The visual baseline follows this request exactly: C4 cites S3, irrelevant S2
and nonexistent S9. The earlier analytical baseline uses S3/S1/S404 instead;
both yield the same four baseline metrics, but differ under evidence removal.
They are separate fixtures and their results must not be merged.

The expanded fixture has seven source passages and fourteen claims. It adds
meal reimbursement, receipts, benefit eligibility and an enrollment deadline,
with number, negation, date, quantity and reversed-condition counterexamples.
S9 remains nonexistent throughout. Relationships for all 98 source/claim pairs
come from explicit support/contradiction sets; other pairs are unestablished
under this closed synthetic annotation policy. These are AI-assisted labels
requiring review, not inferred entailment or independently human-judged truth.

The three-source baseline is copied into independent interventions; no
experiment mutates it. The authoritative KB in removal experiments is also
separate from the retrieved context, so a fixture fact can remain true in that
KB while lacking evidence available to the answer.

## Mathematical definitions

For $n$ retained factual claims, let $D$ contain available context IDs, $A_i$
the deduplicated citation IDs for claim $i$, and $G_i$ the annotated individually
sufficient supporting IDs. With $L=\sum_i|A_i|$:

$$
F=\frac{\sum_i\mathbb{1}[G_i\cap D\ne\varnothing]}{n},\quad
R_{\mathrm{cite}}=\frac{\sum_i\mathbb{1}[G_i\cap A_i\cap D\ne\varnothing]}{n}.
$$

$$
P_{\mathrm{cite}}=\frac{\sum_i|G_i\cap A_i\cap D|}{L},\quad
V_{\mathrm{context}}=\frac{\sum_i|A_i\cap D|}{L}.
$$

The core's `citation_validity` means resolution against **available context**.
The removal explorer additionally reports authoritative-KB ID validity: replace
$D$ in $V$ with the unchanged authoritative catalog. Removing S2 from context
does not make S2 nonexistent in that catalog. S9 fails both checks.
Link validity establishes neither support nor authority. Unknown IDs remain
in $L$; repeated markers within a claim count once.

For nonnegative illustrative weights $w_i$ and support indicators $g_i$:

$$
F_w=\frac{\sum_iw_ig_i}{\sum_iw_i}.
$$

The metrics animation uses weight 2 for C2 and 1 for the other claims. The
separate business-risk explorer uses five categories with configurable defaults
1/3/8/5/10. These are different teaching configurations, not calibrated risk
estimates. Zero total weight is N/A; an independent financial/deadline hard
gate cannot be overruled by changing the weights.

For synthetic verifier score $p_i$, acceptance is $p_i\ge\tau$:

$$
\mathrm{Coverage}=\frac{TP+FP}{N},\quad
\mathrm{SelectiveRisk}=\frac{FP}{TP+FP},\quad
\mathrm{FalseAcceptanceRate}=\frac{FP}{FP+TN}.
$$

Acceptance rate equals coverage; abstention rate is its complement when $N>0$.
Accepted precision is $TP/(TP+FP)$. The last two denominators answer different
questions: risk conditions on released claims; false acceptance conditions on
unsupported candidates. Zero accepted claims means risk/precision are N/A.
Every zero-denominator metric remains undefined, including an empty answer.

The separate three-class simulation accepts if $p_E\ge\tau_E$, rejects if
$p_C\ge\tau_C$, otherwise abstains. Both thresholds must exceed 0.5, preventing
simultaneous acceptance/rejection for one normalized E/C/N vector. These
probabilities are simulated separately from optional measured NLI outputs.

## What to inspect in each experiment

| Group | Visual question and interaction | Evidence type and engineering implication |
|---|---|---|
| 01 · semantic space | Rotate/zoom the actual 3D projection; filter categories and hover over full texts and original-space cosine. | Measured source-fitted TF-IDF, TruncatedSVD with seed 85; optional measured dense vectors use PCA. No jitter or artificial positioning. Projection distances can distort; overlapping points are meaningful. |
| 02 · similarity/support | Switch cosine/manual heatmaps and select a claim for grouped source scores. | All 98 original-space cosines are calculated. Manual support categories are not probabilities. Optional NLI adds E/C/N bars and cosine-versus-entailment scatter only after actual local inference. |
| 03 · attribution | Advance ten stages from raw claims to source introduction, ID checks, annotated support, repairs and withholding. | Stable NetworkX bipartite positions. Solid green = support; solid red = existing wrong source; orange dashed = uncited support; red dashed/X = nonexistent ID. Final references bind exact snapshots. Repairs are scripted using labels. |
| 04 · metrics | Select independent interventions; inspect numerator/denominator labels and retained baseline claim coverage. | Dynamically computed citation and claim counts. More citations can dilute precision; withholding changes the claim population. A 100% score after withholding says nothing about omitted answers. |
| 05 · thresholds | Adjust threshold, compare validation/test subsets, inspect distributions, accept/withhold markers, confusion matrix and risk/coverage curves. Adjust separate E/C/N thresholds. | 160 simulated imperfect scores, seed 85, including overconfident errors and ambiguous cases. No threshold is optimized or selected; exploratory test-subset views are not a held-out performance claim. |
| 06 · temporal | Change reference date and global/branch scope; compare raw ranking, eligible passages, timeline and winners. | Synthetic metadata with measured lexical retrieval. Eligibility is half-open in time, then authority/revision ranking. An unresolved tied conflict produces abstention. This metadata policy does not infer semantic truth. |
| 07 · pipeline | Select seven scenarios and advance through twelve stages; compare final claims and snapshot references. | Scripted generation, decomposition, reranking and verification architecture. Highlighted failures explain boundaries; they do not establish that a production RAG pipeline was executed. |
| 08 · evidence removal | Remove required sources, switch answer policies and compare initial/final recall, context/KB ID validity, support, unsupported count and coverage. | Calculated annotation-based metrics. Always-answer, supported-only and additional-retrieval policies are transparent scripts. Additional retrieval is explicitly an oracle over the original KB, not measured search quality. |
| 09 · risk weighting | Change weights, compare equal ordinary scores and inspect hard critical-claim gates. | Calculated weighted averages over synthetic support flags. Hypothetical business preferences need domain review; aggregate scores cannot substitute for individual critical checks. |

Temporal eligibility requires `effective <= reference date < until` where an
end date exists, plus matching scope. Among eligible sources, higher authority
wins, then higher explicit revision. All tied winners are retained. If they
disagree on the structured carryover value, the policy reports the conflict
and abstains. It does not silently use retrieval order as an authority rule.

## Export inventory

The generator creates all requested filenames:

- 01: `01_semantic_space_3d.html`, `01_semantic_space_rotation.gif`, `01_semantic_space.png`.
- 02: `02_similarity_heatmap.png`, `02_entailment_heatmap.png`, `02_similarity_vs_entailment.html`.
- 03: `03_claim_evidence_graph.gif`, `03_claim_evidence_graph.html`, `03_claim_evidence_graph.png`.
- 04: `04_grounding_metrics_evolution.gif`, `04_grounding_metrics_dashboard.html`, `04_grounding_metrics_comparison.png`.
- 05: `05_verification_threshold.gif`, `05_risk_coverage_curve.png`, `05_threshold_dashboard.html`.
- 06: `06_temporal_grounding.html`, `06_temporal_grounding.gif`, `06_source_conflict_resolution.png`.
- 07: `07_grounded_rag_pipeline.gif`, `07_grounded_rag_architecture.png`, plus `07_pipeline_interactive.html`.
- 08: `08_evidence_removal.gif`, `08_retrieval_failure_analysis.html`.
- 09: `09_risk_weighted_faithfulness.html`, `09_risk_weighted_faithfulness.png`.

The index, JSON record, artifact manifest and two CSVs complete the local run.
Large HTMLs and intermediate files stay ignored. Preview selection is separate
from export generation and never happens automatically during tests.

## Optional local model inference

The core needs no neural model. Optional execution uses the existing canonical
`.[dev,embeddings]` extra and CPU only:

```powershell
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment semantic-space --with-embeddings
python 06-rag-semantic-search/85-grounding-and-citations/visualize.py --experiment similarity --with-nli --nli-model-dir PATH_TO_PREPARED_LOCAL_SNAPSHOT
```

Sentence embeddings require the already prepared Day 78 MiniLM snapshot at
revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Its default path is reused
without modification. `--embedding-model-dir` can select another local copy of
that exact revision. This command does not prepare/download it.

NLI requires a separately prepared local safetensors classifier with three
explicit `id2label` names: entailment, contradiction and neutral. The program
does not guess `LABEL_0` mappings, download a model or run remote code. It records
snapshot file hashes, CPU settings and premise/hypothesis order. Overlong inputs
are rejected instead of truncated; output scores are not calibrated for this
fictional domain. Missing dependencies/snapshots or failed inference produce
an explicit skipped status and reason. No fabricated replacement predictions
are created; manual categorical labels remain available.

## Implementation and validation

- [visualize.py](visualize.py): entry point, timestamped runs and provenance records.
- [synthetic_data.py](synthetic_data.py): immutable shared fixtures and metadata.
- [visual_core.py](visual_core.py): representations, metrics, temporal/threshold rules,
  attribution steps, scripted retrieval policies and pipeline cases.
- [visual_render.py](visual_render.py): static/GIF exports, offline pages and local index.
- [visual_controls.js](visual_controls.js): accessible native controls and browser calculations.
- [local_inference.py](local_inference.py): optional local-only CPU model paths.
- [tests/test_visual_core.py](tests/test_visual_core.py): count oracles, weights, projections,
  thresholds, temporal boundaries, conflicts and changing answer denominators.
- [tests/test_visual_exports.py](tests/test_visual_exports.py): actual temporary exports,
  HTML navigation, hashes, missing-model status and Python/JavaScript metric parity.

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/85-grounding-and-citations
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
node --check 06-rag-semantic-search/85-grounding-and-citations/visual_controls.js
git diff --check
```

Node.js is only needed for optional JavaScript parity/syntax checks, not to
generate or open the core lab. Tests write to temporary directories and do not
overwrite previews or historical runs. Browser interaction, static image
inspection, numerical tests and author interpretation review are distinct checks.

## Executed visual diagnostic — 2026-12-01

The core full export uses Python 3.11.14, NumPy 2.4.6, pandas 3.1.1,
scikit-learn 1.9.1, Matplotlib 3.11.2, Pillow 12.3.0, Plotly 6.9.0 and
NetworkX 3.6.1. SVD and the verifier simulation use seed 85. Full inputs,
source-code hashes and settings are retained in each ignored run record.
The original analytical diagnostic is a separate historical record.

Each row reports a hypothesis, actual result, interpretation candidate and
limitation. **Every interpretation candidate requires author review.**

| Experiment and hypothesis | Actual calculated/measured result | Interpretation candidate and limit |
|---|---|---|
| 01: contradictory wording can retain nearby representation | C2/S1 original-space TF-IDF cosine is 0.9385; supported paraphrase C5/S1 is 0.3784. Coordinates come from actual SVD, without jitter. | This lexical representation retains shared wording despite contradiction and can undervalue paraphrase. A 3D projection cannot establish original-space distances or deep semantics. |
| 02: relevance does not classify support | Reimbursement contradiction C7/S4 scores 0.9070; changed-date contradiction C9/S7 scores 0.9192. The two heatmaps give continuous scores and independent categorical annotations for all 98 pairs. | Quantity/date changes can preserve lexical relevance. Labels are designed fixture judgments; this does not measure a semantic model's accuracy. |
| 03: ID and support checks reveal different failures | C4→S9 fails referential integrity; C4→S2 resolves but is irrelevant. Scripted repair/withholding retains C1/C3/C4 with three supporting links and all four ordinary metrics equal to 1. | A fully cited retained answer can cover only 3/4 original claims. Repair uses known labels, not learned verification. |
| 04: citation interventions can leave support unchanged | Baseline F/R/P/V = 0.75/0.50/0.40/0.80. Adding a correct C3 citation yields 0.75/0.75/0.50/0.8333; adding an irrelevant C1→S2 yields 0.75/0.50/0.3333/0.8333. | A higher fraction of existing IDs can coexist with lower citation precision. Interventions are independent controls, not observed LLM behavior. |
| 05: an imperfect threshold trades coverage and risk | At 0.75 on all 160 simulated candidates: TP=34, FP=4, TN=76, FN=46; coverage=38/160=23.75%, risk=4/38=10.53%, false acceptance=4/80=5%. At threshold 1, no claim is accepted and risk is N/A. | Selective risk and false acceptance differ because their conditioning populations differ. These are synthetic scores; no threshold was selected and no test-set model performance is claimed. |
| 06: applicability can differ from similarity order | S1-old applies on 2025-12-31; S1-new applies on 2026-01-01. Similarity-only retrieval still ranks S1-old first for the fifteen-day wording. Branch-A has tied applicable authority/revision candidates with values 5 and 7, causing abstention. | Metadata filters resolve known applicability constraints but cannot decide unsupported semantic or authority questions. The authority/revision policy is fictional. |
| 07: failures originate at different boundaries | Seven scripted scenarios traverse twelve displayed stages; wrong citations are revised to S3, contradicted/unsupported numerical claims are rejected, and missing/low-confidence evidence leads to abstention. Retained outputs carry exact references. | The trace explains where checks belong. Generation, decomposition, ranking and semantic verification are scripted; no production RAG or LLM execution is established. |
| 08: retrieval failure can leave known facts unsupported | With no retrieved sources, always-answer returns four unsupported claims; context ID validity is 0 while authoritative-KB ID validity remains 0.80. Supported-only returns no claims (F=N/A, coverage=0); oracle recovery returns three supported claims (F=1, coverage=0.75). | Separate corpus existence, context availability and the released claim denominator. Recovery is an oracle script, not evidence of a successful retriever. |
| 09: equal ordinary faithfulness can hide different impact | Two five-item category scenarios both score 4/5=0.80, but default weights yield 26/27=0.9630 versus 17/27=0.6296. The unsupported-deadline case has one critical failure. | Business priorities change the aggregate. Categories/flags are a separate illustrative risk fixture, not verified financial/regulatory facts; a critical failure remains disqualifying even if its weight is set to zero. |

The expanded source-fitted vocabulary changes cosine values relative to the
three-source analytical run (whose C2/S1 score was 0.9394). This is an expected
configuration difference; the runs are not model-quality comparisons.

**Optional executed inference:** the already cached, pinned MiniLM ran on CPU
with one PyTorch thread, without downloading files. On the same synthetic texts,
dense cosine was 0.9259 for C2/S1, 0.5777 for the supported paraphrase C5/S1,
0.9065 for C7/S4 and 0.9945 for the date-changing contradiction C9/S7. These
are measured embedding scores, not entailment probabilities. They show that
using a learned representation does not turn similarity into support checking.
The optional NLI request was **skipped explicitly** because no prepared NLI
snapshot was supplied; no classifier probabilities were invented. Model revision,
package versions, snapshot file hashes and token limits are retained in the
separate optional run records. These interpretations also require author review.

The core generates **29 artifacts plus the manifest**: ten HTMLs including the
index, seven GIFs, nine PNGs, two CSVs and the JSON run record. Repeated smoke
runs retain their own directories, label reduced-frame animations and do not
overwrite full runs or public preview candidates.

Four preview candidates are deliberately selected: the measured similarity
heatmap, the full attribution animation, the metric-intervention animation,
and the simulated risk/coverage plot. Their sizes and SHA-256 hashes are in
[assets/preview_manifest.json](assets/preview_manifest.json). Full HTML galleries,
other images and raw records remain ignored. Selection is preparation for
review, not a commit or publication approval.

The four selected images total **807,178 bytes**. Each PNG is below 500 KiB and
each GIF is below 1 MiB; the complete selection is below both the inline and
topic preview budgets. GIF candidates preserve all ten educational states.

**Executed run identifiers:** full core `20261201T214403375719Z`, final metric
preview `20261201T214921326628Z`, and final optional CPU embedding diagnostic
`20261201T215149420273Z`. They live under ignored `outputs/visual-lab/` and remain
distinct from the analytical run and reduced-frame smoke tests.

**Final local validation:** 61 tests passed (28 analytical, 30 visual-core and
3 export/CLI/JavaScript-parity tests), without skips. The real temporary smoke
export checks all nine groups, file hashes, GIF frames, 160-DPI PNGs and HTML
navigation. Syntax passed for 653 Python files; 2,499 local links passed across
390 Markdown files; 103 installed packages were compatible. JavaScript syntax
and `git diff --check` passed. No full-curriculum tests or remote CI were run.

Chrome 158.0.8127.89 in local headless offline mode passed 151 core assertions
across nine interactive pages, including rotation, category/claim selectors,
all metric interventions, binary/three-class thresholds, date/scope changes,
seven pipeline cases, twelve removal/policy combinations and zero-weight risk
handling. Another eight assertions passed on the actual embedding HTML. Both
runs had no JavaScript errors or external HTTP requests. The core browser run
logged five Canvas/software-WebGL performance warnings during inspection;
these were not rendering or numerical failures. This is Windows/Chrome evidence,
not cross-browser, mobile, formal accessibility, GitHub-rendering or production
validation. The HTML titles and explicit confusion-matrix colors were checked
after correcting raw Plotly.js configuration; the changed metric preview was
also inspected at the empty-answer state.

Root README files and the module index retain their pre-visual content. The
private study and original analytical Python files retain their earlier hashes.
No commit, push or publication was performed; author review remains pending.

## Interview takeaways

A citation ID can resolve while its source contradicts the claim. A paraphrase
can be supported while scoring below a contradiction. A verifier threshold
changes which claims are released, so report both retained population and risk.
Versioned metadata determines which source is applicable; semantic support
still needs a separate judgment. A complete trace makes a decision inspectable
but does not establish source authenticity or correctness.
