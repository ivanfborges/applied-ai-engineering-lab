# Curation and evidence record

[Português](CURATION.pt-BR.md) · [Repository entry](../README.md)

Curation dated September 18, 2026, based on source revision `b369445`.
Scope: select useful entry points, repair navigation and execution paths, and
make review status explicit. This does not rerun or replace historical
experiment records, certify every scientific statement, or change authorship.

Navigation update on October 8, 2026: the [ML module index](../01-classical-machine-learning/)
now covers implemented topics 16–35 and the root entry includes questions from
32, 33 and 35. The dated selection and validation below remain historical, not
the scope or results of the current checks. See the [validation contract](validation.md).

A separate [stable reference check on October 8, 2026](validation.md#stable-reference-check--october-8-2026)
covers the current review working tree. It does not replace the September
record or approve pending interpretations.

## Delegated technical review — October 8, 2026

The author explicitly delegated technical curation to the AI assistant. The
assistant reviewed nine interpretation items against the local study source,
metric definitions and existing public records, and adopted bounded wording
for the scopes below. **This was an AI-assisted review performed under delegation,
not a personal analysis performed by the author.** The author retains editorial
responsibility; that does not change who performed this review.

| Study / items | Reviewed scope | Decision and retained boundary |
|---|---|---|
| 32 · 32-A/B | [Representation comparison and arithmetic demonstration](../01-classical-machine-learning/32-feature-engineering/notes.md#executed-experiments) | Restrict the ranking comparison to the favorable generator and recorded split; distinguish new history from representation and regularization changes. Retain training-parameter reuse as an arithmetic check, not predictive benefit. |
| 33 · 33-A/B/C | [Recorded training strategies and threshold policies](../01-classical-machine-learning/33-imbalanced-data/notes.md#executed-experiment) | Retain the fixed-score threshold trade-off. Restrict balancing conclusions to measured AP/ROC-AUC/recall; keep fit-size/weight confounding and no test-selected winner. Higher Brier does not identify miscalibration or its mechanism. |
| 35 · 35-A/B/C/D | [Forest record](../01-classical-machine-learning/35-explainability-classical-ml/notes.md#executed-forest-experiment) and [linear control](../01-classical-machine-learning/35-explainability-classical-ml/notes.md#executed-linear-control) | Restrict group reliance to the perturbation protocol; distinguish importance quantities and the gap diagnostic from a support test. Retain reconstruction/agreement and the known-function control as numerical checks, not causal, stability or deployment validation. |

No experiments were rerun for this editorial review. Numerical tables,
configurations and environment records remain historical. The separate visual
experiments in 32/33/35 and interpretation candidates in other topics are outside
this review and retain their pending status. Reports produced by future script
runs start pending: reviewing a dated public interpretation does not pre-approve
new measurements, configurations or explanations.

## Scoped technical review — November 13, 2026

Under the author's authorization to execute the review plan, the AI assistant
reviewed nine interpretation items in the historical study records below.
The review compared local source, evaluation boundaries, metric definitions
and recorded observations. It narrowed/adopted the wording only for these items.
**This is assistant-performed technical review, not personal author analysis or
human approval.** No historical experiment was rerun for this editorial review;
the associated configurations and measurement tables were preserved.

| Study / items | Reviewed record | Decision and retained boundary |
|---|---|---|
| 39 · 39-A/B | [Wine representation comparison (A) and synthetic signal-loss counterexample (C)](../02-unsupervised-recommender-systems/39-pca-in-practice/notes.md#executed-experiments--2026-10-29) | Separate CV selection from an unavailable held-out baseline comparison. Retain the raw-unit counterexample without attributing its whole difference to component count or generalizing below-chance performance. |
| 43 · 43-A/B | [Selected fusion, candidate budgets and metadata-only admission](../02-unsupervised-recommender-systems/43-recommender-systems-ii/README.md#executed-record--november-6-2026) | Weight zero means content-only selection, not a fusion gain. Distinguish candidate recall, final aggregate metrics and rankings; admission is not cold-item relevance. |
| 50 · 50-A/B | [Adjustment, overlap, caliper retention and reuse](../03-statistics-experimentation/50-causal-inference-ii-propensity-score-matching/notes.md#executed-synthetic-study--2026-11-12) | Restrict lower recorded error to the specified generator and ten replications. Preserve target changes under calipers and distinguish frequency reuse from IPW weight concentration. Balance/ESS do not establish identification. |
| 52 · 52-A/B/C | [Comparator strength, homogeneous control and frozen targeting policies](../03-statistics-experimentation/52-uplift-modeling/notes.md#executed-synthetic-study--2026-11-12) | Do not claim T-Learner superiority. Constant-effect economics imply zero true incremental net value; sampled nonzero estimates do not identify profitable subgroups. Fixed capacity is not an optimized treatment fraction. |

The separate visual interpretations, PCA records B/D, other studies and future
run reports are outside this scope and retain their pending status. Automated
checks are recorded separately; passing them does not expand this review.

Navigation now uses eight complementary entry questions, adding PCA (39),
ranking evaluation (44) and propensity adjustment (50) to the original five.
The former highlights 32/33/35 remain in the full inventory and ML index.
Their October review and all dated validation records remain historical.

## Deep Learning review queue — November 19, 2026

Under authorization to execute the review plan, the AI assistant compared the
local implementations and dated analytical records below and prepared this
queue. **This is assistant-performed technical curation, not personal author
analysis or approval.** No historical measurement, table or interpretation
status was replaced. Existing automated checks are separate evidence.

| Study | Question and record | Technical boundary retained | Decision owner / status |
|---|---|---|---|
| 54 | [What do finite differences and microbatch agreement establish?](../04-deep-learning/54-backpropagation/notes.md#executed-study--2026-11-18) | Agreement supports the stated derivatives at tested parameters. Training loss reduction on the same synthetic curve does not establish generalization or convergence guarantees. | Author: adopt, narrow or rewrite the interpretation; pending. |
| 58 | [Does preserved forward scale imply stable gradients?](../04-deep-learning/58-weight-initialization/notes.md#executed-study--2026-11-18) | Distinguish second moment from variance, loss adjoints from a fixed output probe, and initialization diagnostics from supervised training. One probe is not a Jacobian spectrum. | Author: confirm the explanatory scope; pending. |
| 60 | [What follows when this RNN succeeds and gated models fail?](../04-deep-learning/60-rnn-lstm-gru/notes.md#executed-study--2026-11-19) | Preserve the observed failure of the hypothesized gated advantage under this seed/budget. Accuracy alone does not identify vanishing gradients or rank architectures generally. | Author: review the rejected hypothesis and alternative explanations; pending. |
| 61 | [Is reconstruction error a measure of rarity?](../04-deep-learning/61-autoencoders/notes.md#executed-study--2026-11-19) | Retain mechanism-specific misses and the independent normal calibration. Ranking, alert policy and deployment prevalence are distinct; the PCA bound concerns the centered training objective. | Author: review the anomaly assumptions and practical limit; pending. |
| 62 | [What does the selected holdout score establish?](../04-deep-learning/62-pytorch-training-loop/notes.md#executed-study--2026-11-19) | Validation selects epoch and architecture before one selected-model test evaluation. The NumPy, PyTorch analytical and visual protocols are distinct, synthetic exercises. | Author: review the evidence and generalization limits; pending. |

These five items are a selected queue, not an exhaustive scientific review of
Days 53–62. Separate visual results, unlisted studies and future executions
remain outside it. The root now adds Day 62 as a ninth technical entry question;
the full inventory and roadmap are preserved. Permission to edit and passing
tests do not promote any candidate to a personal conclusion.

## NLP, Transformers and LLMs review queue — November 26, 2026

Under authorization to complete the module review plan, the AI assistant
compared the local analytical implementations and dated records below and
prepared this selected queue. **This is assistant-performed technical curation,
not the author's personal analysis or approval.** Historical measurements,
configurations and interpretation statuses remain unchanged. Automated checks
are separate evidence; none of these historical training runs was repeated for
this documentation update.

| Study | Question and record | Technical boundary retained | Decision owner / status |
|---|---|---|---|
| 67 | [Does teacher-forced accuracy describe free-running generation?](../05-transformers-llms/67-transformer-architecture-i/notes.md#execution-record--2026-11-25) | The fixed synthetic reversal run has different token accuracy but equal sequence exact match under the two evaluation modes. Disjoint sequences do not establish translation, length generalization or a model ranking; the cause of individual errors was not investigated. | Author: adopt, narrow or rewrite the interpretation of the two metrics; pending. |
| 73 | [Can CLM and MLM loss values rank pretraining objectives?](../05-transformers-llms/73-llm-pretraining/notes.md#execution-record--2026-11-25) | Visibility, scored positions and entropy references differ. The excluded-combination split changes empirical support; the train/validation gap alone does not identify memorization. No independent test or real-text evaluation was performed. | Author: review the entropy-reference and generalization interpretation; pending. |
| 77 | [What does a valid structured response still fail to guarantee?](../05-transformers-llms/77-structured-outputs/notes.md#execution-record--2026-11-26) | Fixtures separate parsing, types, arithmetic and exact reference gates; the known synthetic reference is an unusually strong oracle. The [separate visual record](../05-transformers-llms/77-structured-outputs/VISUAL_LAB.md#execution-record--2026-11-26) adds toy permission controls and assumed retry models, not a deployed authorization or reliability guarantee. | Author: review the boundary among contract, factual evidence, retries and permission; pending. |

The root adds Days 67 and 77 as two complementary entry questions. Day 73 remains
in this queue and the complete inventory. Selection is not personal endorsement;
other studies, separate visual interpretations and future measurements retain
their own review status. Do not promote these candidates in bulk because tests
passed or editing was authorized.

## Embeddings, semantic search and RAG review queue — December 2, 2026

Under authorization to complete the module review plan, the AI assistant
compared the implementations, metric definitions and existing dated records
below. **This is assistant-performed technical curation, not personal author
analysis or approval.** Results are historical; no benchmark was rerun for this
editorial selection. Numerical regression checks are separate evidence.

| Study | Question, configuration and dated record | Observed result and interpretation candidate | Boundary / decision owner |
|---|---|---|---|
| 83 | [Why did fusion not win?](../06-rag-semantic-search/83-retrieval-strategies/VISUAL_LAB.md#executed-records--december-1-2026) December 1: 100 fictional documents, five answerable reserved queries; K=5, branch depth 15; alpha=.75 and RRF c=10 selected on six development queries. | Mean Recall@5: dense .900, weighted .867, RRF .727; corresponding nDCG .927/.892/.782. Full candidate coverage did not preserve dense's final ranking; the unsupported query still returned documents. | One designed fixture, not a general dense-versus-hybrid ranking or answer-quality result. Author: review the failure mechanisms and synthetic judgments; pending. |
| 84 | [Does less redundancy preserve required evidence?](../06-rag-semantic-search/84-reranking/VISUAL_LAB.md#executed-local-records--2026-12-01) December 1: 60 fictional documents, four queries, pinned CPU encoders; K=10, k=3, lambda=.5. | Cross-encoder + MMR reduced mean cosine redundancy .72132→.64090 but nDCG .90814→.82100 relative to cross-encoder alone. For the default deadline selection, no added extraction budget recovered the four designated intervals already excluded upstream. | Designated-source loss does not prove loss of every semantically equivalent fact. Four-query ranking means are separate from the one-query warm timing grid; no LLM quality result. Author: review the relevance/diversity/evidence trade-off; pending. |
| 86 | [Can a faithful answer still fail?](../06-rag-semantic-search/86-rag-evaluation/notes.md#executed-synthetic-diagnostic) December 1: three fictional questions and twelve fixed annotated scenarios. | Missing evidence has CP=1, claim recall=.5, faithfulness=1; a complete context with an incomplete answer also has faithfulness=1 and completeness=.5. The archive answer is faithful to its supplied context but not the current reference. | Annotations and formulas expose independent failure dimensions, not empirical LLM/judge accuracy. Twelve scenarios are not twelve independent questions; the separate visual fixture is not this record. Author: review source authority, labels and interpretation; pending. |
| 88 | [Can more cache hits mean fewer useful answers?](../06-rag-semantic-search/88-rag-in-production/VISUAL_LAB.md#executed-record--2026-12-02) December 2: seed 42, 1,500 paired synthetic requests, versioned exact + fallback versus semantic cache at .97. | Exact hits 11.73% versus semantic hits 34.07%, but useful/request 70.33% versus 61.47%. In the separate 240-request golden workload, short context retained 95.42% technical availability while useful rate fell to zero. | Modeled durations/costs and planted quality labels, not measured service performance. The golden control is separate from the 1,500-request comparison; nominal intervals ignore family dependence. Author: review freshness, usefulness and cache/release assumptions; pending. |

Days 84 and 88 are two complementary root entry questions, not endorsements of
their configurations. All four interpretations and synthetic judgments remain
pending personal author review. Other studies, separate phases and future runs
retain their existing status; passing tests does not approve them in bulk.

## Agents review queue — December 7, 2026

Under authorization to complete the module review plan, the AI assistant
compared the implementations and existing dated records below. **This is
assistant-performed technical curation, not personal author analysis or
approval.** Historical configurations, measurements and interpretation status
are preserved; no experiment was rerun for this editorial selection.

| Study | Question, configuration and dated record | Observed result and interpretation candidate | Boundary / decision owner |
|---|---|---|---|
| 96 | [Does selective review necessarily save work?](../07-agents/96-human-in-the-loop/notes.md#local-execution-record--2026-12-03) December 3: three seed pairs, each with 10,000 validation and 10,000 test actions; seven fixed thresholds, assumed reviewer detection .90 and false rejection .05. | All three validation populations selected threshold zero, duplicating full review. Held-out review retained 149/163/147 harmful executions; selected review saved no workload under this configuration. | Constructed costs, impacts and reviewer behavior, unlimited instantaneous capacity; not evidence that full review is generally best. The later SQLite/queue laboratory is a separate protocol. Author: review policy assumptions and residual harm; pending. |
| 98 | [Can a successful trace hide task failure?](../07-agents/98-agent-observability/experiments.md) December 3: five scripted tasks, declared tokens/prices and logical durations. | Operational completion was 3/5; evaluated success 2/5. All spending totaled USD .0608: .0304 per evaluated success versus .01216 per attempted task. Failed attempts still consume resources. | Supplied semantic labels, hypothetical billing and synthetic time, not provider usage or service P95. The later local OpenTelemetry demo does not turn these fixture quantities into measured service results. Author: review outcome labels and accounting scope; pending. |
| 99 | [Did a timed-out action actually commit?](../07-agents/99-conversational-agent/experiments.md#e1-integrated-support-scenario-fixture) December 4: 19 authored scenarios, 28 requests, five mock API attempts and eight distinct handoffs; fresh SQLite fixture per scenario. | A post-commit timeout reconciled a receipt with one API attempt. When receipt lookup was unavailable, cancellation remained committed while the response reported an unknown-outcome handoff; repeated confirmation made no additional API call. | Synchronous local transactions and a constructed grammar, not remote exactly-once execution, independent language evaluation or human resolution. Author: review uncertainty handling and authority boundaries; pending. |
| 100 | [Does more acceptance mean more correct completion?](../07-agents/100-agent-project/VISUAL_RESULTS.md#2026-12-04--paired-synthetic-evaluation-and-recorded-runtime-traces) December 4: 10,000 paired synthetic tasks, seed 100, strategies A–D. | B accepted 88.33% with 19.18% incorrect acceptance; D accepted 74.18% with 3.52% incorrect acceptance. Raising D's age limit 300→1,000s increased correct completion 70.66→73.00% and incorrect acceptance 3.52→5.51%. | A–D are not single-factor ablations. Vectorized simulation is separate from the nine recorded controller scenarios; latency/cost are modeled, not 10,000 measured controller executions or real billing. Author: review freshness, correctness and cost trade-offs; pending. |

Day 99 replaces the overlapping Day 77 question in the bounded root selection,
which remains at thirteen questions. Day 77 stays in the complete inventory and
its dated curation record; it was not removed or downgraded. These four items
are a selected review queue, not blanket approval of Days 89–100, separate visual
interpretations or future runs. Passing tests does not settle personal conclusions.

## Selection

The five entry points cover complementary questions: lifecycle (16), evaluation
boundaries (17), model assumptions (18), numerical implementation (6), and
causal reasoning (13). Each has executable source and explanations. Topics 13 and 16–18 have
public tests; topic 6 has no dedicated automated test file in this revision
and is selected for code inspection, not as equally tested software.
Other studies remain in the complete inventory; none was deleted or downgraded
solely because it is educational. The curriculum remains a learning resource.

## Author review still pending

| Study | Where the candidate interpretations are recorded | Review decision still needed |
|---|---|---|
| 16 · Pipeline | [README experiment records](../01-classical-machine-learning/16-end-to-end-ml-pipeline/README.md), [notes](../01-classical-machine-learning/16-end-to-end-ml-pipeline/notes.md) | Confirm whether to adopt, narrow or rewrite the proposed explanations for the churn, leakage, search and drift simulations. Keep the synthetic-data and single-configuration limits. |
| 17 · Validation | [Notes](../01-classical-machine-learning/17-validation-and-leakage/notes.md), [visual guide](../01-classical-machine-learning/17-validation-and-leakage/VISUAL_GUIDE.md) | Review the explanations for feature-selection optimism, repeated-entity recognition and validation design; select any new public previews separately. |
| 18 · Regression | [Notes](../01-classical-machine-learning/18-linear-regression-theory/notes.md), [visual guide](../01-classical-machine-learning/18-linear-regression-theory/VISUAL_GUIDE.md) | Review coefficient recovery, residual orthogonality under misspecification, Ridge trade-offs and proposed public visual selections. |

These are review items already labeled in the source material. No personal
approval is inferred from test success or permission to edit the portfolio.
Before promoting a candidate to an author conclusion, record the decision,
its scope and any wording changes. Unlisted topics are not thereby certified
as scientifically reviewed in full.

## Repairs and validation scope

- The pipeline folder was renamed to `16-end-to-end-ml-pipeline`; its README
  commands, smoke-test registry, Git preview rules and profile links still
  used the previous name. They now target the implemented directory.
- Six pipeline image links pointed to absent files. The README now documents
  local generation instead of embedding unavailable previews. No figures or
  experimental values were regenerated for this editorial repair.
- English remains the technical entry; Portuguese navigation and methodology
  are provided in separate documents. Detailed topic files retain their language.
- Use `python scripts/validate_repo.py all` for syntax, local-link checks,
  isolated test files and headless smoke tests of registered Streamlit apps.
  Smoke checks do not certify every widget state, browser layout or notebook.
- Dependencies remain the declared ranges in `pyproject.toml`, not a frozen
  numerical environment. Historical runs retain their originally reported
  configurations; results from them are not represented as new measurements.

There is no real-data benchmark, live service, production impact or new
human interpretation approval in this curation delivery.

Verified on September 18, 2026: syntax for 133 Python files, 218 local links
in 85 Markdown files, 276 tests across 25 isolated files, and all six registered
Streamlit smoke checks passed on Windows with Python 3.11.14 and Streamlit 1.64.0.
These checks do not approve the interpretation candidates above.
