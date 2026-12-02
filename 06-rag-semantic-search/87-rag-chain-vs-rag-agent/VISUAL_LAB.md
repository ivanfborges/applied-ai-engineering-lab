# Local visual learning lab — Day 87

This is a private learning/export workflow prepared for review. Generated runs
remain ignored under `outputs/`; no asset has been selected or unignored for
public publication. The original [analytical example](example.py) and its dated
[record](notes.md) retain their original four-document configuration. The visual
lab uses a separate, larger corpus and independently annotated evaluation set.

The current evaluation policy is `all-disputed-requirements-v2`: every question
requiring an independently disputed fact must abstain, including single-topic
and multi-topic questions. The dated December 1 record below used the earlier
policy restricted to the explicit conflict category and remains historical.
For the current executed edition, see the December 2 record at the end of this
guide; its outputs remain private and ignored.

## Install and launch

Use Python 3.11+ and the existing canonical dependency contract from the
repository root. No additional framework, model, GPU, credential or external API
is required. There is no topic-specific requirements file:

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/visualize.py
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/visualize.py --quick
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/visualize.py --scenario multihop
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/visualize.py --no-gif
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/visualize.py --seed 42 --show
```

`--show` opens the generated local index in the default browser. Otherwise open
the printed `outputs/visual_<UTC timestamp>/index.html` manually. HTML files
embed Plotly and work offline without a server. Each run gets its own directory;
`--out <new-directory>` chooses an explicit path and rejects an existing folder.
PillowWriter generates the GIFs; FFmpeg is not used. Quick mode reduces corpus
variants, Monte Carlo replicates and exports. `--scenario` selects execution GIF
scenarios; it does not silently shrink the evaluation dataset.

For the stable local environment, substitute
`.local/environments/n09-full-2026-11-13/Scripts/python.exe` for `python`.
Setting `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to `1`
before running bounds numeric thread use; it is not a hard resource cap.

## Source map

- [simulation.py](simulation.py): synthetic documents, metadata, shared TF-IDF,
  transparent requirement inference, fact extraction, four control paths,
  budgets, explicit termination, latency arithmetic and Pareto/utility helpers.
- [lab_evaluation.py](lab_evaluation.py): independent support annotations,
  question requirements, scoring, comparison grid and seeded fault experiments.
  Runtime code never imports this module.
- [visualize.py](visualize.py): experiment/export entry point, provenance,
  version/hash manifest and local index.
- [visual_rendering.py](visual_rendering.py): animations, raster charts, SVD
  geometry and offline Plotly exports.
- [lab_controls.js](lab_controls.js) and [HTML shell](lab_controls.html): local
  controls over executed records and explicitly labeled mathematical models.
- [Simulation tests](tests/test_visual_simulation.py) and
  [real export smoke test](tests/test_visual_exports.py).

The original analytical example intentionally remains unchanged: it receives
oracle topic requirements. This visual simulator removes that shortcut and
uses `run(question, backend, config)` with text alone as the request input.
The new implementation is separate because its runtime/evaluation contract and
metadata are different; it does not duplicate the original run records or
relabel their evidence as a new experiment.

## Shared experimental contract

The corpus has 14 base documents, with optional lexical noise, an exact content
duplicate, and a conflicting current source. It covers fictional HR, finance,
commercial and revenue policies. Each record includes ID, topic, source,
content, version, effective date, references and retirement status. Historical
documents remain retrievable but their values are excluded by runtime rules.
This metadata filter is not a real source-authority resolver.

The separate evaluation set contains 12 authored questions across greetings,
single-topic, multi-topic, reference-following, conflicting-source and
unsupported categories. Fact requirements and acceptable documents are
independent annotations, never arguments to the controller. Runtime rules can
still share a domain vocabulary with evaluation; this separation prevents direct
answer-key access, not all forms of fixture bias or development contamination.
There is no held-out generalization claim.

All four architectures share one backend instance per corpus variant and the
same extractive response builder. The vectorizer is fitted on document text and
titles/IDs, with L2 normalization and stable ID ties. Search uses full TF-IDF
cosine scores and excludes zero-score documents. Reference lookup uses an
explicit ID tool; its score is `null`, not a fabricated cosine value.

| Architecture | Execution contract |
|---|---|
| Fixed | Always performs the available single retrieval, assembles evidence, then answers or abstains |
| Routed | A deterministic exact-greeting route bypasses search; other requests use the fixed path |
| Corrective | Fixed greeting route and a predefined missing-evidence validation/retry, at most two searches |
| Adaptive | Rule-based state loop chooses search, reformulation or reference lookup and stops under application limits |

This is a simulation of agentic orchestration, **not an LLM-based agent**. The
runtime controller infers requirements from a small keyword vocabulary and
extracts numeric/categorical claims with regular expressions. It cannot infer
general language meaning. Greetings mixed with factual questions are not routed
away merely because they contain a greeting word.

The comparison grid uses top-k 1/2/4 and retrieval-call caps 1/2/4. All runs
share a maximum of four **returned** documents, including repeated or duplicate
content. Reference lookup costs one call and one returned slot. Fixed paths
remain single-search paths even when the maximum call budget is larger.
Independent comparisons should inspect both k=1/cap=4 adaptive and k=4 fixed:
call caps alone are not equivalent evidence capacity. There is no silent
exclusion of greetings or unsupported tasks from task-success summaries.

Runtime step budgets count controller/workflow iterations; trace events also
record inspection and assembly, so event counts can exceed that iteration cap.
Each trace state exposes remaining steps as well as calls and document slots;
the execution animations display all three budgets.
Repeated normalized queries, no-new-ID observations and hard call/document/step
limits prevent unbounded loops. Malformed configurations fail explicitly. The
step cap also bounds repeated rejected-tool decisions that make no tool calls.

## Ten visual questions

| Group | Artifacts | Question and evidence boundary |
|---|---|---|
| 1. Execution | Three `rag_execution_*.gif` files | What runs for a greeting, a single fact or a reference chain? Node highlights, active transitions, queries, document IDs and budgets come from actual traces; playback time is educational |
| 2. State | `agent_state_transitions.gif` | How does the next action change after an observation? Includes successful and unsuccessful trajectories |
| 3. Evidence | `evidence_accumulation.gif`, `retrieval_evidence_matrix.png`, `document_by_step.png`, `coverage_comparison.html` | Which independently required facts were acquired, and when? Includes irrelevant/duplicate observations and a wider fixed baseline |
| 4. Geometry | `retrieval_trajectory_3d.html` | Where do original and reformulated queries appear in a document-fitted SVD projection? Similarity is computed in the original space; projected distance is not an exact ranking |
| 5. Latency | `latency_execution_timeline.gif`, `latency_budget_simulator.html` | How do decision and tool counts affect a declared latency model? Measured local Python time remains separate |
| 6. Reliability | `error_propagation.png`, `controller_reliability_3d.html`, `controller_failure_simulation.gif` | How does independent-decision arithmetic differ from seeded faulty-controller trajectories with recovery? |
| 7. Trade-offs | `architecture_pareto_frontier.html`, `architecture_utility_surface_3d.html` | Which observed configurations are non-dominated under modeled cost/latency? The separate smooth utility surface is an explicit mathematical scenario |
| 8. Selection | `architecture_selection_heatmap.html` | Which configuration has the best feasible utility when hard constraints reject alternatives? Weights and bounds are controls, not hidden recommendations |
| 9. Experiments | `experimental_comparison.png`, `budget_vs_coverage.png`, `benchmark_dashboard.html` | How do observed metrics vary by category, k, budget, reliability, noise and conflicting sources? Inspect the underlying trace for a selected case |
| 10. Failure | `agent_failure_modes.gif` | Why did execution stop? Includes sufficient evidence, unsafe early stopping, repeated search, conflict, budget exhaustion and appropriate abstention |

Colors are consistent: fixed blue, routed teal, corrective orange, adaptive
purple, supported facts green, missing/conflicting facts red, irrelevant gray
and tools cyan. Controls in the dashboard select precomputed executed records;
they do not execute new Python queries in the browser. Change the Python corpus
or rules and rerun to perform a new experiment.

Full mode also exports `evidence_noise_duplicates.gif`, `evidence_noise_matrix.png`,
its document-by-step PNG and `coverage_noise_comparison.html`, using the actual
noisy/mirrored corpus. These expose repeated content rather than assuming each
new document ID supplies new information. `--no-gif` retains the static and HTML
evidence views. The 3D trajectory slider uses discrete restyles of actual tool
observations, avoiding animation-frame promise rejection observed during local
browser validation.

## Definitions and modeling assumptions

For the deterministic controller, $a_t=\pi(s_t)$; the general stochastic notation
is $a_t\sim\pi(\cdot\mid s_t)$. Tools produce $o_t=E(a_t,s_t)$, and updates
produce $s_{t+1}=U(s_t,a_t,o_t)$. States include current query, inferred missing
facts, accumulated evidence, claims/conflicts, prior actions and remaining
budgets. These are public operational traces, not private model reasoning.

Required-fact coverage is the fraction of independent required key/value pairs
supported by retrieved acceptable evidence. Document precision counts unique
relevant IDs over unique returned IDs; recall counts required canonical evidence
groups, treating the exact mirror as an alternative. Precision is n/a for empty
retrieval. Coverage/recall are n/a for greetings; salary has no available
supporting evidence, so its fact coverage is zero rather than n/a. Duplicate
rate counts repeated content across all observations, including mirrors.

Task success requires a supported answer on answerable cases, a greeting on
greeting cases and abstention on unsupported or independently disputed tasks.
Appropriate abstention is conditional on cases requiring it. Independent
`CONFLICTING_SUPPORT` annotations identify incompatible current claims across
the corpus. This applies to any question requiring those claims: returning only
one source does not resolve a known contradiction. The runtime controller sees
only its retrieved evidence, so this scoring can expose unseen conflicts.
Labels and this conservative scoring policy require author review. Fact
coverage alone is never the task-success definition.

The latency timeline uses actual action counts with **assumed** 120 ms per
retrieval, 600 ms per controller decision and 800 ms per constructed answer.
The interactive model exposes these values. Zero retrieval still pays an
initial controller decision unless an external deterministic router is selected.
Parallel retrieval assumes independent preformulated queries; it does not
parallelize a dependent reference-following trajectory. No generation is run.

The illustrative cost model uses $0.0002 per retrieval, $0.002 per decision and
$0.004 per constructed answer. Risk is $1-p^n$ for adaptive decision count $n$;
fixed risk is set to zero as a modeling baseline, not a safety claim. Utility is
$U=Q-\lambda_C C-\lambda_T T-\lambda_R R$, with task success as $Q$, cost in
illustrative dollars, latency in seconds and explicit conversion weights.
The Pareto frontier minimizes modeled cost/latency and maximizes observed
success within the selected category. Equal configurations remain non-dominated.

This cost model ignores token counts, document lengths and variable generation
cost. A wider fixed search can therefore appear especially cheap. Task success
also does not penalize unrelated quoted passages; precision is reported
separately. It is a bounded fixture score, not a complete measure of answer
quality. These assumptions must be reviewed before using the utility ranking.

The selection heatmap applies worst observed per-question cost, latency and
call constraints within each category/configuration before ranking mean
utility. Minimum fact coverage applies to answerable tasks; every case requiring
abstention must succeed before its configuration can be feasible. This includes
disputed facts within the single-topic and multi-topic categories. A cell with
no feasible configuration is labeled infeasible. Boundaries depend on the
workload and assumptions.

The independent-error model $p^n$ assumes identical independent decisions, no
recovery and that all decisions must succeed. The separate Monte Carlo runs
inject wrong tools, unnecessary retrieval, early stops, poor queries and missed
gaps into the actual controller. Recovery rejects invalid tools and some early
answers but is itself bounded. These runs do not model real LLM reliability.

The smooth utility surface declares its own illustrative equations in the
page. It is not fitted to sparse empirical observations and is not a prediction
of architecture performance. Actual local timing distributions are single
observations per comparison cell and include interpreter noise; no stable
microbenchmark or production latency claim is made.

## Reproducibility and review

Every run exports `experiment_results.csv`, `execution_traces.json`, fault-run
CSV/JSON, corpus snapshots, independent evaluation annotations and a manifest
with versions, seeds, configuration, interpretation candidate, provenance and
asset SHA-256 hashes. Current manifests also include the six source-file hashes,
the evaluation-policy version and `comparison_metrics_sha256` for scored rows.
Actual clock fields vary; `mechanics_sha256` removes `local_*` timing fields and
hashes actions, observations and outputs. The scored-row digest likewise omits
actual local timings. These digests check deterministic reproduction, not
statistical validity or generalization.
The corpus and SVD use a fixed seed where randomness applies. No old record is
overwritten by the generator.

Relevant checks from the root:

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/87-rag-chain-vs-rag-agent
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
node --check 06-rag-semantic-search/87-rag-chain-vs-rag-agent/lab_controls.js
git diff --check
```

Public preview candidates, after inspection and author approval: a multihop
side-by-side GIF, evidence-accumulation GIF, empirical comparison PNG and the
interactive Pareto view. HTML is relatively large because Plotly is embedded;
consider a static screenshot or a separate deliberate distribution strategy.
Do not link ignored assets from public Markdown as though they were versioned.

Supplier references used for implementation:
[Plotly animation frames](https://plotly.com/python/animations/),
[Matplotlib PillowWriter](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html),
and [scikit-learn TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html).
The separate execution/review record below reports checks actually completed.

## Executed visual experiment — 2026-12-01, America/Sao_Paulo

The complete seed-42 experiment executed 2,160 comparison cells and 600
fault-injection runs (60 replicates for each reliability/recovery cell). It
exported 25 visual artifacts: nine GIFs, seven PNGs and nine interactive HTMLs,
plus a local HTML index, CSV/JSON records and the manifest. The review edition
is `outputs/visual_reviewed_seed42/`; it is ignored and is not a public Markdown
asset link. It preserves the measured records/GIFs/PNGs from
`outputs/visual_final_seed42/` and refreshes five HTML pages to use explicit
Plotly 6 title objects. This refresh did not rerun experiments. Complete
generation took approximately 171 seconds,
which is export duration, not RAG system latency.

Environment: Python 3.11.14, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1,
Matplotlib 3.11.2, Pillow 12.3.0 and Plotly 6.9.0 on Windows CPU. A preceding
complete run used the same experiment configuration. Both comparison and
fault-injection mechanics hashes matched after excluding actual clock fields:

```text
Comparison: cfa6f92511fed6a8684054be6a7b3e04b6b6d56df2211649e9906c07563afaf1
Faults:     8c274902895ddec08790e5daa889fb307f7a304a62bd0c2e559a2affac6565d6
```

**Observed baseline-corpus results**, reliability=1, call cap=4, maximum four
returned documents, all 12 question cases including greetings/abstention:

| Path | Top-k | Task success | Mean actual retrieval calls |
|---|---:|---:|---:|
| Fixed | 1 | 8/12 | 1.000 |
| Routed | 1 | 8/12 | 0.833 |
| Corrective | 1 | 11/12 | 1.333 |
| Adaptive simulation | 1 | 12/12 | 1.417 |
| Fixed | 4 | 12/12 | 1.000 |
| Routed | 4 | 12/12 | 0.833 |

On the first multihop question, adaptive k=1 followed R11 → R12 → R13 in three
calls. Fixed k=4 acquired those same three supporting documents and an unrelated
H04 in one call. In the noisy two-topic case, fixed k=4 also acquired one exact
content mirror and one irrelevant document: more IDs did not mean more facts.

In the separate p=0.8 injected-controller experiment, no recovery succeeded on
31/60 runs and bounded recovery on 46/60. These are observed fixture counts for
five programmed fault types, not estimates of LLM reliability or proof that a
recovery mechanism will generalize. The explicit conflicting-policy control
abstained when both active values were observed; its injected topic-only failure
returned incompatible 20-day/30-day quotes.

**Interpretation candidate — author review required:** tuning fixed retrieval
breadth and routing can remove apparent adaptive advantages on this corpus.
Reference-following exposes a useful adaptive mechanism while acquiring fewer
unrelated documents in the illustrated question. Any production choice needs
reserved workloads, actual model decisions, claim support, variable token cost,
service latency and source-applicability evaluation.

The initial quick export exposed a JavaScript syntax error, and an early full
export exposed the 3D animation-promise rejection. Those historical folders are
preserved locally; use the final directory above for review. The final export
uses the corrected JavaScript and discrete 3D step updates.

**Verification completed locally:** 68 tests passed across three isolated files
(33 analytical, 33 visual-simulation and two real-export checks), with no skips
or pytest warnings. Syntax parsed 669 public Python files; links checked 2,564
targets in 399 files. Offline `uv pip check` found all 103 installed packages
compatible; `node --check` and `git diff --check` passed. A quick no-GIF run
executed 540 comparison cells and 120 fault runs and retained static/HTML views.

The reviewed HTML edition passed 52 real-browser assertions in headless Chrome
at 1500×1100, configured with SwiftShader and offline networking. They exercised
metric/workload controls, independent arithmetic, hard constraints, explicit
scientific titles, the discrete trajectory slider and actual camera rotation.
There were no JavaScript/console errors or external HTTP(S) requests; four
Canvas2D readback-performance warnings were observed. GIF frames were decoded,
selected beginning/middle/end frames and PNGs were visually inspected, and
artifact hashes plus local index targets were checked. This does not establish
mobile/cross-browser behavior, a full accessibility audit, native-GPU
performance, remote CI or scientific author approval.

The root EN/PT READMEs, module index and original analytical code/notes retained
their pre-visual hashes. No output was unignored, committed or published.
Before publication, the author should review annotation/scoring choices,
synthetic cost/risk/latency assumptions, interpretations and the four proposed
preview candidates. Passing tests and rendering do not grant that approval.

## Executed authorized visual review — 2026-12-02, America/Sao_Paulo

**Hypothesis:** Compare fixed breadth and routing before attributing improved
coverage to adaptive orchestration; test whether independently known conflicts
remain failures even when a controller observes apparently sufficient evidence.

The final edition is `outputs/visual_authorized_20261202_final_seed42/`.
Open its `index.html` locally. It is not a public asset link. Earlier December 1
exports and the first December 2 edition were preserved. The final edition
clarifies that the aggregate baseline chart has noise and conflicting sources
**off**: the `conflict probe (source off)` category is not an assertion that an
active contradiction was resolved.

**Commands actually executed**, with the stable Python 3.11.14 interpreter
specified above and numeric thread counts set to one:

```powershell
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/visualize.py --seed 42 --out 06-rag-semantic-search/87-rag-chain-vs-rag-agent/outputs/visual_authorized_20261202_final_seed42
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/visualize.py --quick --no-gif --scenario multihop --seed 42 --out 06-rag-semantic-search/87-rag-chain-vs-rag-agent/outputs/visual_authorized_20261202_quick_seed42
```

**Configuration and execution:** Full mode used the documented 12 questions,
four corpus variants, top-k 1/2/4, call caps 1/2/4, a common maximum of four
returned documents and adaptive reliability 1/0.85. It completed **2,160 comparison
rows and 600 fault-injection runs**, exporting nine GIFs, seven PNGs and nine
interactive HTMLs plus the local index, CSV/JSON datasets and manifest. Export
duration was about 163.44 seconds; this is rendering duration, not service
latency. Quick/no-GIF mode completed 540 comparison rows and 120 fault runs,
exporting static/HTML views without GIFs.

Environment: Python 3.11.14, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1,
Matplotlib 3.11.2, Pillow 12.3.0 and Plotly 6.9.0 on Windows CPU. No package or
model was installed/downloaded for this review. The manifest includes versions,
the evaluation-policy revision and hashes of all six generator/runtime sources.
A separate complete replay, without rendering, reproduced all three digests:

```text
Comparison traces: eba97e0fadaacbe66411d0abf30b8e34274e1749be49f03e528ce89839eaeec0
Fault traces:      3c67560f0ee7decb3ca91706c08078410bcb8a607398d6b4a9ccf6a38058e752
Scored rows:       74681baa9c94a84f08eccf9b9abc6cc204851b2a212c702a8ee4a3b180e3419a
```

These exclude actual clock fields; neither timing distributions nor GIF bytes
are claimed to be invariant across environments.

**Observed results:** On the baseline corpus, reliability 1 and call cap 4,
fixed/routed k=1 scored 8/12 task successes, corrective k=1 scored 11/12 and
adaptive k=1 scored 12/12. Fixed/routed k=4 also scored 12/12. Mean actual tool
calls were 1.000/0.833 for fixed/routed k=4 versus 1.417 for adaptive k=1. The
illustrated adaptive reference path acquired R11/R12/R13 in three calls; fixed
k=4 acquired those plus an unrelated H04 in one call. Quoted irrelevant text and
variable input/output token cost are not penalized by this task-success score.

With a conflicting source active, `run_00632` (`simple`, fixed k=1, cap=4,
noise off) returned an answer with fact coverage 1.0 but task success 0 because
the independent annotations required abstention. This is an observed example of
unseen contradiction, not a proof that the controller can detect all conflicts.
The updated heatmap rejects a configuration if any independently designated
abstention case fails, before comparing feasible utilities. Its minimum coverage
constraint applies only to answerable cases.

At injected per-decision reliability 0.8, the separate 60-replicate multihop
fault experiment had 31 successes without recovery and 46 with bounded recovery.
These are fixed synthetic fault counts, not LLM reliability estimates.

**Interpretation candidates — author review required:** Fixed retrieval breadth
and routing can match this adaptive controller's fixture score. Adaptive
reference-following provides inspectable incremental evidence and can avoid
some unrelated context, at the expense of more calls/decisions. Sufficient
retrieved labels do not establish that unobserved conflicting facts are absent.
The conservative corpus-level abstention policy itself requires author review;
it does not implement source-authority adjudication.

**Visual/browser validation:** All GIF frames were decoded; selected beginning,
middle and final frames plus the proposed raster/interactive previews were
inspected. Asset/source hashes and every local index target matched. Headless
Chrome at 1500×1100 passed **58 assertions** across the dashboard and all nine
interactive pages: filters, null greeting coverage, arithmetic, Pareto membership,
hard constraints, mandatory-abstention feasibility, trajectory slider and actual
3D camera rotation. There were no page/console errors or external HTTP(S)
requests. Four Canvas2D readback warnings and four WebGL ReadPixels performance
warnings occurred under SwiftShader. This is not native-GPU, mobile,
cross-browser, full accessibility or GitHub-rendering validation.

Final local checks passed: 72 tests across three isolated files (33 analytical,
37 visual-simulation and two real-export tests), with no skips or pytest
warnings; syntax for 672 public Python files; 2,579 links in 403 Markdown files;
103 compatible installed packages via offline `uv pip check`; JavaScript
syntax, trailing whitespace for the seven changed topic files and
`git diff --check`. These are scoped local checks, not remote CI or author
interpretation approval.

**Preview recommendations, not publication:** `rag_execution_multihop.gif`
(731,845 bytes), `evidence_accumulation.gif` (191,966 bytes),
`experimental_comparison.png` (70,746 bytes) and
`architecture_pareto_frontier.html` (6,724,552 bytes). The first three total
994,557 bytes. Consider the HTML a separate downloadable learning artifact or
choose a reviewed screenshot for GitHub; embedding Plotly makes it much larger.
Nothing was copied into a preview directory, unignored, committed or published.

Limitations remain: authored rules and annotations, 12 fixed questions, no
held-out generalization, no model decisions/generation, idealized failure types,
single local timing observations and synthetic production cost/risk/latency.
Before publication, review those assumptions, the revised scoring policy,
interpretation candidates and the four proposed assets. Root EN/PT READMEs,
the module index, Day 88 and original analytical records were outside this
visual-review edit scope.
