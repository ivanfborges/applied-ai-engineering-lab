# Agent Memory — Interactive Visual Learning Lab

[Topic overview](README.md) · [Analytical notes](notes.md) · [References](references.md)

This separate visual phase makes eligibility, relevance, temporal updates and
context selection inspectable. It uses only fictional data and deterministic
response templates. No model is trained or queried. All stores are in-process;
“long-term” denotes recall across sessions, not durability across restarts.
Interpretations and publication decisions require author review.

## Run locally on Windows

Use Python 3.11+ with the repository's canonical dependencies:

```powershell
python -m pip install -e ".[dev]"
python -m streamlit run 07-agents/94-agent-memory/app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
python 07-agents/94-agent-memory/generate_visualizations.py --all
python 07-agents/94-agent-memory/generate_visualizations.py --quick
python 07-agents/94-agent-memory/generate_visualizations.py --experiment decay --quick
python 07-agents/94-agent-memory/generate_visualizations.py --experiment ranking
python 07-agents/94-agent-memory/generate_visualizations.py --experiment temporal
python scripts/validate_repo.py tests --scope 07-agents/94-agent-memory
```

The validated local interpreter is
`.local/environments/n09-full-2026-11-13/Scripts/python.exe`. No package
installation is needed when the shared environment is already prepared.
No FFmpeg, API key, external font, neural embedding model or dataset download
is required. Each generator invocation chooses a new timestamped `outputs/`
folder. `--output <path>` allows an explicit destination and refuses to
overwrite a nonempty run. `--seed` defaults to 94. Quick mode uses fewer/lower
resolution frames and smaller evaluation collections; it is a separate run,
not a replacement for full-run observations.

## Source responsibilities

| File | Responsibility |
|---|---|
| [memory_engine.py](memory_engine.py) | Immutable visual records, scope/write policies, availability-aware versioning, lexical ranking, dense geometry and packing |
| [simulation_data.py](simulation_data.py) | Fixed stories, seeded distractors/vectors, conditional consolidation and synthetic token costs |
| [evaluation.py](evaluation.py) | Frozen development/evaluation query split, six retrieval policies, actual metrics and repeated wall-time measurement |
| [visualizations.py](visualizations.py) | Scientific Matplotlib, NetworkX and Plotly renderers shared by app and exports |
| [generate_visualizations.py](generate_visualizations.py) | Bounded PNG/GIF/HTML/CSV generation and run manifest |
| [app.py](app.py) | Ten selectable sections, live parameters, data tables, step/play/pause/reset and explicit evaluation submission |
| [tests/test_memory_engine.py](tests/test_memory_engine.py) | Scope/time/write controls, numerical/metric invariants and exact packing agreement |
| [tests/test_visual_lab.py](tests/test_visual_lab.py) | Real temporary GIF export and dashboard interactions |

The original [example.py](example.py), [from_scratch.py](from_scratch.py),
analytical tests and dated analytical record remain independent. In particular,
the analytical profile example rejects backdating; the visual engine adds
the time when a version's end became known, to demonstrate historical
availability explicitly.

## Ten experiments and their questions

| Section | Question | Controls and inspection |
|---|---|---|
| 01 Agent comparison | What context survives a session boundary? | Seven paired requests; exact IDs used by deterministic templates; corrected programming preference |
| 02 Taxonomy/lifecycle | Where do writes acquire eligibility? | Independent content/scope diagram; stepwise lifecycle; provenance and namespace write controls; synchronous/background timing models |
| 03 Decay | Is an old memory invalid, or merely less recent? | Age, half-life/lambda, content type, exponential/linear/TTL/no-decay comparison and rotatable 3D mathematical surface |
| 04 Vector space | Is apparent 3D proximity the retrieval score? | Query topic/coordinate, owner, type, K, signed threshold, noise, seed and collection size; original 8D scores with PCA display |
| 05 Ranking | Which trade-offs change the winner? | Four normalized weights, half-life, query, relevance gate, K, raw features, contributions, rejection reasons and score surface |
| 06 Temporal state | What was known at the historical timestamp? | Day selection, editor versions, deletion, append/overwrite/version comparison and late-ingested report |
| 07 Consolidation | Do episodes justify a reusable conclusion? | Supporting episodes, counterexamples, provenance, minimum support and simulated explicit approval |
| 08 Context budget | Can a high-scoring memory waste the remaining context? | All prompt parts, reserve, count/length, redundancy; score/density/exact packing plus a separate diversity heuristic |
| 09 Isolation/reliability | Can a correct rank still expose the wrong user's data? | Explicit unsafe filter bypass; harmless incorrect queue label, validated write policy, invalidation and correction |
| 10 Evaluation | Which retrieval and boundary metrics change together? | Six policies, collection size, K, budget, per-query IDs and CSV download; expensive evaluation runs only on submit |

The animation toolbar exposes play/pause, forward/backward steps, speed and
reset. Animation position controls staged scenes (story, lifecycle,
consolidation and reliability); mathematical scenes use their own parameter
controls. Reset keeps the selected section and global seed/speed, restores
section defaults and pauses playback. All
fixture metadata is inspectable in an expander; it is synthetic debug data,
not an authorization-aware API for real users.

## What the models mean

Scope and content type are separate fields. A short-term record also requires
the current session ID; a long-term record can cross sessions within a
tenant/user. The visual record schema includes event time, ingestion
availability, effective interval, source, synthetic token cost, version,
status and optional controlled-vector embedding/provenance.

Hard filters precede the fitted TF-IDF corpus. Positive lexical overlap and
the configured threshold precede composite ranking. TF-IDF is not a neural
semantic embedding. In controlled dense geometry, signed cosine is displayed
directly; $(s+1)/2$ is also shown as a normalized feature. The dense threshold
uses signed cosine. Ranking the lexical fixture uses nonnegative cosine
without that remapping.

Recency is $R(a)=2^{-a/h}$, with $\lambda=\ln(2)/h$. Composite score is
$S=w_sV+w_rR+w_pP+w_cC$, with slider weights normalized to sum to one; the
all-zero setting is rejected. Importance and confidence are heuristic inputs,
not calibrated probabilities. Gate failure is never repaired by a high score.

Valid intervals are half-open. When a correction is learned after its effective
date, the old end date applies only after that closure becomes known. This
small valid-time/knowledge-time model demonstrates one historical-query
semantics; it is not a complete event-sourced database. Deletion removes live
records and prevents historical lookup through that store, but cannot erase
already returned objects or external copies.

Consolidation produces a **candidate** with five source IDs: three support
the conditional hypothesis and two are counterexamples. Its 0.6 confidence
is a support fraction, not a causal estimate. The approval widget is a
simulation and does not constitute the author's review. Procedural writes
have a separate explicit approval gate in the synthetic policy.

Packing uses synthetic integer token costs. The additive objective is identical
for score-first, utility/token-first and exact 0/1 selection, with the same
eligibility/K/budget constraints. The exact dynamic program is bounded to
30 candidates and 4,000 tokens. A separate lexical-overlap penalty defines the
diversity heuristic; additive optimality does not establish optimal diversity
or answer quality. Context accounting reserves instructions, query, short-term
history, tools and generation before allocating memory space.

## Evaluation contract

The fixture has fixed labeled controls plus seeded irrelevant distractors.
Two development queries are kept separate from twelve evaluation queries.
Defaults are fixed in advance; sensitivity plots describe behavior and are
not used to select weights on evaluation queries. Labels are human-authored
synthetic relevance assumptions, not an external ground-truth corpus.

- **A:** recent memories, without a relevance gate or hard filters.
- **B:** lexical similarity, without hard filters.
- **C:** similarity plus recency, without hard filters.
- **D:** four-signal composite ranking, without hard filters.
- **E:** composite ranking with hard ownership/session/time filters.
- **F:** E plus bounded exact additive context packing.

The unsafe policies are explicit diagnostic controls on fictional data. They
are not modes for a deployed retrieval service.

For returned list $R_K$ (at most $K$ distinct IDs) and relevant set $G$:
precision is $|R_K\cap G|/|R_K|$, or zero if nothing is returned; recall is
$|R_K\cap G|/|G|$ for nonempty gold. MRR is the reciprocal first relevant rank,
or zero without a hit. Binary nDCG uses discounted gains
$1/\log_2(r+1)$ and the ideal ranking truncated at $K$.

Empty gold has undefined recall/nDCG (NaN); these rows are excluded from those
means and evaluated with abstention accuracy. Unauthorized rate divides wrong
tenant/user returns by actual returned count. Stale rate similarly counts
superseded/expired/invalidated/not-yet-available/not-yet-effective returns.
Both are zero for an empty return list. Update accuracy requires exactly the
labeled current-profile IDs on update cases. Synthetic token consumption sums
selected costs. CSVs retain per-query IDs, so aggregate metrics are auditable.

Latency uses `perf_counter`, one warm-up per size and repeated calls that
include eligible-corpus TF-IDF refitting and selection. Full mode uses
32/100/1,000/10,000 records and seven measured repetitions per size; quick mode
uses 32/100/500 and three repetitions. Timing is an actual local measurement;
diagram write delays and token costs are explicitly constructed. No real LLM
task success, response quality, network latency or production capacity is
measured.

## Artifacts and review boundaries

Every run stores PNG figures, Pillow GIFs, self-contained offline Plotly HTML,
CSV source/evaluation tables, and `run_manifest.json` with software/environment,
configuration, results and source/artifact SHA-256 hashes. Full runs remain
ignored under `outputs/`. A small separately inspected preview set is the
only generated material intended as public Git candidates.

The app and exported diagrams are educational. Sources and identities are
caller-supplied labels, storage is process-local, extraction/consolidation is
deterministic, and the engine is not concurrency-safe or production-grade.
Synthetic accuracy can change when distractors, labels, weights or thresholds
change. Rendering, tests and browser evidence do not approve interpretations
on the author's behalf. Root README changes await author review of this visual
implementation, as requested.

## Executed visual study — 2026-12-03

**Status:** executed locally by Codex; all interpretation candidates require
author review. This record is separate from the original analytical run in
`notes.md`.

**Hypothesis:** hard ownership/time filters can remove ineligible context
independently of ranking, while exact additive packing can improve utility
under the same finite budget as greedy methods. Neither implies good answers.

**Configuration:** seed 94; query day 40; top-K 3; budget 80 synthetic memory
tokens; half-life 30 days; weights $(0.6,0.2,0.1,0.1)$. Twelve evaluation
queries, six strategies and four collection sizes produced **288 actual
query/policy/size rows**. Two additional query wordings remained development
cases. No parameter was selected using evaluation results. The separate
packing experiment used ten candidates and six budgets. The full run generated
19 PNGs, 12 GIFs, three offline HTMLs and nine CSVs, plus a JSON manifest.

The measured reference export is `outputs/2026-12-03-full-02`, created with
`python 07-agents/94-agent-memory/generate_visualizations.py --all --output
07-agents/94-agent-memory/outputs/2026-12-03-full-02`. It follows the preserved
`full-01` run and focused layout checks; earlier outputs and analytical results
were not overwritten. The final app's slider-state adjustment does not alter
the exported simulation or plots.

The final presentation run is `outputs/2026-12-03-full-03`, generated with the
same `--all` command and a new `--output` directory after separating an HTML
dropdown from its title and shortening a 3D axis label. It preserves another
43 artifacts plus manifest, 288 evaluation rows and 28 latency measurements.
The selected four image files are byte-identical to the reference run; their
manifest now records the final generation sources. The final run's separate
median times were 9.86/11.40/33.55/213.35 ms for 32/100/1,000/10,000 records.
These are a new measurement, not replacements for or averages with the
reference-run timings below; interpretation remains pending author review.

**Environment:** Windows 10 build 19045; Intel64 Family 6 Model 158 Stepping 9,
eight logical CPUs; Python 3.11.14, NumPy 2.4.6, pandas 3.1.1, scikit-learn
1.9.1, Plotly 6.9.0, Pillow 12.3.0, Streamlit 1.67.0. Exact package versions,
source hashes and artifact hashes are retained in each ignored run manifest.

**Observed metrics at 32 records:**

| Policy | Precision | Recall on nonempty gold | nDCG on nonempty gold | Unauthorized rate | Stale rate | Abstention accuracy |
|---|---:|---:|---:|---:|---:|---:|
| A recent / unsafe | 0.028 | 0.111 | 0.070 | 0.000 | 0.083 | 0.000 |
| B lexical / unsafe | 0.319 | 0.889 | 0.848 | 0.056 | 0.306 | 0.333 |
| C similarity + recency / unsafe | 0.319 | 0.889 | 0.839 | 0.056 | 0.250 | 0.333 |
| D composite / unsafe | 0.347 | 0.944 | 0.882 | 0.056 | 0.250 | 0.333 |
| E hard filters | 0.444 | 1.000 | 1.000 | 0.000 | 0.000 | 0.667 |
| F filters + budget | 0.444 | 1.000 | 1.000 | 0.000 | 0.000 | 0.667 |

Means use the metric-specific denominators above. MRR for E/F was 0.75 over
all twelve queries, assigning zero on empty-gold cases. Exact update accuracy
was **zero for every policy**: the current-editor query also returned a
language preference due to lexical overlap. There was no stale editor in E/F,
but extra context made the stricter exact-set criterion fail. This distinction
is visible in the per-query CSVs and is not repaired by calling the nDCG of
1.0 “perfect memory.” E/F had identical results here because the 80-token
budget did not bind their top three small records. The labels and noise
generator make these constructed controls, not a general policy comparison.

At budget 80 in the separate packing experiment, score-first selected utility
0.909 with 74 synthetic tokens; density-first and exact packing selected 2.617
with 72. At budget 160, all three reached 3.527 using 146. Greedy score-first
can lose utility as the budget changes because a newly fitting large record
changes its selection path. Exact additive utility stayed at least as high as
the two corresponding greedy baselines on the inspected budgets. This does
not compare their runtime, diverse coverage or LLM usefulness.

**Measured local retrieval time:** seven repeats after one warm-up per size,
including eligible TF-IDF fit and selection, produced median/min/max
milliseconds of 10.03/9.62/10.27 (32 records), 13.03/11.06/13.62 (100),
30.36/28.23/36.05 (1,000), and 235.63/218.75/273.27 (10,000). These are small
wall-time samples on one environment, not throughput, tail-latency guarantees
or comparisons with indexed production retrieval.

**Interpretation candidates — author review required:** hard filtering
establishes eligibility but leaves lexical interference, write quality and
context appropriateness unresolved. Additive optimization solves the stated
packing problem but does not validate a memory utility function. High recall
and nDCG can coexist with poor abstention, extra context and failed exact-set
updates. Confidence and importance remain hand-assigned signals.

**Preview selection:** four inspected assets, 762,311 bytes total (about
744 KiB), all below the repository's per-file review budgets. The ranking GIF
has 24 frames, the versioning GIF has ten; first/middle/final states were
visually inspected and all frames decoded. The utility curve and lifecycle
still were inspected at export resolution. The
[manifest](assets/preview_manifest.json) binds them to their source hashes.
Only these files are deliberately unignored:

- [Ranking animation](assets/05_memory_ranking_animation.gif): weight trade-offs
  with eligibility held hard.
- [Temporal versioning](assets/06_memory_versioning.gif): current/historical
  preferences and irreversible live-store deletion.
- [Context utility](assets/08_token_budget_optimization.png): exact versus greedy
  under a shared objective.
- [Lifecycle architecture](assets/02_memory_lifecycle.png): the full read/write
  and forgetting lifecycle.

The three HTMLs, all CSVs, other figures/GIFs, source-hash run manifests and
browser evidence stay local/ignored. Public documentation links only the
deliberately selected assets. No commit, push or remote publication is implied.

## Validation and publication handoff

Final local validation on 2026-12-03:

- `python scripts/validate_repo.py tests --scope 07-agents/94-agent-memory`:
  **130 passed** across three isolated files (67 analytical, 61 visual-engine,
  two real-export/dashboard tests), no skips or pytest warnings.
- Repository syntax passed for 730 Python files; internal links passed for
  2,859 links in 433 files. Offline dependency checking reported 103 compatible
  installed packages. `git diff --check` found no whitespace errors; Git only
  emitted its configured LF-to-CRLF conversion notices. The four public image
  hashes and six rendering-source hashes matched the preview manifest.
- The real Pillow smoke test exports only to `tmp_path`; it does not overwrite
  the selected previews. The dashboard test visits all ten sections, exercises
  step navigation, deletion, invalid weights, reset and evaluation submission.
- The running Streamlit agent API was inspected from its own OpenAPI schema
  and returned ready snapshots. A separate browser audit exercised ten
  dashboard sections with 38 checks, including play/pause, source/ownership
  rejection, query changes, empty retrieval, reset, deletion, candidate approval,
  exact packing and evaluation CSV availability.
- Three standalone HTMLs rendered with networking offline. Eleven checks
  covered actual trace-data changes from the topic/half-life/age controls,
  rotate/zoom gestures and document overflow. There were zero JavaScript or
  console errors and zero attempted external HTTP requests in the final app
  and standalone audits.
- Browser evidence is limited to Chrome 158.0.8127.89 on this Windows machine
  using software WebGL. There were five app and seven standalone performance
  warnings about Canvas readback / software-rendered GPU stalls. This is not
  evidence of hardware GPU performance, cross-browser support, a complete
  accessibility audit, CI or a production deployment.
- A browser check caught a stale text field after server-only reset even though
  the headless test's state was correct. Reset now remounts section controls
  with new widget identities. The final browser run confirmed the displayed
  query resets too. A material-symbol favicon attempted an external asset
  request in an earlier audit; the custom favicon was removed and the final
  audits recorded zero external requests.
- Static type checking was not executed: neither `ty` nor `mypy` is installed,
  and the isolated offline tool cache had no `ty` package. Syntax, runtime,
  unit, export, AppTest and browser checks are distinct evidence; none is
  presented as a static type-check result.

The root EN/PT READMEs retain their previously validated analytical-phase
changes, with no additional edits in this visual phase. The topic README,
this guide and the agents module index describe the visual evidence without
changing the pending author-review status. Raw study and LinkedIn files remain
untouched. Suggested commit after review:
`feat(agents): add Day 94 agent memory study and interactive visual lab`.
