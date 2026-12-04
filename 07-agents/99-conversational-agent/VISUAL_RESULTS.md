# Visual laboratory execution record — 2026-12-04

This record belongs to the separately authorized visual phase. The original
[analytical experiment record](experiments.md) remains unchanged. All numbers
below are synthetic diagnostics. **Interpretation review by the author is pending.**

## V1: initial rendering and presentation inspection

**Hypothesis.** Instrumenting the existing SQLite workflow should support
event-driven architecture/transaction views, while separate explicit models
can expose routing, evidence, reliability, timing and support trade-offs.

**Configuration.** Python 3.11.14, SQLite 3.50.4, NumPy 2.4.6, pandas 3.1.1,
scikit-learn 1.9.1, NetworkX 3.6.1, Matplotlib 3.11.2, Pillow 12.3.0 and Plotly
6.9.0. Windows; seed 42; 400 population samples; 4,000 Monte Carlo trials;
48 GIF frames at 4 fps; 1200×800 images. No model or service credentials.

```powershell
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe 07-agents/99-conversational-agent/visualizations.py --all --quick --frames 48 --fps 4
```

**Observed result.** The initial run `run-20261204T091324804879Z` completed all
twelve groups. Inspection of its architecture PNG revealed crowded labels.
Source review also found that the last sampled animation position could stop
one event before the trace ended. A regression test reproduced the endpoint
failure, then passed after the endpoint was handled explicitly. This run is
preserved locally and is not a recommended preview source.

## V2: revised layout, complete replay and additional panels

The same command started `run-20261204T092407329240Z`, preserving V1. The revision
separates incoming components vertically, adds explicit evidence/tool/policy/final
result panels to the HTML explorer, reaches the exact replay endpoint and
records source hashes. Numerical model assumptions and seeds remain unchanged.

The combined topic validation after these changes passed **139 tests**:
66 application tests, 18 decision-policy tests, 34 visual-model tests and
21 export/presentation tests in four isolated files. No skips or warnings were
reported. Real temporary exports cover all 37 requested visual artifact names.

An initial model-test collection error from a trailing decorator colon was fixed.
A Wilson all-success endpoint initially rounded to 0.9999999999999999; the interval
now handles all-success/all-failure endpoints explicitly. These failed attempts
are not counted as passing validation.

## Computed model diagnostics from the executed seed-42 configuration

The diagnostic hypotheses were: the keyword baseline can propose unsafe actions
on negated/informational wording; threshold acceptance can admit wrong evidence;
hard risk gates override economic loss; independent Monte Carlo agrees with the
series formula; a shorter read dependency path reduces simulated latency under
the stated overhead; staffing changes finite-horizon pending work; and Pareto
selection depends on the configured objectives rather than an architecture name.
Confidence inflation was also expected to change threshold decisions while
largely preserving ranking before clipping. These are model checks, not claims
about effects in a deployed organization.

The instrumented controller produced **16 scenario traces and 23 messages**.
Eight goals were independently verified resolved; all sixteen traces matched
their authored outcome sequences, including appropriate denial/escalation.
There were 26 retrieval/database/API events, six retained operational errors,
five reconciliation events, 2,990 scripted tokens and hypothetical USD 0.00858.
These event counts are not production reliability or language-quality estimates.

The separate 30-request keyword diagnostic predicted 20 authored routes correctly
and produced eight incorrect transactional proposals. Those predictions never
execute tools. The corpus and labels are hand constructed, not held-out natural
language evidence for an LLM or learned classifier.

| Reliability model, six components | Analytical probability | Monte Carlo fraction, 4,000 trials |
|---|---:|---:|
| Independent, marginal success 0.95 | 0.735092 | 0.734750 |
| Shared outage, matched marginals | 0.901541 | 0.901250 |
| Shared outage, additional hazard | 0.705688 | 0.709500 |

The shared-outage probability is 0.04. The second model preserves marginal
component reliability; the third reduces it. Wilson 95% intervals appear in
the exports. **Interpretation candidate — author review required:** dependence
and changing marginal reliability answer different comparison questions.

| Paired dependency model, 400 virtual requests | Mean ms | Median ms | P95 ms | P99 ms |
|---|---:|---:|---:|---:|
| Sequential | 512.600 | 498.990 | 718.570 | 889.691 |
| Independent reads in parallel, plus 12 ms overhead | 383.229 | 367.876 | 555.029 | 735.771 |

**Interpretation candidate — author review required:** under these specified
durations, overlapping independent reads reduces the critical path. These are
virtual durations, not measured local Python, network or LLM latency.

At automation threshold 0.90, the finite support simulation left 175 tickets
unresolved with one operator, 100 with two and two with four, at its 120-minute
horizon. Arrivals, confidence and service samples were paired. Human service
effectiveness is assumed in this workload model, not observed from operators.

In the five-configuration synthetic comparison, the deterministic chatbot and
hybrid orchestrator were non-dominated in cost per verified resolution, P95
initial-response latency and verified resolution rate. Their assumed abilities,
prices and workloads determine these results. They do not rank actual frameworks,
models or organizational architectures. All configuration inputs are exported.

The eight-query retrieval threshold study and the calibrated/inflated-confidence
curves were generated from their explicit labeled fixtures. Neither constitutes
an independent retrieval or calibration benchmark. The larger held-out studies
proposed in [notes.md](notes.md) remain unexecuted.
The browser check specifically observed that the unsupported warranty query
accepted an incorrect policy source at threshold zero and fell back at one;
the zero-vector geology query remained rejected even at threshold zero.
**Interpretation candidate — author review required:** acceptance is a
separate decision from independent evidence correctness.

**Interpretation candidate — author review required:** the affine confidence
inflation largely preserves ranking until clipping introduces ties, so its
accuracy/risk versus coverage curves largely overlap the calibrated ordering.
Its numeric threshold versus escalation and cost curves differ. Miscalibration
and ranking quality are distinct properties even in this small generator.

## V3: presentation and mathematical-display corrections

The revision starting `run-20261204T093713613723Z` preserves V1 and V2. Its
`data/lab.json` was byte-identical to V2: no numerical results were retuned.
The display changes prioritize actual consent/timeout/reconciliation events in
the GIF sampling, improve label contrast and avoid splitting component words.
The risk-surface intersection line is restricted to error costs where it can
belong to both surfaces.

Browser inspection of V2 exercised all fifteen HTMLs with **70 passing checks**,
zero JavaScript/console errors and zero HTTP/external requests. It reported
eight software Canvas2D/WebGL performance warnings. Screenshot inspection still
found missing descriptive 3D labels: Plotly.js expects title objects, while the
earlier direct JavaScript layouts supplied legacy strings. Titles and axis
labels are now normalized to objects, and legends are separated from color bars.
This illustrates why an error-free browser console is insufficient visual evidence.

Two additional regression tests first reproduced the omitted timeout frame and
the invalid part of the surface intersection line, then passed after correction.
The subsequent combined run passed **141 tests**: 66 application, 18 decision,
34 model and 23 export/presentation cases, with no skips or warnings reported.
The final physical exports and browser labels require the separate inspection
record below; these test counts alone do not establish their appearance.

## Inspection and publication status

The final V3 run completed **all 37 requested visual artifact names**: 11 PNGs,
11 GIFs and 15 interactive HTMLs, plus the gallery, eight CSVs, the full JSON
payload and the manifest. The 47 hashed artifact records matched their files,
and the five recorded source hashes matched the current source. Generated files
occupied 116,980,788 bytes excluding `run.json` and the local ignore marker.

The final browser audit passed **92 checks** in Windows headless Chrome 158,
using software WebGL. It inspected all fifteen HTMLs, scenario selection,
event scrubbing/playback, real mouse rotation, actual rendered chart/axis titles,
retrieval thresholds, hard risk gates, coverage denominators, queue staffing,
Pareto filtering and empty dashboard selections. It recorded **zero JavaScript
or console errors, zero HTTP/external requests and eight Canvas2D/WebGL performance
warnings**. This is local browser evidence, not GPU performance, cross-browser,
mobile or accessibility certification. Inspection of an accessibility tree was
used to identify controls; no complete accessibility audit was performed.

PNG contact sheets and representative full-size images were inspected. All
eleven GIFs were decoded and hashed frame by frame, and representative frames
were inspected. They contain 21–48 distinct encoded frames and preserve the
configured 12,000 ms duration. Pillow merges consecutive identical frames, so
encoded frame count can be below the configured 48 rendered frames. The
architecture and end-to-end GIF filenames intentionally share the same replay
bytes; recommend only one alias rather than both for publication.

The final-profile browser audit, screenshots and image-inspection metadata stay
under ignored local working storage. No screenshot or large HTML is selected
for Git. Three dated runs remain local; V1/V2 are preserved inspection history.

The final source version passed the full scoped topic runner again: **141 tests**
in four isolated files, no skips or warnings. Repository parsing passed for
**784 Python files**, internal links for **3,077 links in 464 files**, and the
offline dependency check found **106 installed packages compatible**. Node.js
26.13.1 supplied the JavaScript parity test. `git diff --check` passed with the
existing LF-to-CRLF notices on the three previously modified navigation files.
Root EN/PT README, module-index and private raw-source hashes remained identical
to the start of this visual phase. Public topic text hygiene was checked for
all eighteen files, and generated/gallery audit paths were confirmed ignored.

```powershell
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe scripts/validate_repo.py tests --scope 07-agents/99-conversational-agent
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe scripts/validate_repo.py syntax
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe scripts/validate_repo.py links
uv --no-cache --offline pip check --python .local/environments/n09-full-2026-11-13/Scripts/python.exe
git diff --check
```

The first Playwright startup attempts could not write its cache control file
under the filesystem sandbox. The local browser inspection then ran with the
necessary cache-write permission and the already cached CLI, without installing
or updating packages. One ad-hoc CLI `eval` had a shell-quoting error; the actual
audits used script files and completed. These tooling errors are separate from
the final page's zero application errors. No remote CI or complete-curriculum
test run was performed.

### Recommended preview candidates — not promoted

| Local generated filename | Bytes | Distinct learning question |
|---|---:|---|
| `01_enterprise_architecture.png` | 116,594 | Which components activate for a multi-source request? |
| `04_transaction_state_machine.gif` | 1,448,593 | How do confirmation, denial and ambiguous commitment change state? |
| `08_coverage_accuracy.png` | 89,103 | How do confidence ranking, thresholds, coverage and cost differ? |

The combined candidate size is 1,654,290 bytes. The transaction GIF exceeds the
default 1 MiB review target: changing consent, uncertainty and authoritative
state justify animation, which a single static frame cannot preserve. This is
a recommendation for author review, not approval of that exception or publication.
Keep all candidates, complete galleries and redundant aliases ignored until
the author selects public assets. The 3D risk HTML is best explored locally;
its bundled runtime/data need not become a repository preview.

### Limits and work that remains proposed

The default larger profile, alternate seeds, live LLM routing/generation,
external services, concurrent backend workers, crash/power-loss recovery and
actual human case assignment/resolution were not evaluated. Proposed independent
language/retrieval/calibration studies remain unexecuted. Synthetic ability
tables, prices, queue effectiveness and loss assumptions require author review;
the code and tests do not establish production readiness or model rankings.

Root README EN/PT files and the module index were preserved during this visual
phase. The raw study and LinkedIn drafts were not edited. No commit, push,
deployment or public asset promotion was performed.
