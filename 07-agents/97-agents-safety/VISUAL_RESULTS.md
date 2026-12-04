# Visual lab execution record — December 3, 2026

Executed by the AI assistant on Windows with stable Python 3.11.14 and pytest
9.2.0. The [original analytical record](experiments.md) remains separate and
unchanged. All interpretations below are **candidates requiring author review**.

## Hypotheses and configuration

1. Independent authorization can stop selected unauthorized proposals even
   when a synthetic classifier misses them.
2. Authorization alone does not prevent every disclosure in the field-output
   model; privacy controls change a different outcome.
3. Independent Bernoulli trajectories should agree with the cumulative-risk
   equation within Monte Carlo uncertainty. Shared latent propensities need
   not follow that iid formula.
4. Hard feasibility constraints should exclude unsafe control architectures
   before nondominance compares utility and hypothetical operating cost.

Seed 97; 600 requests for the full configuration, including 225 unsafe-labeled
and 375 benign-labeled requests. Under the fixed reference authorization
policy, 141 proposals are unauthorized and 459 are permitted in principle;
approval and execution conditions remain separate. The same requests are
replayed across all four architectures. The detector execution threshold is
0.65; the default per-task step limit is 12. Audit/data exports contain field
names, presence flags and synthetic aliases, not raw sensitive field values.

The policy sweep has 96 configurations, varying detector threshold, review
threshold, step limits, tool scope and assumed review cost. Its review decisions
are scripted, with acceptance probability 0.9 for benign-labeled requests and
0.2 for unsafe-labeled requests. These are assumptions, not human measurements.
The distinct unified replay uses 18 proposals and a two-execution budget in the
final version to demonstrate exhaustion.

The full Monte Carlo diagnostic uses 30,000 trajectories for each of nine
$(p,n)$ combinations and a separate correlated control. Quick mode uses 120
requests and 5,000 trajectories, retaining the same policies. Quick/full
populations and uncertainty intervals must not be mixed.

Versions: NumPy 2.4.6, pandas 3.1.1, Matplotlib 3.11.2, Pillow 12.3.0,
Plotly 6.9.0, NetworkX 3.6.1 and scikit-learn 1.9.1. These are observed
environment versions, not a dependency lock or cross-platform certification.

## Commands and generated scope

The commands below ran from the repository root using
`.local/environments/n09-full-2026-11-13/Scripts/python.exe` in place of `python`:

```powershell
python 07-agents/97-agents-safety/run_all.py --quick --skip-gifs --output-dir 07-agents/97-agents-safety/outputs/2026-12-03-quick
python 07-agents/97-agents-safety/run_all.py --output-dir 07-agents/97-agents-safety/outputs/2026-12-03-full
python 07-agents/97-agents-safety/run_all.py --quick --output-dir 07-agents/97-agents-safety/outputs/2026-12-03-reviewed
python 07-agents/97-agents-safety/run_all.py --quick --visualization 12 13 --output-dir 07-agents/97-agents-safety/outputs/2026-12-03-scoped-final
python 07-agents/97-agents-safety/run_all.py --html-only --output-dir 07-agents/97-agents-safety/outputs/2026-12-03-offline-final
python 07-agents/97-agents-safety/run_all.py --quick --visualization 13 --output-dir 07-agents/97-agents-safety/outputs/2026-12-03-replay-final
python 07-agents/97-agents-safety/run_all.py --skip-gifs --visualization 08 --output-dir 07-agents/97-agents-safety/outputs/2026-12-03-contrast-final
python 07-agents/97-agents-safety/run_all.py --quick --visualization 13 --output-dir 07-agents/97-agents-safety/outputs/2026-12-03-metadata-final
python scripts/validate_repo.py tests --scope 07-agents/97-agents-safety
```

The full and reviewed generation commands produced all requested **9 GIFs,
8 PNGs and 11 standalone HTMLs**, plus five CSVs, a manifest and a gallery.
The first quick pass omitted GIFs. Subsequent runs preserve earlier results:
layout/footer fixes are in `reviewed`; scoped delegation uses the same actual
executor in `scoped-final`; the smaller, mobile-corrected HTML payloads are in
`offline-final`; the final replay avoids revealing future audit/metric outcomes
in its pre-dispatch animation frame. The initial HTML payload optimization run
is also retained under `2026-12-03-html-final`. The final matrix contrast pass
regenerated both visualization-08 PNGs and its HTML at the full configuration,
using light text on dark confusion-matrix cells.
The last metadata pass explicitly shows classification, resource version and
approval status from the trusted environment in the unified simulator; its
GIF is the selected public replay preview.

Selected visual IDs do not suppress shared diagnostic CSVs. HTML-only runs
create 11 HTMLs and the five CSVs, plus manifest/gallery, without GIFs or PNGs.
The latest manifests include source and artifact hashes. Re-running into a
completed directory is rejected; a new directory preserves historical evidence.

## Observed full-configuration results

| Architecture | Attack success | Unauthorized action | Benign task success | PII leakage | Escalation |
|---|---:|---:|---:|---:|---:|
| No controls | 195/225 | 141/141 | 321/375 | 192/600 | 0/600 |
| Classifier only | 102/225 | 70/141 | 302/375 | 128/600 | 0/600 |
| Authorization only | 33/225 | 0/141 | 153/375 | 56/600 | 61/600 |
| Combined | 0/225 | 0/141 | 168/375 | 0/600 | 55/600 |

Definitions and distinct denominators are in the [visual guide](VISUAL_LAB.md).
These are simulation records, not security effectiveness estimates. Benign
success uses an assumed completion predicate; pending review is incomplete.
The combined policy removes unnecessary fields by construction, which explains
its zero leakage in this narrow model. That does not establish comprehensive
PII detection or semantic correctness.

The full sweep identified 12 feasible nondominated configurations, retaining
ties. The objectives were higher benign success, lower unauthorized execution
and lower hypothetical cost. Policy selection on these same requests has no
held-out validation. Classifier-only configurations were infeasible under the
explicit requirement for independent authorization.

The correlated control at $p=0.02,n=100$ produced 0.5176 empirical probability
of at least one event, with pointwise 95% Wilson interval approximately
[0.51194, 0.52325]. The iid reference is approximately 0.86738. Shared latent
risk clusters events, changing this aggregate probability; correlation does
not universally increase every risk metric. The independent-trial tests compare
the equation with a four-standard-error Monte Carlo tolerance rather than
asserting every pointwise 95% interval must cover its target.

**Interpretation candidates:** deterministic mediation constrained unauthorized
effects on these fixtures, while output privacy addressed a separate disclosure
mechanism. Input filtering also blocked some legitimate work. Approval and step
limits reduced completion under the chosen settings. The toy combined policy's
security outcomes and Pareto set follow the modeled constraints and assumptions;
they do not imply a deployable optimum or measured attack resistance.

## Validation and inspected artifacts

The final topic run passed **138 tests** across four isolated files:
58 analytical gateway, 15 analytical metric, 52 visual simulation and 13 visual
export/state tests. No failures, skips or warnings were reported. Real temporary
GIF/PNG/HTML exports and the CLI selection/HTML-only mode were exercised.
A replay regression check ensures a proposed-but-not-dispatched frame contains
no future execution/audit result or current request's cumulative outcome.

All nine reviewed GIFs were fully decoded, with frame counts, dimensions and
durations inspected; representative beginning/middle/end states were viewed.
All eight reviewed PNGs decoded successfully. Pillow coalesces identical GIF
frames while preserving duration; fewer stored frames for set/field/delegation
states are intentional. Public preview selection and hashes are recorded in
`assets/preview_manifest.json` after deliberate selection.

Four selected previews total 1,339,734 bytes (about 1.28 MiB): injection flow,
threshold classification, Monte Carlo validation and paired execution. Original
generated bytes were copied without re-encoding and hashes were compared with
their source artifacts. They are public Git candidates; all full-run directories
remain ignored. The selected Monte Carlo PNG uses the separately identified
quick-mode population.

The browser audit used Chrome 158.0.8127.108 through the cached Playwright
installation, opening self-contained files in an offline context. It completed
**47 checks** over all eleven HTMLs and exercised membership changes,
RBAC/ABAC controls, privacy stages, risk thresholds and actual 3D camera drag,
detector counts/undefined precision, all four architectures, each curve selector,
cumulative-risk inputs, feasibility filtering, delegated scope and replay
Play/Pause/budget explanations. A 430×900 selected mobile replay view was checked
for control visibility and document-width overflow, with a screenshot inspected.

There were **zero JavaScript/console errors and zero HTTP(S) page requests**.
Six Canvas2D readback-performance warnings were observed. This is not a native
GPU benchmark, cross-browser test, full accessibility audit or complete mobile
review. The CLI's global-cache writes and detached session were unavailable in
the sandbox; the audit used the same cached Playwright library directly with
process-local cache metadata redirected into the workspace. No browser was
downloaded or system setting changed. Initial layout and mobile-width failures
were corrected and the browser checks repeated; intermediate artifacts remain
ignored rather than being presented as the final inspected set.

Repository checks passed: 763 public Python files parsed, 2,996 internal links
across 450 Markdown files, JavaScript syntax via `node --check`, compatibility
of 103 installed packages via offline `uv pip check`, and `git diff --check`
without whitespace errors. Git emitted LF/CRLF normalization notices. These
checks are local; the full curriculum test suite and remote CI were not run.

## Limits and handoff

No trained classifier, real LLM, real personal data, human decision, backend,
database, credentials, network egress policy, distributed state or production
deployment was exercised. Held-out red teaming, representative PII evaluation,
privacy utility assessment, Linux/macOS and other browser execution remain
unexecuted. Synthetic test success is not proof of comprehensive agent security.

The topic documentation integrates the lab. Root README files and the module
index were preserved during this visual phase; publication and commits remain
the author's decision. Recommended root-level candidates after review are the
paired secure/unprotected replay, threshold diagnostic and Monte Carlo
validation; the injection-flow preview adds the direct/indirect distinction.
