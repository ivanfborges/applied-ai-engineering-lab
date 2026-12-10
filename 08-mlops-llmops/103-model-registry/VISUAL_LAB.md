# Model registry visual lab

[Day 103 overview](README.md) · [Technical notes](notes.md) · [Dated results](VISUAL_RESULTS.md)

Follow a registered version back to the code and training rows that produced
it, then move forward through evaluation, selection and serving. The measured
classifier and retrieval fixtures use synthetic data. Approval, deployment
and traffic are simulated, as are the provider and generation components of
the RAG releases.

## Run and inspect

From the repository root with Python 3.11 or newer:

```sh
python -m pip install -e ".[dev]"
python 08-mlops-llmops/103-model-registry/visualize.py
python 08-mlops-llmops/103-model-registry/visualize.py --quick --skip-gifs
python -m streamlit run 08-mlops-llmops/103-model-registry/app.py
```

Open the printed gallery's `index.html` in a local browser. It links to the
full set of exports. Plotly is bundled in each interactive file. Drag to
rotate the 3D chart and move the three sliders to change eligibility. Use the
reproducibility and RAG page selectors to compare scenarios or releases.

The explorer opens the latest completed run under the topic's ignored
`outputs/visual/`. For a specific run, append `-- --run-dir PATH` to the
Streamlit command. The deployment buttons advance a per-session simulation.
Move the champion alias first, advance the rollout, restore the recorded
endpoint revision, then reconcile the alias. The tabs read the completed run
without fitting models.

- `--seed` controls data, split, forest and telemetry randomness.
- `--quick` uses 900 rows, 4 warm-up calls and 18 timed calls. The full
  configuration uses 2,400 rows, 10 warm-up calls and 60 timed calls.
- `--output-dir` sets a parent directory for dated run directories. The
  default is ignored by Git. Use `--force-retrain` to create a fresh
  measurement record even when a matching completed run exists.
- `--skip-gifs` omits the animations from the new gallery. PNG and HTML
  generation and measurement stay available without Streamlit.
- `--mlflow` adds a mirror in a new local SQLite store. Install
  `python -m pip install -e ".[dev,mlops]"` first. The ordinary lab uses its
  educational SQLite registry. The mirror logs run parameters, metrics and
  lineage, and registers the exact measured joblib bytes as a generic
  artifact bundle with explicit version tags. The analytical
  [example](example.py) separately demonstrates the native scikit-learn
  flavor and version-pinned loading.

Every measured run keeps its split arrays, two snapshots, joblib artifacts,
SQLite registry, structured results, RAG manifests and a completion file with
file digests. A repeat call verifies the run configuration, source and
dependency identities, and the recorded file hashes before reuse. Exports
get a new gallery directory within the run. Partial runs and historical
timings are retained locally. The digests guard against accidental
inconsistency and assume a trusted local completion file.

## Experiment design

The split is stratified into a 60% training pool, 20% validation and 20%
holdout. Both training snapshots sample about 70% of the training pool without
replacement. A retains approximately the pool's class proportions. B
targets 12% positives. A and B share fixed validation and holdout rows and
their exact memberships are saved. The prior comparison changes training
membership and class prevalence together.

Six forests vary depth, tree count, seed or snapshot relative to the
baseline, with one change per forest. The seventh version is a
`StandardScaler` and logistic-regression pipeline fitted on A. Validation
F1 selects the sole version evaluated on holdout. The promotion explorer
uses only validation F1, measured batch p95 latency and serialized size.
Its gates are inclusive. Among eligible rows it maximizes F1, then favors
lower p95, fewer bytes and lower version ID in that order. The default
gates are derived from baseline F1 minus 0.05 and 1.25 times baseline p95
and artifact size. The Pareto frontier is calculated over all seven
versions by maximizing F1 and minimizing the two measured resource
quantities. Tied objective vectors do not dominate one another.

CPU timing uses sequential, warmed `predict_proba` calls on the same 32
validation rows. p95 is an empirical quantile of call durations in
milliseconds. The timed interval excludes fitting, input construction,
serialization, networking and service queueing. Artifact size is the
serialized estimator's byte length, a storage measure. The recorded
timings depend on the local runtime and load.

## Gallery

| Export | How to interpret it |
|---|---|
| `01_model_lineage.gif` | Follow training snapshots A and B into v1 and v6. They share source bytes, runtime and forest settings. The reference to a deployment candidate is illustrative. |
| `02_model_version_comparison.png` and `.html` | Compare each metric on its own scale. The baseline, F1 leader, lowest p95, smallest artifact and policy selection are identified above the panels. Forest nodes and logistic terms have separate scales. |
| `03_model_promotion_space.html` and `.png` | Rotate the measured candidate cloud and change the three gates. Frontier markers stay independent of eligibility. The PNG captures the initial policy. |
| `04_model_promotion_and_rollback.gif` | Follow the registry, alias and endpoint as separate states. When the v3 alias moves, v1 initially continues to receive all traffic. Restoration uses the recorded endpoint revision. |
| `05_reproducibility_analysis.png`, `.html` and `05_reproducibility_evolution.gif` | Compare probabilities and class agreement for reload, repeated fit, changed seed, changed training snapshot and changed depth. The identity line and shared histogram scale make the differences comparable. |
| `06_artifact_integrity.gif` | One bit in a copied byte changes the observed SHA-256. The lab compares all 256 digest bits, rejects the copy before loading, and retains the original artifact. One observation illustrates diffusion without establishing cryptographic security or provenance. |
| `07_release_version_matrix.png` and `.html` | Read measured classifier components alongside illustrative RAG manifests. Δ compares a component with the preceding displayed release. Hover over a cell for both identities and the downstream implication. |
| `08_production_regression.gif` and `.html` | Follow fake traffic, volume, latency, errors, task success and utilization by serving version. Simulated request latencies produce window-level p95, including the pooled p95 across versions. |
| `09_rag_release_lineage.gif` and `.html` | Track the unchanged provider identifier while the prompt changes, then trace a corpus update through the rebuilt TF-IDF index. Retrieval runs locally on synthetic documents. Generation behavior remains conceptual. |

The source modules implement [measurement and caching](registry_experiments.py),
[policy and simulation fixtures](registry_lifecycle.py), [chart rendering](registry_charts.py)
and the [explorer](app.py).

## Evidence boundaries

Exact reload parity or repeated-fit agreement on these rows does not
establish bitwise retraining in a different environment. Statistical
reproducibility would need a prespecified comparison across repeated runs
and populations. Operational telemetry is generated from synthetic
per-request draws. The selected validation version, policy winner and
scripted canary are recorded independently. A real promotion needs evidence
for its service constraints, an authorized decision and verification of the
loaded runtime and traffic. Interpretations remain pending author review.

- Standalone Plotly export behavior. [Plotly HTML export guide](https://plotly.com/python/interactive-html-export/)
- Streamlit chart rendering and controls. [Streamlit Plotly chart API](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart)
