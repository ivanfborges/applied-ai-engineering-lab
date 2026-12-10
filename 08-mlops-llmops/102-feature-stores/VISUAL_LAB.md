# Feature Stores Visual Lab

The lab follows synthetic customer transactions into feature history, published
online snapshots, policy diagnostics and a chronological model evaluation.
Each section changes one part of the feature lifecycle and shows the resulting
values or metrics. It runs locally with Python, in-memory data and offline HTML.

## Run the lab

Run from `08-mlops-llmops/102-feature-stores` with stable Python 3.11 or newer.
The repository's dependency configuration already includes NumPy, pandas,
Matplotlib, Plotly, scikit-learn, Pillow, NetworkX and Streamlit. [pyproject.toml](../../pyproject.toml)

```sh
python -m pip install -e "../..[dev]"
python -m visual_lab.run --all --seed 42
python -m visual_lab.run --experiment point_in_time --quick
python -m visual_lab.run --experiment freshness --quality high
python -m streamlit run visual_lab/dashboard.py
```

The Streamlit command reads the topic's local configuration from the working
directory and binds to localhost with usage statistics disabled. In VS Code,
select the project's stable interpreter and use a terminal opened in the topic
directory. The GIF writer uses Pillow and Matplotlib's `Agg` backend, including
on Windows. `python example.py` still runs the independent standard-library study.

Use `python -m visual_lab.run --help` for CLI options. Standard mode uses
72 customers, 56 study days, 20 requested animation frames, 8 fps and 90 dpi.
Quick mode uses 48 customers, 42 days, 12 frames, 6 fps and 75 dpi. High quality
uses 32 frames, 10 fps and 130 dpi. Consecutive identical visual states may be
encoded as one GIF frame with a longer duration. `--frames`, `--fps` and `--dpi`
can override the preset. Individual experiment names appear below.

Each run prints a new UTC-dated `outputs/` directory with the generated files,
the configuration and versions in `report.json`, exact numerical results and
hashes of the output files. The runner records failures and returns nonzero if
an experiment fails. Open the HTML files directly in a browser. They embed
Plotly.js and their data. The 3D view requires working WebGL support; a separate
contour PNG and the HTML contour mode provide 2D views. [Plotly offline export](https://plotly.com/python/interactive-html-export/)

## What each experiment shows

| Experiment | Read the visual | Exports |
|---|---|---|
| `architecture` | Follow historical training and published online serving paths. Animation counters come from the synthetic events, requests and snapshots. Dashed edges indicate metadata. | `01_feature_store_architecture.gif`, `01_feature_store_architecture.png` |
| `point_in_time` | Move the UTC cutoff across event markers and publication markers for three customers. Compare the selected eligible revision with the global latest. In HTML, change the customer, feature, cutoff, TTL and availability filter. | `02_point_in_time_join.gif`, `02_point_in_time_join.html`, `02_point_in_time_join.png` |
| `arrivals` | Compare event time on the horizontal axis and availability on the vertical axis. Hover for ingestion time. Increase delay with the same underlying events and review both raw coverage and the recomputed historical 24-hour count for one customer. | `03_late_arriving_events.gif`, `03_late_arriving_events.html` |
| `skew` | Compare paired offline and online values against the identity line, then read histograms, residuals and discrepancy over time. Increase the exposed fraction to introduce inconsistent windows, inclusion, normalization, missing defaults, versions or stale reads. Separate cohort distributions show population drift under the same transformation. | `04_training_serving_skew.gif`, `04_training_serving_skew.html`, `04_feature_parity_metrics.png`, `parity_metrics.csv` |
| `freshness` | Read event age in minutes between updates for five schedules. Compare virtual publish markers and failures with the age limit. Hover for time since publication and lag from source availability. | `05_feature_freshness.gif`, `05_feature_freshness.html`, `05_materialization_comparison.png` |
| `surface` | Rotate or zoom the surface. The horizontal axes are refresh interval and fixed ingestion delay in minutes. Height is the simulated stale fraction among present reads. Change the freshness threshold or explore the mean-age and contour views. | `06_freshness_tradeoff_3d.html`, `06_freshness_tradeoff_surface.png`, `06_freshness_tradeoff_rotation.gif`, `06_freshness_contour.png` |
| `model` | Read ROC and precision–recall curves, score distributions, ranking and threshold metrics, confusion counts, and the temporal split in the same HTML. Compare a valid model, a future-feature fit and an incompatible serving contract on the same test targets. | `07_temporal_leakage_model_comparison.png`, `07_roc_curves.png`, `07_precision_recall_curves.png`, `07_temporal_model_evaluation.html`, `model_metrics.csv`, `model_predictions.csv` |
| `availability` | Read each entity–time cell's status. Change TTL and compare usable coverage, expiry and mean age of served values. The GIF annotates categories with numbers and the HTML gives the status on hover. | `08_feature_availability_heatmap.html`, `08_feature_ttl_simulation.gif`, `08_ttl_coverage_tradeoff.png` |
| `reuse` | Follow direct feature-group links and transitive consumer paths. Apply a breaking shared definition or migrate one consumer to a new version while the others keep v1. | `09_feature_dependency_graph.html`, `09_feature_versioning.gif`, `09_feature_reuse.png` |
| `retrieval` | Follow entity, event, availability and TTL filtering through latest eligible selection. Compare history rows remaining, a dictionary probe and raw recomputation, including the raw table's entity filter. | `10_feature_retrieval_mechanics.gif`, `10_retrieval_comparison.png` |

The dashboard groups the same ten experiments in one sidebar. Data settings
apply on form submission. Core data, parity fixtures and freshness grids are
cached by configuration. The model page starts a fit only on the **Run temporal
model experiment** action. The dashboard uses a smaller initial data fixture
than the standard export run, and ordinary interaction never generates GIFs.

## Data and clock semantics

The fixture simulates customer-specific Poisson transaction arrivals, lognormal
amounts, customer-level failure probabilities and amount-dependent failure
rates. Raw history starts 30 days before the study window for aggregation
warm-up. Independent draws create arrival reordering, delayed or dropped
observations and snapshot failures. The raw event clock describes the
transaction, the ingestion clock describes its arrival, and a processing lag
determines when it can enter a computation. Dropped observations stay in the
synthetic ground truth and never enter computed features.

Feature records contain the effective cutoff, publication timestamp, entity and
version. Aggregation uses the left-inclusive, right-open event window and only
observations available at its cutoff. Histories preserve failed attempts and
earlier revisions. Retrieval orders eligible records by effective time and then
publication time. An online read can only see a snapshot after its publication,
with TTL evaluated again at request time. The first version includes counts
over 24 hours and seven days, failure count over 24 hours, 30-day mean and
seven-day total amounts, time since last observation and account age. The
second version changes the seven-day count to amounts of at least 100 units.

The freshness simulator uses an independent, regular source in virtual time.
At each job cutoff, the latest source value whose delay has elapsed can be
published. Its age is measured from effective event time. Scheduled jobs use
common random draws indexed by virtual minute when refresh schedules share a
cutoff. For an ideal continuous source with regularly spaced instantaneous
refreshes, the mean age across a refresh interval of length $I$ is $I/2$.
Sampling once per minute includes age zero and yields $(I-1)/2$ for integer
$I$. Staleness uses present reads and a strict age limit. Missingness uses
every read. Successful publication and failed job counts are separate.

The coverage heatmap uses all entity–time pairs as the denominator for each
status. Fresh and stale values both contribute to availability. Expired and
other missing values have separate rates. A failed computation can yield the
source-failure status when there is no prior eligible value to serve. A newer
unpublished version or failed job does not replace an eligible older one.
Retrieval TTL is a read policy. Physical storage retention is outside this simulation.

In skew experiments, the residuals, MAE, RMSE, exact equality and tolerance
checks use pairs with both values present. The missing-default scenario masks
a field on a fixed subset of aligned rows before applying the two missingness
policies. Version and missingness mismatch rates use all aligned rows. The
population scenario compares low- and high-activity customer cohorts under
unchanged computation. No distribution plot alone identifies why a deployed
feature changed.

## Temporal evaluation protocol

The target is at least one ground-truth failed transaction in the 24 hours
starting at the prediction timestamp. The training label horizon ends strictly
before the first held-out decision, leaving a one-day decision gap in the
standard fixture. The same customer identities may appear on both sides in
different periods, so the experiment evaluates future requests for existing
customers. The median imputer and scaler are fitted inside each training
pipeline. The fixed decision threshold is 0.50.

- **A · Correct** uses the valid snapshot at each decision for training and evaluation.
- **B · Future offline** deliberately retrieves the latest eligible snapshot at the label horizon plus two hours. This can expose failed transactions from the label window through `failed_24h`.
- **B · Valid replay** uses B's fitted pipeline on the same temporally valid inputs as A.
- **C · Skewed serving** uses A's fitted pipeline with the event-time-correct v2 count, a 24-hour failed-only count in the all-transaction slot, and serving-side zero filling for missing average amounts.

Average precision weights the precision at each step by the increase in
recall. Trapezoidal area under a precision–recall curve uses a different
interpolation. Brier score is mean squared error on predicted probabilities.
The held-out evaluation uses one synthetic process and one split. It certifies
neither production model quality nor the size of leakage effects on other
datasets. [scikit-learn average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

## Code and checks

- The deterministic generator, feature registry, history and online snapshot. [simulation.py](visual_lab/simulation.py)
- Temporal alignment, freshness, parity, eligibility and dependency experiments. [experiments.py](visual_lab/experiments.py) · [model_eval.py](visual_lab/model_eval.py)
- Plotly views, offline controls, Matplotlib exports and CLI orchestration. [charts.py](visual_lab/charts.py) · [offline.py](visual_lab/offline.py) · [exports.py](visual_lab/exports.py) · [run.py](visual_lab/run.py)
- Local controls for all ten experiments. [dashboard.py](visual_lab/dashboard.py)
- Numerical invariants, AppTest views, model actions and an actual PNG/GIF/HTML export. [Simulation tests](tests/test_visual_simulation.py) · [Application tests](tests/test_visual_apps.py)

From the repository root run `python scripts/validate_repo.py tests --scope
08-mlops-llmops/102-feature-stores`. The [dated evidence](VISUAL_RESULTS.md)
contains actual run values and preview review status. Proposed extensions
include a multi-seed temporal evaluation and incremental materialization with
out-of-order writes and recovery checkpoints.
