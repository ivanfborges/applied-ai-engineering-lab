# Day 108 visual lab · LLM evaluation

The lab evaluates five hypothetical document QA versions on the same 200–1,000
synthetic cases. Use the local gallery to inspect the measurements behind a
release decision. All labels are predefined or simulated. Every cost, latency
and release decision is illustrative.

## Run from the repository root

The repository uses Python 3.11 or newer. NumPy, pandas, Matplotlib, Pillow,
scikit-learn and Plotly are included in the canonical project dependencies.
Install the dev extra to run tests. The default experiments run offline once
dependencies are installed.

```powershell
python -m pip install -e ".[dev]"
$day = "08-mlops-llmops/108-llm-evaluation"
python "$day/visualize_llm_evaluation.py" --list
python "$day/visualize_llm_evaluation.py" --quick
python "$day/visualize_llm_evaluation.py" --all --seed 42 --n-cases 500
python "$day/visualize_llm_evaluation.py" --experiment bootstrap
python "$day/visualize_llm_evaluation.py" --experiment judge_calibration
python "$day/visualize_llm_evaluation.py" --experiment quality_gates
python "$day/visualize_llm_evaluation.py" --experiment regression
python "$day/visualize_llm_evaluation.py" --experiment dashboard
python "$day/visualize_llm_evaluation.py" --all --no-gif
python scripts/validate_repo.py tests --scope $day
```

Outputs default to a new timestamped folder under the topic's ignored
`outputs/` directory. Use `--output-dir PATH` for a new or empty
directory. Open `index.html` locally. Its links lead to standalone HTML,
GIF and PNG exports under `interactive/`, `animations/` and
`figures/`. The standalone Plotly pages include their JavaScript bundle and
are several megabytes each. No video encoder or visualization server is
required. The 3D figures use WebGL and include rotate, zoom and reset controls.
[Plotly's standalone HTML documentation](https://plotly.com/python/interactive-html-export/)

Quick mode runs experiments 01, 05, 07, 09, 13 and 16 with 600 bootstrap draws
and shorter holds on each GIF frame. Full mode uses 4,000 draws. PNG and GIF
inspection can use standard viewers. `--no-gif` skips GIF writing and
still computes their metrics, including for experiments 01 and 08.

## What to inspect

| Experiment | Question and artifact names |
|---|---|
| 01 · Pipeline | Follow case D1 from the golden set to an illustrative release decision. At the judge step, compare automated acceptance with the subsequent reference rejection. `01_evaluation_pipeline.gif` |
| 02 · Coverage | Toggle between two workloads of equal length. Compare distinct category and failure coverage, abstentions, held-out rows and critical cases. `02_golden_dataset_coverage.png` · `02_dataset_coverage_interactive.html` |
| 03 · Correctness and grounding | Hover for source, reply, reference, rationale and exact scores. The point position has small jitter to expose repeated scores. The marker size shows completeness. `03_correctness_vs_faithfulness.html` |
| 04 · Similarity | Rotate the SVD view and read the cosine from the original TF-IDF space. Compare an incorrect negation with correct paraphrases. `04_similarity_vs_correctness_3d.html` · `04_similarity_failure_examples.png` |
| 05 · Regression | Select a version to compare quality dimensions and same-case transitions against baseline. Compare aggregate gains with critical failures. `05_regression_testing.gif` · `05_version_comparison.html` |
| 06 · Composition | Duplicate Factual QA rows. Check which rates move, which are fixed and how the duplicated failure count changes. `06_aggregate_vs_slice_metrics.gif` · `06_slice_analysis.png` |
| 07 · Quality gates | Rotate the three-dimensional space and change the policy. The weighted plane and the two hard floors intersect to define acceptance. `07_quality_gate_3d.html` · `07_quality_gate_animation.gif` |
| 08 · Claim support | Watch assessed claims enter the denominator. A valid citation can accompany a contradiction. A short response can have perfect support and poor completeness. `08_claim_level_faithfulness.gif` |
| 09 · Judge calibration | Change prevalence, sensitivity and specificity as a scenario. Inspect false negatives and recall alongside accuracy. Failure is the positive class. `09_judge_calibration.gif` · `09_judge_confusion_matrix.html` |
| 10 · Judge biases | Swap positions, inspect score versus length within true-quality strata, and compare attribution and repeated judgments. `10_judge_biases.html` · `10_position_bias.gif` · `10_verbosity_bias.png` |
| 11 · Human agreement | Compare the two simulated labeling rows with disagreement and adjudication. Switch prevalence and independent error rates. `11_human_agreement.html` · `11_annotation_agreement.png` |
| 12 · Uncertainty | Compare integer equivalent counts, standard error, Wilson and normal intervals as the sample size grows. Look at 0% and 100% as well as the center. `12_statistical_uncertainty.gif` · `12_confidence_intervals.html` |
| 13 · Paired bootstrap | Follow difference calculation, resampling and interval construction. Switch scenarios on the HTML and compare the interval with zero and the −2 pp margin. `13_paired_bootstrap.gif` · `13_bootstrap_distribution.png` · `13_non_inferiority.html` |
| 14 · Pairwise preference | Compare half-credit win rates with absolute acceptability and check how often both answers fail. `14_pairwise_evaluation.gif` · `14_win_rate_vs_acceptability.html` |
| 15 · Trade-offs | Compare six evaluator strategies. Rotate the Plotly figure to inspect cost, coverage and recall. Point hover includes critical recall and human reviews. The PNG projects these same records onto two axes. `15_cost_reliability_tradeoffs_3d.html` · `15_evaluation_pareto_frontier.png` |
| 16 · Dashboard | Switch the candidate and release scenario. Find the blocked floor or unresolved interval, then examine the critical counts and evaluator errors behind the decision. `16_llm_evaluation_dashboard.html` |

## Files and evidence

- CLI, artifact inventory and focused export tests. [Generator](visualize_llm_evaluation.py)
  [Tests](tests/test_visual_lab.py)
- Case templates, generated version behavior, contract checks, claim labels and
  gold/retrieved evidence. [Synthetic data](synthetic_data.py)
- Case and release-policy views, evaluator diagnostics and deployment trade-offs.
  [Case experiments](visual_cases.py) · [Measurement experiments](visual_measurement.py) ·
  [Decision experiments](visual_decisions.py) · [Export utilities](visual_render.py)
- The application outcomes and metric functions used in the release fixture
  remain available independently. [Evaluation metrics](evaluation_metrics.py)

`metrics/synthetic_cases.csv` stores one row per case and application
version, with a stable golden context, retrieved context, reference, outcomes,
responses, checks, label rationale, simulated judge flag, latency and cost.
`metrics/version_metrics.csv` includes per-category counts and metric
denominators. Per-experiment CSV exports include scenario-level records, routes
and bootstrap draws. The full computed results, seeds, dependency versions and
artifact inventory are in `lab_run.json`. The HTML controls switch
precomputed cases, policies and operating points. They have no network or model
backend.

## Assumptions and limits

- The development and held-out tags illustrate partitioning; the displayed
  descriptive comparison uses both and performs no tuning. Templates share
  structure across cases. Treat resampling intervals as mechanism
  demonstrations. A representative population estimate requires a valid
  sampling design and attention to source-level dependence.
- Faithfulness excludes responses with zero annotated claims, completeness
  excludes cases with zero required facts, and citation accuracy excludes
  abstentions. Judge calibration uses failure as positive. Empty denominators
  are stored as undefined. Quality scores and release floors use proportions.
- The case evaluator reads supplied claim annotations. The simulated
  reviewer adjudication starts from the generating label. Judge biases and the
  style advantage in the pairwise experiment are injected mechanisms.
- Strategy evaluation uses $.005$ cost units and $.001$ seconds per
  deterministic check, $.08+.0002L$ cost units and $.35$ seconds per judge
  review (where $L$ is response length in characters), and $.95$ cost units
  and $22$ seconds per human review. Costs sum over applied stages. Latencies
  are serial stage averages. Semantic coverage is the share receiving a judge
  or human review. Human review overrides a judge flag in routed cases;
  deterministic failures remain blocked.
- The Pareto calculation compares the six discrete strategies under one
  synthetic workload. Thresholds, error rates and costs require calibration
  before any production application.

## Suggested extensions

Repeat the same experiments with grouped resampling by source document. Build
a separate judge calibration set and compare false acceptance by risk bucket
before changing routing. Run a blinded judge swap on paired responses and
preserve both raw orders and adjudicated outcomes.

The strongest candidate previews for author review are the quality gate GIF,
the judge calibration GIF and the paired bootstrap PNG or GIF. All default
exports are local regenerable artifacts.

Run settings, observed results and review candidates are recorded with their
dates. [Visual results](VISUAL_RESULTS.md)
