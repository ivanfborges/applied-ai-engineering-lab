# GenAI cost optimization visual lab

Compare spend, independently labeled synthetic success and latency on the same
tasks. The lab uses three fictional model tiers and runs entirely on the local
machine. The [analytical study](README.md) has its own earlier two-tier
experiment and configuration.

## Generate the gallery

From the repository root on Python 3.11 or newer. The canonical project
dependencies provide NumPy, Matplotlib, Pillow and Plotly.

```powershell
python -m pip install -e ".[dev]"
python 08-mlops-llmops/110-cost-optimization/visualizations.py --all --seed 42 --requests 10000
python 08-mlops-llmops/110-cost-optimization/visualizations.py --topic caching --topic pareto --no-gif --show
python scripts/validate_repo.py tests --scope 08-mlops-llmops/110-cost-optimization
```

Open `index.html` in the output directory printed by the CLI. The gallery links
to GIFs, PNGs, standalone Plotly charts and `run.json`. Each Plotly chart embeds
its own JavaScript and can be copied and opened independently. Hover to
inspect data and drag the 3D views to rotate them. [Plotly HTML export](https://plotly.com/python-api-reference/generated/plotly.io.to_html.html).

Use `--quality publication` for larger GIFs. The default preview preset uses
four frames per second, eight seconds per animation and 88 DPI. Publication
uses eight frames per second, ten seconds and 128 DPI. The GIF writer uses
Pillow. [Matplotlib PillowWriter](https://matplotlib.org/3.8.0/api/_as_gen/matplotlib.animation.PillowWriter.html).

Override with `--fps`,
`--duration` and `--dpi`. PNGs save at a minimum of 135 DPI. Each default run
creates a new ignored folder under the topic's `outputs/`. An explicit
`--output-dir` must be new or empty. The full gallery and reports regenerate
on demand.

## Explore the ten modules

| Topic | Outputs | What to inspect |
|---|---|---|
| `tokens` | `01_token_budgeting.gif`, `01_token_budget_quality.html` | Compare each stacked token segment before and after deduplication, summarization, retrieval changes, compression and output budgeting. Move the quality floor to find the cheapest feasible grid point. The saturating quality curve is an assumption. |
| `caching` | `02_caching_mechanisms.gif`, `02_cache_hit_rate_vs_cost.png`, `02_cache_economics_3d.html`, `02_cache_break_even_heatmap.png` | Follow avoided work in six conceptual paths. Contrast request hit probability with token coverage. Rotate the surface against uncached cost, then read the maximum overhead at a chosen hit probability and discount. KV states are conceptual. |
| `routing` | `03_model_routing.gif`, `03_routing_decision_boundary.html`, `03_routing_cost_quality_3d.html` | Compare premium-only with three-tier routing. Move both cutoffs and inspect how the decision regions change. The surface increases both cutoffs and varies the probability of an adjacent-tier mistake. |
| `fallback` | `04_fallback_cascade.gif`, `04_cascade_break_even.gif`, `04_cascade_cost_surface.html` | Follow validation, premium escalation, final validation and cost admission. The separate analytical figures vary fixed stage costs and show the break-even boundary and cases with no profitable fallback rate. |
| `batching` | `05_batching_scheduling.gif`, `05_batch_size_tradeoff.html`, `05_batching_tradeoff_3d.html` | Follow arrivals, shared setup, waiting, decode progress, padding and completion. Compare sequential, static, slot refill and asynchronous scheduling. The surface uses static groups with a timeout. |
| `agents` | `06_agent_cost_amplification.gif`, `06_retry_amplification_heatmap.png` | Inspect a trace with finite simulation limits and a budget-enforced trace. The grid estimates mean call count across 32 seeds for each iteration and retry limit pair. Tool and validator outcomes are scripted draws. |
| `policies` | `07_cost_per_success.gif`, `07_policy_comparison.html` | Compare costs, success, failure and latency on paired workload prefixes. Switch metrics and inspect the linear monthly cost projection at the configured volume. Configurations with no successes leave the ratio undefined. |
| `pareto` | `08_pareto_frontier.html`, `08_pareto_frontier_3d.html`, `08_pareto_optimization.gif` | Explore the same cost, quality and latency in two and three dimensions. Move the quality, P95, failure and spend limits to select the least expensive feasible candidate or see an empty feasible set. |
| `sensitivity` | `09_cost_sensitivity_heatmap.png`, `09_validator_sensitivity_heatmap.png`, `09_optimization_surface_3d.html` | In A the cap changes billed input and cache exposure. In B it also changes evidence retention while the router changes tier allocation. In C the validator changes initial acceptance, second-call spend and final delivery. Select a surface from the chart menu. |
| `architecture` | `10_end_to_end_architecture.gif` | Follow an identity decision, response reuse or retrieval and context budgeting, synchronous or batch inference, validation and possible escalation. Model share counts both initial and fallback calls. Deadline misses keep their incurred spend. |

## Change assumptions

```powershell
python 08-mlops-llmops/110-cost-optimization/visualizations.py --print-config
python 08-mlops-llmops/110-cost-optimization/visualizations.py --all --config path/to/local-config.json
```

Print the defaults, then save a JSON object containing the fields you want to
override. For example, `{"cache_hit": 0.4, "cache_coverage": 0.8, "cap": 0.017}`
changes hit probability, token coverage and task spend admission. A `models`
override supplies all three model objects in Small, Medium, Premium order.
Each model's three correctness probabilities follow the Extraction,
Summarization and Reasoning order. Internally, integer token prices are in
nanodollars per token, so 1,000 corresponds to USD 1 per million tokens.
Other costs and budgets in the JSON are in USD and timing fields are in seconds
except the explicitly named cache lifetime in hours.

The configuration exposes workload mix, model tariffs and reasoning usage,
input and output ceilings, cache lifetime, fills and lookups, routing thresholds
and errors, validator behavior, batch eligibility and discount compatibility,
agent retries and iterations, per-task cap and policy feasibility limits.
The gallery combines individual interactive controls and recorded parameter
sweeps. Scenario settings that change the underlying workload or prices take
effect on regeneration.

## Models behind the visuals

- **Tokens and cache.** The [original billing example](from_scratch.py)
  provides unit rates. The visual engine charges reasoning at the output rate.
  Prefix cache overhead is lookup cost plus write and TTL storage amortized over
  configured lookups per fill. The analytical cache plot uses $(1-h)C_m+hC_h+C_o$.
  With $C_m>C_h$, the break-even hit probability is $C_o/(C_m-C_h)$.
  The surface separates hit probability $h$ from eligible token coverage. The
  pricing model amortizes one cache fill over a fixed lifetime and lookup count.
  The synthetic quality multiplier uses $r=min(1,T_{mathrm{used}}/T_{mathrm{needed}})$
  and a normalized logistic curve $g(r)=sigma(k(r-m))/sigma(k(1-m))$ with
  midpoint $m$ and steepness $k$. The model multiplies its task-specific
  correctness by the input and output retention factors.
- **Routing and fallback.** The expected routing bill is router overhead plus
  a probability-weighted mixture of model bills. The synthetic router applies
  two thresholds to the maximum of risk and complexity, then occasionally
  shifts the chosen tier. Small and premium correctness can be correlated.
  The fixed-cost cascade uses $C_s+C_v+qC_p$ and breaks even at
  $q=1-(C_s+C_v)/C_p$. That analytical plot represents one validator charge
  and unconditional escalation on rejection. The simulation also charges
  final validation on executed fallback and can deny a second call.
- **Budgets and agent loops.** A synthetic task incurs only admitted stage
  charges. The inference replay knows each proposed charge from its fixed
  token fixture before admission. A real system would reserve against an
  enforceable ceiling and reconcile the actual bill. Agent traces compare
  bounds on attempts and available spend. A retry can incur a tool charge
  before another generation. A zero-cost stop records the first denied
  operation. The bounded agent and end-to-end architecture use the smaller of
  the global task cap and their respective scenario caps, `agent_cap` and
  `architecture_cap`.
- **Batching.** Sequential and static modes wait for all active sequences
  before starting another group. Continuous mode refills freed slots on
  discrete decode steps and pays setup when starting an idle group. Managed
  async uses the static scheduler after a configured release delay and applies
  a separate fictional token discount. Utilization measures useful decode
  slot time. Setup overhead uses a configurable synthetic per-launch fee
  separate from the model tariff. Decode times are simulated on a local CPU.
  In the shared inference engine, batch latency is a fixed
  surcharge. The detailed timeline is a separate scheduler experiment.
- **Outcomes and feasibility.** Cost per success includes spend on every
  offered task. Success and P95 use the full offered population, including
  zero-latency budget denials and paid late results. Inspect failure and budget
  counts alongside latency to avoid preferring a policy that drops work.
  Dominance minimizes cost per success and P95 and maximizes success. The
  configurable budget filter uses USD per offered task. A candidate without a
  defined success ratio stays outside the feasible set. The reported optimum
  applies to the tested grid.

## Source and evidence

- [visual_engine.py](visual_engine.py) holds the shared economic model.
- [visual_operations.py](visual_operations.py) generates schedules and agent traces.
- [visual_charts.py](visual_charts.py), [visual_animations.py](visual_animations.py)
  and [visual_render.py](visual_render.py) produce figures and offline exports.
- [visualizations.py](visualizations.py) provides the CLI and gallery.
- [Tests](tests/test_visual_cost_lab.py) validate analytical boundaries,
  paired replays, admission, scheduling and representative exports.

The charts label analytical models and synthetic observations. The architecture
represents identity and tenant decisions, deadlines, controlled failure and
human escalation as synthetic events. All execution uses local fixture logic.
Model quality, error dependence, billing and discount eligibility, cache
privacy, queue behavior and latency assumptions require empirical validation
for a production workload.
