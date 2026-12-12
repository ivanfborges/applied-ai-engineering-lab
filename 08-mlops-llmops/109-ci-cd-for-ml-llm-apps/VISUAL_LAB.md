# Day 109 visual lab · CI/CD for ML and LLM apps

What does a release decision require after the application passes its basic
checks? This lab starts with the Day 109 synthetic document QA fixture and
follows evidence through offline evaluation, staged rollout and a compatible
rollback. Application answers and behavioral scores come from the local
fixture. Operational observations, infrastructure stages and traffic are
simulated.

## Run offline

Use Python 3.11 or newer. The repository's base dependencies provide NumPy,
Matplotlib, Pillow and Plotly. The canonical dev extra adds pytest.

~~~powershell
python -m pip install -e ".[dev]"
$day = "08-mlops-llmops/109-ci-cd-for-ml-llm-apps"
python "$day/visualizations.py" --all --quick
python "$day/visualizations.py" --all --seed 42
python "$day/visualizations.py" --only pipeline bootstrap canary
python "$day/visualizations.py" --only acceptance-region risk-surface --no-gif
python "$day/visualizations.py" --all --show
python scripts/validate_repo.py tests --scope $day
~~~

Open the printed html index directly in a browser. Each chart is standalone
and carries a bundled Plotly runtime. The rotating views use WebGL. The GIF
writer uses Pillow and needs no external video encoder. [Plotly HTML export](https://plotly.com/python/interactive-html-export/)
[Matplotlib Pillow writer](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html)

By default each run creates a fresh ignored folder under outputs. Use
--output-dir with a new or empty destination for a named run. The generator
accepts --seed, --fps, --dpi, --bootstrap-iterations and --sample-size. Quick
mode runs all selected modules with 600 bootstrap draws, 120 operational
samples, a mean of 120 requests per simulated minute and shorter 3D rotations.
Full defaults are 5,000 draws and 480 samples or requests per minute. DPI
sets PNG resolution and the GIF writer uses that value up to 100 DPI. The
--show flag opens static Matplotlib figures when a graphical backend is
available. Open the HTML separately for interactive controls.

## What each module answers

| Select with --only | Explore | Exports |
|---|---|---|
| pipeline | Which evidence allows a release to progress? Compare current stages, rejected gates, local exit status and the synthetic promotion decision. | 01 pipeline execution GIF and summary PNG |
| behavior | Where does a schema-valid regression appear? Compare exact answer-plus-citation correctness, issued citation validity, critical abstentions and simulated operational budgets on separate axes. | 02 dashboard PNG and HTML |
| gate | Which quality requirement binds? Change baseline, minimum, tolerance and candidate. Compare the candidate with the maximum of the two quality floors. | 03 heatmap PNG, controls HTML and sensitivity GIF |
| bootstrap | When does a positive paired change clear a margin? Follow the actual resample IDs, means and one-sided bound on two fixtures. | 04 paired trace GIF, distribution PNG and comparison HTML |
| acceptance-region | Can a release inside all three numeric limits be blocked? Rotate the feasible volume and hover over the explicitly unsafe point. | 05 rotating GIF, 3D HTML and PNG |
| canary | What causes a hold, promotion or rollback? Switch cohorts and inspect evidence counts, delayed quality, routed traffic and realized failures. | 06 two GIFs, comparison PNG and monitoring HTML |
| risk-surface | How does exposure change expected failures? Change request rate or observation duration and compare the operating points. | 07 rotating GIF, heatmap PNG and 3D controls HTML |
| strategies | What reaches users under each traffic strategy? Follow serving and mirrored paths separately and compare them with installed capacity. | 08 routing GIF and comparison PNG |
| confidence | How do integer case counts and extreme proportions affect uncertainty? Compare normal and Wilson intervals and the upper bound after zero events. | 09 interval PNG, GIF and HTML, plus zero-failure PNG |
| versioning | Why can a previous application revision still have an incompatible index? Inspect declared dependency edges, the rebuild and complete restoration. | 10 dependency GIF, mismatch PNG and compatibility JSON |
| schedule | Which evidence is useful at each milestone? Select a code, prompt, model, embedding or knowledge change and compare validation scope. | 11 testing layers PNG, schedule GIF and trade-offs HTML |

Continuous integration validates changed inputs. Continuous delivery prepares
a releasable artifact. Continuous deployment can promote that artifact under a
release policy. Continuous training generates new candidates, and scheduled
evaluation can surface degradation independently of code changes. The
scheduling module illustrates which evidence each trigger can require.

## Evidence and assumptions

- The fixed 12-case RAG fixture shares its expected answers with its knowledge
  base. Three version-independent unit assertions exercise core contracts and
  the existing local checks probe two integration paths and one smoke-style
  path. The smoke-stage animation places that in-process result after
  simulated staging. Correctness requires both the answer and the expected
  citation. Citation validity uses issued citations as its denominator.
  Abstention correctness uses the two unanswerable cases.
- Latency is sampled from hypothetical distributions and p95 is the sample
  quantile. Cost is a fixed educational token price times simulated usage.
  Versions share the same sampled workload shocks. The 3D acceptance region
  uses a 90% floor, 3 s p95 and $0.02 per request
  ceilings plus zero critical failures. Its policy illustrates simultaneous
  constraints. The analytical CLI and module 03 also show point non-regression.
- Module 04 resamples aligned case differences with replacement. The lower
  endpoint is an empirical one-sided 95% percentile statistic. Small samples,
  sparse failures and within-user or within-document dependence can compromise
  coverage. The larger scenario simulates independent paired outcomes under
  stated transition probabilities. It is a separate population from the RAG
  fixture and the analytical bootstrap.
- Module 06 uses Poisson arrivals and deterministic rounding of routing counts.
  Error counts, latency samples, token consumption and behavioral labels are
  simulated. Quality labels are independently sampled at 55% and mature after
  two simulated minutes. The decision window spans up to six minutes within the
  current traffic stage. Promotion requires at least 22 candidate requests and
  12 mature labels, error rate at most 7.5%, quality at least 80%, p95 at most
  3 s and cost at most $0.02 per request. Operational breaches can roll back
  after the request minimum while quality labels mature. The fully regressed
  rollout is a counterfactual that assumes its offline gate was bypassed.
  Stable measurements in these charts are per-minute context. The policy uses
  absolute candidate budgets. Full traffic begins after the 50% gate clears,
  with a new stage window. Following rollback, the chart can still show the
  completed candidate window beside zero current candidate traffic. The
  policy has no sequential inference calibration.
  [Google SRE canarying workbook](https://sre.google/workbook/canarying-releases/)
- The risk surface uses $R f t p_c$ for total expected candidate failures and
  $R f t(p_c-p_b)$ for excess failures relative to the same exposure at the
  stable failure probability. Rate is in requests per minute, time in
  minutes and fractions in $[0,1]$. The equal-time five-stage comparison
  sums expected failures over the same total duration as an immediate
  rollout. Lower exposure trades immediate risk for slower evidence collection.
- Wilson intervals and zero-event bounds assume independent representative
  observations. The normal interval is shown without clipping so its boundary
  failures remain visible. The exact upper bound solves $(1-p)^n=0.05$.
  [NIST confidence intervals for proportions](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)
- The manifest checker compares declared dependency versions. It does not
  validate model behavior, actual artifact integrity or state recovery. Shadow
  traffic requires explicit isolation from production writes and external
  side effects. Testing-layer ratings use illustrative ordinal values.

No deployment, provider call, live monitoring, cloud CI or production quality
measurement is involved. Model judge uncertainty and service dependencies are
outside the simulation.

## File map and run records

- [CLI and gallery](visualizations.py) · [Offline renderer](visual_render.py)
- [Synthetic evidence and statistics](visual_data.py) · [Canary simulation](visual_rollout.py)
- [Quality and uncertainty charts](visual_analysis.py) · [Delivery and routing charts](visual_delivery.py)
- [Numerical, state and export tests](tests/test_visual_lab.py)

The generated run report records the seed, dependency versions, settings,
configuration, paired draws, artifact paths and decisions. The manifest module
also exports its version compatibility trace. Exploratory artifacts stay under
the ignored outputs folder. [Dated visual results and review candidates](VISUAL_RESULTS.md)
