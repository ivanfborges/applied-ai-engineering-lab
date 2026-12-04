# Enterprise conversational architecture — offline visual lab

This separate visual phase connects instrumented SQLite execution to explicitly
defined mathematical and operational simulations. All data, identities, timing,
token usage, prices, confidence estimates, service times and architecture
abilities are synthetic. No LLM, remote API, cloud service or real operator is used.
**Interpretation review by the author is required.**

## Run and inspect

Use Python 3.11+ and the repository's base dependencies. Tests additionally use
the canonical `dev` extra; Node.js is required for Python/JavaScript parity.
Dependencies remain in [pyproject.toml](../../pyproject.toml); no separate
requirements file or specialized framework is needed.

```powershell
python -m pip install -e ".[dev]"
python 07-agents/99-conversational-agent/visualizations.py --help
python 07-agents/99-conversational-agent/visualizations.py --all --quick
python 07-agents/99-conversational-agent/visualizations.py --all --quick --frames 48 --fps 4
python 07-agents/99-conversational-agent/visualizations.py --only risk --quick
python 07-agents/99-conversational-agent/visualizations.py --only architecture --only transactions --quick
python 07-agents/99-conversational-agent/visualizations.py --only reliability --seed 42
python 07-agents/99-conversational-agent/visualizations.py --only dashboard --quick
python 07-agents/99-conversational-agent/visualizations.py --output-dir visualizations --quick --show
```

No arguments and `--all` both select all twelve groups. `--only` can be repeated.
Quick mode uses 400 population samples, 4,000 Monte Carlo trials, 24 animation
frames and 1200×800 images. The default profile uses 2,400 samples, 30,000 trials,
100 frames and 1400×900 images. Default playback is 6 fps; `--frames` and `--fps`
allow a slower, more detailed animation. `--show` opens only the gallery.
Rendering is headless, uses Pillow, and does not require FFmpeg or Kaleido.

Each command creates a new dated directory under the chosen output root. The
default root is the topic's ignored `outputs/visualizations/`. Every new run
also contains a local `.gitignore`, so custom output roots do not expose that
run's files to Git. Existing runs are not overwritten.

Open the printed directory's `index.html` in a browser. Its `static/`,
`animations/`, `interactive/` and `data/` directories contain the artifacts.
Every interactive page embeds Plotly, data and controls and can be opened
directly offline. Large repeated HTML payloads are intentional for standalone
portability; all remain local. The gallery links every generated artifact,
including all HTML views, and loads image previews lazily.

## Twelve connected questions

| Group / `--only` | Question and controls | Generated formats |
|---|---|---|
| 01 `architecture` | Why does each request activate a different path? Select a scenario, scrub events, or play packet movement through a stable layout. | PNG, GIF, HTML |
| 02 `routing` | Which rule errors propose unsafe actions? Inspect a real confusion matrix, template families and a rotatable TF-IDF/PCA projection with errors marked. | GIF, PNG, 3D HTML |
| 03 `retrieval` | Can accepted evidence be wrong? Select among answerable/unanswerable queries and change the acceptance threshold. | GIF, PNG, HTML |
| 04 `transactions` | What does a timeout leave uncertain? Inspect the state machine, consent, backend snapshot, receipt lookup and duplicate operation IDs. | PNG, GIF, HTML |
| 05 `risk` | How do impact and escalation cost change the loss boundary? Adjust probability and costs; toggle hard authorization and mandatory review. | Two GIFs, 2D and 3D HTML |
| 06 `reliability` | When does multiplying component reliability apply? Compare analysis with Monte Carlo and inspect independent/shared-outage assumptions. | GIF, two PNGs, 3D HTML |
| 07 `latency` | Which reads may overlap? Compare paired latency distributions and the computed dependency critical path. | GIF, PNG, HTML |
| 08 `coverage` | How does confidence distortion change risk? Move the automation threshold and compare calibrated versus inflated estimates. | PNG, GIF, HTML |
| 09 `queue` | What remains unfinished at the horizon? Change staffing, automation threshold and inspection time. | GIF, HTML, PNG |
| 10 `tradeoffs` | Which configuration survives three-objective dominance? Filter dominated/non-dominated designs and rotate the cost/latency/resolution plot. | Two HTMLs, PNG |
| 11 `dashboard` | How do internal events relate to verified goals? Filter traces by scenario, final route, outcome and event component. | Dashboard HTML, trace HTML, PNG |
| 12 `end-to-end` | Can you explain the entire request from evidence? Synchronize graph, conversation, event timeline, database and counters. | GIF, HTML |

The architecture, transaction and end-to-end GIFs sample six contrasting
execution traces, prioritizing consent, denied reads, tool execution, timeout,
reconciliation and endpoints. The HTML explorers expose all sixteen scenarios and every
recorded event. GIF sampling can skip intermediate transitions; use the HTML
scrubber for detailed reasoning or increase the frame count. The retrieval GIF
steps through three representative queries; the HTML includes all eight.
The requested architecture and end-to-end GIF filenames are aliases of the same
integrated graph/timeline replay; recommend only one of them for publication.
The transaction GIF presents that execution through a different state-machine view.

## What actually executes, and what is a model

[lab_simulation.py](lab_simulation.py) subclasses the existing
[ConversationalAgent](conversational_agent.py) and instruments its scoped SQL
reads, confirmation storage, conditional updates, receipt handling and support
records. It adds a read-only multi-source request and a refund-policy query to
the visual adapter, along with two additional synthetic policy documents. It
does not broaden the mutation grammar or change the original analytical example.

The local SQLite operations execute. UI, gateway and identity events represent
assumed application boundaries, rather than implemented services. Tokens,
per-component virtual durations and prices are explicit scripted quantities.
Events contain trace/request IDs, previous/next state, component, route, timing,
cost, status, authorization, escalation reason and the actual database snapshot.
Response behavior labels and goal-resolution checks are evaluated separately.

[lab_analysis.py](lab_analysis.py) supplies the separate models:

- **Routing:** 30 authored requests, including grouped paraphrases, negation
  and mixed intents. A deliberately brittle keyword baseline is compared with
  the original strict grammar. No classifier is trained. PCA is fitted only
  to display these TF-IDF features, not to evaluate a learned router or reveal
  LLM reasoning. Predicted actions in this dataset never execute tools.
- **Retrieval:** five fictional documents and eight labeled queries. Acceptance
  uses positive cosine similarity at least equal to the threshold; correctness
  uses an independent expected source ID, including `None` for unanswerable
  queries. A positive accepted score can still select an incorrect source.
- **Risk:** $L_{auto}=(1-p)C_e$, $L_{human}=C_h$, with $C_e>0$ and $C_h\geq0$.
  The clipped economic threshold is $\max(0,1-C_h/C_e)$; equality automates.
  Hard authorization and mandatory review override the loss comparison.
- **Reliability:** independent series success is $p^n$. Monte Carlo comparisons
  include Wilson 95% intervals. The shared-outage comparison fixes $p=0.95$,
  $n=6$ and $q=0.04$. Preserving component marginals requires conditional
  success $p/(1-q)$, yielding $(1-q)[p/(1-q)]^n$. Adding an outage to unchanged
  conditional components yields $(1-q)p^n$ and reduces their marginals. These
  are different comparisons; correlation has no universal directional effect.
  A separate retry model uses independent second attempts and human recovery
  probability 0.60. Shared outages cannot be assumed to vanish on retry.
- **Latency:** lognormal stage durations with medians 20, 90, 55, 110, 180 and
  15 ms, log-scale spread 0.35 and a shared load factor with log spread 0.15.
  Paired sequential/parallel requests use identical samples. The parallel DAG
  adds 12 ms overhead and overlaps only retrieval, database reads and API reads.
  Routing and response/validation dependencies remain ordered.
- **Selective automation:** true correctness probability follows Beta(5,2),
  and labels are drawn once as Bernoulli(true probability). The calibrated
  score equals that probability; the distorted estimate is
  $\min(1,0.35+0.75p)$. Authorization and mandatory review are separate flags.
  Coverage uses eligible cases; escalation uses all cases. Undefined accuracy
  and risk remain `None`/`null`. Cost is ten units per automated error plus one
  per escalation. Empirical curves are not forced to be monotonic.
- **Queue:** exponential interarrival mean 0.5 minutes, Gamma(2,0.8) service,
  FCFS scheduling and a 120-minute horizon. Shared arrival/service/confidence
  samples compare thresholds 0.5/0.7/0.9 and capacities 1/2/4. Waiting and
  in-service cases at the horizon remain unresolved. Mean wait covers assigned
  cases only. This isolated workload model assumes service completion resolves
  a support task; it does not estimate human answer correctness.
- **Architecture trade-offs:** five configurations share task family,
  difficulty, correctness draws, arrivals and service samples. Ability vectors,
  tokens, tool counts, thresholds and latency multipliers are exported alongside
  their results. Human resolution additionally requires service completion
  before the horizon and a separate success draw with probability 0.90.
  All token/tool costs and partial human service are counted, including failed
  and unfinished work. A cost per resolution with zero resolved tasks is
  undefined. Pareto dominance minimizes cost and p95 initial-response latency
  while maximizing verified resolutions over all requests. The p95 is not
  time to human resolution, and these abilities are not measured architecture rankings.

The scenario dashboard uses selected complete traces for its main cards.
Component filters affect the event chart and timeline, preserving complete-trace
denominators. Its keyword-routing confusion matrix and FCFS queue plot are
explicitly separate full-model diagnostics. Appropriate denials and escalations
can receive correct behavior labels while leaving the business goal unresolved.

## Files, verification and reproducibility

[visualizations.py](visualizations.py) owns CLI configuration, Matplotlib/Pillow
rendering, exports and manifests. [lab_interactions.js](lab_interactions.js)
provides embedded offline controls. Numerical controls for risk and coverage
have Python/JavaScript parity coverage. Rendering does not invoke the browser.

```powershell
python scripts/validate_repo.py tests --scope 07-agents/99-conversational-agent
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

[Model tests](tests/test_lab_models.py) check transaction boundaries, traces,
reliability, queue censoring, dependency scheduling, denominators and Pareto
directions. [Export tests](tests/test_lab_exports.py) produce every requested
PNG/GIF/HTML in temporary directories. Browser inspection is a separate step;
export tests alone do not establish interaction quality or WebGL support.

Each run's `run.json` records configuration, versions, source hashes,
completion/error status and artifact SHA-256 hashes. `data/lab.json` preserves the full scenario/model data;
eight CSV files expose events, outcomes and numerical tables. Numerical payloads
are seed-controlled. Run names and creation times deliberately differ; rendering
bytes and text-projection signs can vary across package/platform versions.

See [VISUAL_RESULTS.md](VISUAL_RESULTS.md) for actual executed scope, errors,
inspection evidence and preview recommendations. Generated outputs are ignored;
no large gallery, HTML or preview is promoted automatically. The root repository
READMEs and module index are outside this visual change's authorized edit scope.
