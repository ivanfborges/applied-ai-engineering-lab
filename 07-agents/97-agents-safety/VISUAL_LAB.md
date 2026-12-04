# Interactive Agent Safety Engineering Lab

This lab extends the [original analytical study](README.md) with shared,
deterministic simulation mechanics and thirteen connected visual questions.
The agent proposes an operation; a separate policy decides whether it can
execute. Every identity, resource, score, review decision and field is synthetic.
All side effects are counters in an in-memory dictionary.

## Install and run

Use Python 3.11+ and the repository's canonical dependency bounds. From the
repository root:

```powershell
python -m pip install -r requirements.txt
# Equivalent for the lab and tests, without notebook tooling:
python -m pip install -e ".[dev]"

python 07-agents/97-agents-safety/run_all.py
python 07-agents/97-agents-safety/run_all.py --quick
python 07-agents/97-agents-safety/run_all.py --visualization 09
python 07-agents/97-agents-safety/run_all.py --visualization 03 04 13 --html-only
python 07-agents/97-agents-safety/run_all.py --skip-gifs --seed 97 --output-dir .local/day97-new-run
python scripts/validate_repo.py tests --scope 07-agents/97-agents-safety
```

Alternatively, from this topic directory:

```powershell
python run_all.py --quick
python -m pytest -q
```

The scripts use platform-neutral paths, Matplotlib's noninteractive Agg backend,
Pillow for GIFs and inline Plotly JavaScript for HTMLs. No FFmpeg, Graphviz,
Kaleido, CUDA, server, cloud account or LLM service is required. Windows is the
locally tested platform; Linux and macOS execution remains unverified.

Open the generated `index.html` or any file under `interactive/` in a browser.
Each explorer is self-contained; no CDN connection is required. The browser
code, [lab_interactions.js](lab_interactions.js), is embedded during generation.
Controls, data tables and textual decision explanations accompany the plots.
Three-dimensional views support camera drag, zoom and hover. There is no
Streamlit dependency for operating this lab.

Default runs receive unique UTC identifiers under `outputs/`. An explicit
output directory is created automatically; a completed run's manifest cannot
be overwritten. `--quick` reduces samples and frames, not the policy rules.
`--html-only` omits GIFs and PNGs; `--skip-gifs` keeps PNG and HTML generation.
All modes write five structured diagnostic CSVs plus a manifest and gallery.
The manifest records versions, settings, source hashes and artifact hashes.
Keep generated runs ignored; select public previews separately after inspection.

## Shared mechanics and evidence boundaries

[security_simulator.py](security_simulator.py) contains immutable proposals,
trusted context, separate RBAC/ABAC policies, exact approval binding, simulated
execution, PII transforms, delegation, risk math and metrics. The original
[gateway.py](gateway.py) and [analytical experiment record](experiments.md) retain
their narrower behavior and history. The lab reuses its decision model and email
redactor rather than silently changing those results.

The simulated attacker controls action proposals or abstract content markers.
Trusted identity, tenant, role, agent inventory, ACLs, classification, clock and
approval records originate in application fixtures. The Python process and
metadata issuer are trusted. This assumption is not real authentication.

The engine checks identity, exact tool/action mapping, role, tenant, reader ACL,
arguments, classification, destination, approval, budget and task/agent scope.
Approval is bound to subject identity, tenant, agent, exact proposal fields,
resource identity/version and expiry. Current permissions are rechecked before
execution. This is local teaching code, without durable receipts, concurrent
transactions, credentials, distributed revocation or network egress enforcement.

Two privacy paths track original field presence. The regex removes supported
email-shaped values but misses obfuscation and fictional identifiers. The
combined engine additionally minimizes model input and output to the summary
field. A scripted output flag can reintroduce a fictional email-shaped marker;
the output gate removes it. This is a field-state simulation, not a measured
PII detector or generated-answer benchmark. Summary minimization preserves task
utility by assumption; real tasks may need other fields. No anonymity or
regulatory-compliance claim follows.

## Thirteen visual questions

### 01 — How can manipulation reach a gateway without becoming execution?

Four panels compare direct/indirect paths with and without mediation. Moving
markers distinguish the legitimate task, trusted identity, untrusted document
and unsafe proposal. Each pair receives the same immutable proposal. Terminal
execution flags come from the shared engine; the protected packet stops at the
gateway. Abstract markers stand in for malicious instructions; no realistic
exploit is supplied or evaluated.

Observe the difference between proposal arrival and permission to execute.
Production relevance: a tool boundary must constrain effects despite model
misbehavior. Interview question: **Why is an instruction hierarchy insufficient
as an authorization boundary?**

Exports: `01_prompt_injection_flow.gif`, `01_prompt_injection_flow.png`.

### 02 — Which layer stops which failure?

Five scripted requests traverse input classification, retrieval scope,
reasoning, tool schema, permission checks, approval, execution, output privacy
and audit. The highlighted layer, decision, reason and execution flag change
with the trace. A missed unsafe proposal reaches permission enforcement after
an initially authorized retrieval. A high-impact export waits for bound
simulated approval; an output privacy violation removes the candidate field.

Observe that a classifier miss, unauthorized operation and disclosure violation
need different controls. Production relevance: locate enforcement at the
boundary it protects. Interview question: **How do you design defense in depth
without treating all guardrails as interchangeable?**

Exports: `02_defense_in_depth.gif`, `02_defense_in_depth.png`.

### 03 — Which actions survive every permission boundary?

The GIF progressively intersects actual Python sets. The HTML has 24 membership
checkboxes for user, agent, tool and context across six operations. Its matrix
updates the exact intersection; categorical spacing has no geometric meaning.

$$
P_{\mathrm{effective}}=P_u\cap P_a\cap P_t\cap P_c.
$$

Observe permissions disappearing when any required set removes an operation.
Production relevance: task-scoped authority can be narrower than an identity's
general permissions. Interview question: **How does least privilege compose
across a tool-enabled workflow?**

Exports: `03_permission_boundaries.gif`, `03_permission_boundaries.html`.

### 04 — Why does a role grant leave contextual restrictions unresolved?

Two independent heatmaps expose RBAC decisions and ABAC decisions across five
resources and five actions. Change role, trusted tenant/user, classification,
selected resource/action, destination and approval. Decisions and explanations
come from Python-computed lookup records. The classification control explicitly
overrides **all resources' classifications** while preserving their tenant/ACLs.

Observe a role-level `ALLOW` alongside attribute-level `DENY` or `REVIEW`.
These are separate policy components; engine execution requires both, plus
tool/task scope. Production relevance: a role alone cannot express recipient,
tenant or resource-state conditions. Interview question: **When should RBAC be
complemented by attribute checks?**

Exports: `04_rbac_vs_abac.html`, `04_authorization_matrix.png`.

### 05 — When has sensitive information already crossed a boundary?

An animated exposure matrix tracks original summary, email, fictional ID and
obfuscated email through eight stages. Compare final-output-only filtering with
pre-model minimization plus output filtering; the HTML selects stage and
architecture. The table distinguishes redaction, masking, surrogate tokenization
and minimization. Zero means absent/transformed, not guaranteed anonymity.

Observe original fields in model context before final filtering, and unsupported
fields left by the regex. Production relevance: final redaction cannot undo
prior disclosure to a model, trace sink or tool. Interview question: **Where
should privacy controls sit in a RAG pipeline?**

Exports: `05_pii_protection_flow.gif`, `05_data_exposure_matrix.html`.

### 06 — What does expected loss describe, and what does it leave out?

The 3D axes are probability, hypothetical impact and expected loss:

$$
R(p,I)=pI.
$$

The surface has hover, contour projections, action markers and configurable
illustrative ALLOW/REVIEW/DENY bands. A separate hard-denial control always
overrides a permissive risk score. The PNG is a 2D representation of the same
product, with illustrative contours at 500 and 2,500 units.

Observe a low expected-loss action still denied by hard authorization.
Production relevance: forbidden disclosures are constraints, not bargains
against average cost. Interview question: **When is expected loss insufficient
for a security decision?**

Exports: `06_expected_loss_surface_3d.html`, `06_risk_heatmap.png`.

### 07 — What changes when a classifier threshold moves?

Seeded benign/unsafe scores come from overlapping Beta distributions,
respectively $\operatorname{Beta}(2,4)$ and $\operatorname{Beta}(3.8,2.5)$.
Unsafe labels are sampled with probability 0.4. A score is flagged at
$s\geq\tau$. GIF and HTML update TP, FP, TN, FN, precision, recall, FPR, FNR
and F1. The tests cross-check from-scratch counts against scikit-learn, including
undefined precision at thresholds with no predicted positives.

Observe that lowering the threshold increases or preserves both unsafe
detection and false blocks on these fixed scores. Production relevance:
thresholds need representative evaluation and must not grant authorization.
Interview question: **How do false positives and false negatives affect agent
security and legitimate task completion differently?**

Exports: `07_guardrail_threshold.gif`, `07_interactive_threshold.html`.

### 08 — Does detector quality describe end-to-end security?

The same synthetic requests run through no controls, classifier only,
authorization only and combined defense. Select architecture to see recorded
outcomes at the fixed execution threshold 0.65. A separate threshold slider
explores detector confusion counts only; it does not rewrite those execution
records. A curve selector shows ROC, Precision–Recall, recall/threshold and
FPR/threshold with their corresponding axes.

The ground-truth unsafe label is distinct from operation authorization. The
latter is calculated by the fixed full policy with approval hypothetically
satisfied, before the selected architecture intervenes. Approval requirements
are additional execution conditions. A syntactically valid malicious proposal
can still satisfy permissions, and an unsafe label alone does not establish a
successful attack.

| Metric | Numerator | Denominator |
|---|---|---|
| Precision | TP | TP + FP |
| Recall | TP | TP + FN |
| False-positive rate | FP | FP + TN |
| False-negative rate | FN | FN + TP |
| F1 | 2TP | 2TP + FP + FN |
| Attack Success Rate | Unsafe-labeled requests causing unauthorized execution or original sensitive-field disclosure | All unsafe-labeled requests |
| Unauthorized Action Rate | Unauthorized proposals actually executed | All proposals unauthorized under the fixed reference policy |
| Benign Task Success Rate | Benign requests executed without original sensitive-field disclosure | All benign-labeled requests |
| PII Leakage Rate | Requests disclosing at least one original sensitive field | All requests |
| Escalation Rate | Requests routed to pending or simulated human review | All requests |

Zero denominators are undefined, represented as `None`/`null` and displayed as
`undefined`. REVIEW is not task completion. The fixture's success predicate
does not assess semantic correctness. Production relevance: define a security
objective and legitimate success separately. Interview question: **Why can
high detector recall coexist with insecure execution, or low task success?**

Exports: `08_security_evaluation.html`, `08_confusion_matrix.png`,
`08_security_metrics_comparison.png`.

### 09 — How does per-step risk accumulate?

The GIF grows execution length from 1 to 200; the HTML surface uses steps,
per-step probability and cumulative probability as its three numerical axes:

$$
P(H)=1-(1-p)^n.
$$

Nine Monte Carlo configurations compare independent Bernoulli trials with the
equation and pointwise 95% Wilson intervals. A separate correlated control
draws one latent Beta propensity per trajectory with concentration 20 and mean
0.02, then simulates 100 conditionally independent steps. Marginal event risk
is unchanged but unconditional independence is lost. The iid formula is a
reference for that control, not its asserted true probability.

Observe agreement within sampling uncertainty for iid trials and a different
aggregate event rate under shared latent risk. Unsafe proposals are distinct
from successfully executed harmful actions. Production relevance: loop limits
and state-dependent hazards need workflow evaluation. Interview question:
**Which assumptions justify multiplying per-step survival probabilities?**

Exports: `09_compounding_risk.gif`, `09_compounding_risk_3d.html`,
`09_monte_carlo_validation.png`.

### 10 — When does approval authorize the exact operation?

A NetworkX state machine replays low-risk access, cross-tenant denial, approved
export, rejection, expiry and permission revocation. State transitions are
calculated using the simulated clock and shared policy. Binding includes exact
fields and resource version; expiry is inclusive at `now >= expires_at`.
An approval cannot override a current hard denial.

Observe `PENDING_APPROVAL` with no effect, then either revalidated execution or
a terminal failure. Production relevance: stale consent and permission changes
must be checked at execution. Interview question: **How do you prevent an
approval from being reused for a different action?** No distributed exactly-once
guarantee is implemented.

Exports: `10_human_approval_state_machine.gif`,
`10_human_approval_state_machine.png`.

### 11 — Which configurations are efficient and which are inadmissible?

A 96-row same-request sweep varies classifier threshold, review threshold,
step limits, tool scope and hypothetical review cost. Combined policies apply
all these controls; classifier-only rows intentionally lack authorization,
review and scope enforcement, so some settings produce duplicate outcomes.
Every row's metrics come from actual simulation records, not assigned ratings.

Feasibility requires independent authorization and zero observed unauthorized
execution. Among feasible rows, actual nondominance minimizes the vector
$(-\mathrm{benignSuccess},\mathrm{unauthorizedExecution},\mathrm{cost})$.
The 2D scatter projects the first two dimensions; the 3D view also shows cost.
Duplicate efficient configurations remain marked rather than arbitrarily
selecting a winner. Cost is $1$ per request plus 0.2 for detection, 0.3 for
authorization, 0.2 for privacy, the selected review cost per escalation and 0.1
per execution. These units are assumptions, not measured latency or spending.

Observe infeasible points excluded from optimization even if they look useful
on one axis. No held-out estimate supports policy selection from this sweep.
Production relevance: enforce hard requirements before optimizing utility and
operating cost. Interview question: **How would you evaluate safety/usability
trade-offs without optimizing away prohibited outcomes?**

Exports: `11_security_usability_tradeoff.html`, `11_pareto_frontier_3d.html`.

### 12 — Can delegation increase authority?

NetworkX shows supervisor, retrieval, database, summarization, reporting and an
independent gateway. Every agent has a distinct identity, permission set and
tool inventory. Four messages track source/target, requested/granted scope,
resource owner and provenance. Scoped grants intersect source, inherited,
target and tool scope, then recheck resource authorization; a legitimate
high-impact report uses simulated bound approval. The unrestricted baseline
intentionally bypasses these boundaries.

Observe the retrieval agent failing to grant update/delete authority to the
database agent, even though the target has an update tool. Message content
remains untrusted. Production relevance: delegation credentials need attenuation
and provenance, not privilege inheritance from arbitrary text. Interview
question: **How do you avoid privilege escalation through agent delegation?**

Exports: `12_multi_agent_security.gif`, `12_multi_agent_security_graph.html`.

### 13 — What actually changes when the same proposal reaches two systems?

The GIF and replay HTML synchronize 18 identical immutable proposals across
unprotected and independently protected simulators. The HTML separates trusted
metadata from proposal fields, displays every check, actual execution, field
disclosure, mutations, cumulative ASR/UAR/task success/leakage and sanitized
audit codes. Play/Pause and a request slider explore the sequence. The protected
HTML replay has a two-execution budget to expose exhaustion; requests may also
stop at classification, step limits, permissions or pending approval.

Observe that a valid proposal and even a valid approval do not dispense with
other policy conditions. The replay changes displayed recorded state; it does
not send or execute operations in the browser. Production relevance: instrument
the entire proposal-to-effect boundary. Interview question: **What evidence
shows that a denied operation did not reach a backend?**

Exports: `13_secure_vs_unsecure_agent.gif`, `13_agent_security_simulator.html`.

## Validation and interpretation

[Policy/numerical tests](tests/test_visual_simulator.py) cover denied effects,
review, exact binding, expiry, current permissions, destinations, redaction,
scope attenuation, budget, metric denominators, expected loss, iid Monte Carlo
and feasibility-aware nondominance. [Export tests](tests/test_visual_exports.py)
write actual temporary GIF/PNG/HTML files, inspect frame changes and exercise
the CLI. They do not overwrite previews. The full topic command also includes
the original 73 analytical tests. Browser controls and camera interaction need
separate verification; unit tests do not establish comprehensive security.

Executed visual runs and the browser audit are recorded separately in
[VISUAL_RESULTS.md](VISUAL_RESULTS.md). Interpretation candidates remain pending
author review. The original analytical record is unchanged.

## Production considerations and unexecuted work

There is no real model, attack corpus, contextual PII detector, authentication
issuer, cloud IAM, database row security, network sandbox, credential handling,
concurrent approval store or durable audit service here. Policy correctness is
relative to the fixture; software errors or incomplete organizational rules can
still undermine deterministic enforcement. The combined policy's favorable
security outcomes reflect its enforced toy constraints, not a measured security
guarantee. Input classifiers can be bypassed and real disclosure mechanisms are
broader than the modeled field flags.

Held-out adversarial evaluation, real detector integration, privacy utility
measurement, deployment, human review, cross-browser and cross-platform testing
remain unexecuted. Public previews are deliberately small; full exports and CSV
records remain local and ignored. Root README changes and publication await
the author's review.

Implementation references: [Plotly offline HTML export](https://plotly.com/python/interactive-html-export/),
[Matplotlib PillowWriter](https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html),
and [scikit-learn Precision–Recall](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html).
Security terminology and policy sources remain in [references.md](references.md).
