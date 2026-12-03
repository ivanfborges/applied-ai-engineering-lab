# Coordination, evidence and dependent errors

## What is being coordinated?

An agent can be described by its accessible observations, memory, permitted
actions and decision policy, for example $a_{i,t}\sim\pi_i(\cdot\mid o_{i,t},m_{i,t})$.
Several roles can share a model while seeing different context and tools.
Classical multi-agent systems also include competitive and mixed objectives;
cooperative LLM workflows are only one part of that field.

This implementation uses ordinary functions for every policy. Its supervisor
selects a fixed dependency sequence from the route, rather than discovering a
plan. It illustrates interfaces used in agent coordination without demonstrating
autonomy or emergent collaboration.

Routing chooses a specialist; supervision also manages dependencies, budgets,
accepted state and completion. Generation and critique form a feedback loop.
Parallel workers can divide independent tasks or propose alternative answers;
decentralized peers can transfer ownership without a permanent supervisor.
These are composable arrangements. The distinctions follow the architectural
patterns in [Anthropic's Building effective agents](https://www.anthropic.com/research/building-effective-agents).

## State and communication contracts

The example passes immutable `Task` and `Candidate` records. A candidate carries
task ID, role, source ID and typed numeric fields. The supervisor alone owns
run progress and appends immutable attempt records. A worker receives only
its task, approved policy evidence and its previous feedback. One role cannot
mutate another's history. Failed runs expose diagnostic history and no final
output. The critic recomputes the expected amount from the application-owned
fixture, so a worker cannot approve itself.

This design models provenance binding, not authentication: IDs are supplied
in process and no signed source or external trust service exists. The declared
task kind is trusted input; it is not a ground-truth intent label inferred by
the system. A forged but otherwise identical fixture artifact is not detected
as a forgery. The source is fixed, and no temporal policy changes are modeled.

For concurrent work, let workers produce isolated, versioned artifacts. A
coordinator can validate task/version bindings, detect conflicts and commit an
explicit merge. Unrestricted mutation of a shared dictionary makes execution
order part of correctness. A blackboard is another possible communication
mechanism, but needs scope, retention and conflict rules; it is not automatically
a reliable shared memory. Durable recovery and idempotent external operations
would be separate concerns.

The implementation has a global budget of four **worker invocations** by default
and at most two attempts per role. Routing and critic evaluations do not consume
that counter. Worker failures do. This is not a token or monetary budget.
Repeated rejected candidates stop within a role; accepted candidates are
checked before repetition detection. When the per-role limit is consumed, the
run reports `attempt_budget_exhausted`; when another allowed attempt cannot
start because the global budget is spent, it reports `call_budget_exhausted`.
An explicit deadline and cancellation protocol would be necessary for workers
that might hang. Failure statuses do not send a message or enqueue human review.

## Topology is not message volume

For $n$ total participants including a supervisor, a star permits $n-1$
undirected communication pairs; a complete mesh permits $n(n-1)/2$. Counting
directed links doubles both. These are allowed connections, not messages per
execution. A sparse decentralized graph need not have quadratic connectivity.
Repeated feedback can make a star exchange many more messages than one pass
through a mesh. Actual volume depends on payload sizes and execution policy.

With independent subtasks of durations $t_i$, ideal serial work takes
$\sum_i t_i$, while unlimited-resource parallel work takes $\max_i t_i$ before
coordination and aggregation. Dependencies instead impose a critical path.
Parallelism does not remove worker calls or their total token consumption.
No concurrency or latency is measured in this study.

## Majority voting from first principles

For odd $n$ independent, identically distributed binary correctness indicators
with marginal correctness $p$, majority success is the binomial tail:

$$
M_n(p)=\sum_{k=(n+1)/2}^{n}\binom{n}{k}p^k(1-p)^{n-k}.
$$

For three voters, $M_3(p)=3p^2-2p^3$. At $p=0.8$, it equals 0.896.
With $p>0.5$, independent odd majorities can improve correctness; with $p<0.5$
they can make it worse. Odd sizes avoid tie-breaking, not dependence or bias.
The implementation limits ensembles to odd sizes from 1 through 101 to keep
the direct educational summation and sampled matrices small. Sampling uses
batches of at most 10,000 tasks, so memory does not grow with total task count.

For each synthetic task, draw a branch indicator $Z\sim\operatorname{Bernoulli}(\rho)$.
If $Z=1$, every voter receives the same correctness outcome
$Y\sim\operatorname{Bernoulli}(p)$. Otherwise, draw each outcome independently.
Thus:

$$
M_{n,\rho}(p)=\rho p+(1-\rho)M_n(p).
$$

The parameter $\rho$ is the **shared-branch probability**. In this particular
model, for $0<p<1$, pairwise correctness covariance is $\rho p(1-p)$ and
pairwise correlation happens to equal $\rho$. This does not justify treating a
measured correlation as sufficient to specify real ensemble behavior: other
joint distributions can have the same pairwise correlations and different
majority tails. At $p=0$ or $p=1$, correctness correlation is undefined.

This is a model of correctness indicators on binary tasks. For free-form
answers, several wrong answers need not match, and combining answers requires
an additional policy. The simulator has no language, communication or tools.
Shared models and sources motivate studying dependence but are not measured
by the chosen mixture.

For $m$ sampled tasks, the reported majority standard error is the plug-in
Bernoulli estimate $\sqrt{\hat M(1-\hat M)/m}$. A gain comparison uses
$D_j=\mathbb{1}(\text{majority correct})-\mathbb{1}(\text{first voter correct})$
on the same task. Its standard error is $s_D/\sqrt m$ with sample variance
denominator $m-1$. The two estimates are dependent; adding their marginal
variances would be inappropriate. A zero plug-in error at a deterministic
endpoint is not a general finite-sample uncertainty guarantee.

The CLI reuses seed 42 for each configuration. Within-row gain is paired;
rows with different ensemble sizes are not a matched system-performance
experiment. Sampling agreement checks numerical behavior, not the realism of
the assumed error distribution.

## Reliability and critic selection

If every mandatory stage must succeed, joint success obeys the chain rule:

$$
P(S_1,\ldots,S_k)=P(S_1)\prod_{i=2}^{k}P(S_i\mid S_1,\ldots,S_{i-1}).
$$

The simpler product of marginal probabilities requires independence. Recovery,
optional stages and downstream correction change the event being measured.
Intermediate validity alone does not prove a complete task succeeded.

Let generator correctness be $q$, critic false acceptance be
$\alpha=P(A\mid\text{incorrect})$, and false rejection be
$\beta=P(\neg A\mid\text{correct})$. For a single pass with nonzero acceptance:

$$
P(\text{correct}\mid A)=
\frac{q(1-\beta)}{q(1-\beta)+(1-q)\alpha}.
$$

This follows from conditional rates, without requiring generator/critic
independence. If acceptance probability is zero, conditional correctness is
undefined. Repeated selection and feedback change the candidate distribution;
one-pass rates cannot simply be reused for unlimited retries. Report coverage,
false acceptance and rejection alongside quality among accepted outputs.
The deterministic fixture critic here is not an estimated LLM evaluator.

Design, inter-agent alignment and verification failures are practical evaluation
targets. [Cemri et al.'s MAST study](https://arxiv.org/abs/2503.13657v3)
categorizes failures observed in LLM systems; this toy example does not reproduce
their dataset, annotation or benchmark results.

## Local execution record — 2026-12-03

Executed by Codex on Windows with Python 3.11.14, NumPy 2.4.6 and pytest 9.2.0,
using the repository's existing stable environment. No dependencies were
installed. These are new analytical runs, not results inherited from the
unexecuted source draft. Interpretations below require author review.

Commands from the repository root:

```powershell
python 07-agents/95-multi-agent-systems/example.py
python 07-agents/95-multi-agent-systems/from_scratch.py
python scripts/validate_repo.py tests --scope 07-agents/95-multi-agent-systems
```

The actual local invocations used the explicit interpreter at
`.local/environments/n09-full-2026-11-13/Scripts/python.exe` in place of `python`.
Both scripts printed JSON lines and wrote no files.

### Supervisor diagnostic

**Hypothesis:** a deterministic critic can reject the injected wrong rate,
allow a bounded repair, and prevent final completion on routing or budget failure.
**Configuration:** fictional 10% policy, calculation amount 100,000 cents,
half-up rounding, four worker calls and two attempts per role unless overridden.
Research and calculation run serially; the first calculation uses 15%.

| Case | Override | Observed status | Worker calls | Final output |
|---|---|---|---:|---|
| Research | None | `accepted` | 1 | Policy artifact |
| Repair | None | `accepted` | 3 | 10,000 cents |
| Unknown word: compute | None | `unroutable` | 0 | None |
| Declared calculation, research route | None | `route_mismatch` | 0 | None |
| One attempt per role | `max_attempts=1` | `attempt_budget_exhausted` | 2 | None |
| Two global calls | `max_calls=2` | `call_budget_exhausted` | 2 | None |

**Result:** the repair history recorded policy acceptance, rejection of 15,000
cents, and acceptance of 10,000 cents. **Interpretation candidate — author review
required:** independent checks and accepted-evidence handoffs enforce this
constructed completion contract. **Limitation:** the repair is scripted and the
critic knows the complete fixture; no routing accuracy, judge reliability,
agent reasoning or benefit over a direct function is established.

### Shared-outcome voting diagnostic

**Hypothesis:** simulated majority correctness follows the specified mixture;
increasing the shared-branch probability removes the independent-voting gain.
**Configuration:** $p=0.8$, 100,000 tasks per row, seed 42, odd sizes 3/5/9,
shared probabilities 0/0.5/1, batches of 10,000. Values below are probabilities,
not percentages; errors are Monte Carlo standard errors, not confidence bounds.

| Voters | Shared probability | Single observed | Majority observed | Exact majority | Majority SE | Paired gain | Gain SE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0 | 0.80033 | 0.89608 | 0.89600000 | 0.000965 | 0.09575 | 0.001225 |
| 3 | 0.5 | 0.80020 | 0.84812 | 0.84800000 | 0.001135 | 0.04792 | 0.000876 |
| 3 | 1 | 0.80023 | 0.80023 | 0.80000000 | 0.001264 | 0 | 0 |
| 5 | 0 | 0.80055 | 0.94176 | 0.94208000 | 0.000741 | 0.14121 | 0.001287 |
| 5 | 0.5 | 0.79967 | 0.87007 | 0.87104000 | 0.001063 | 0.07040 | 0.000940 |
| 5 | 1 | 0.79934 | 0.79934 | 0.80000000 | 0.001266 | 0 | 0 |
| 9 | 0 | 0.79881 | 0.97973 | 0.98041856 | 0.000446 | 0.18092 | 0.001284 |
| 9 | 0.5 | 0.79873 | 0.88900 | 0.89020928 | 0.000993 | 0.09027 | 0.000954 |
| 9 | 1 | 0.79880 | 0.79880 | 0.80000000 | 0.001268 | 0 | 0 |

**Result:** all nine majority estimates were within two reported standard
errors of their exact expectations. Fully shared outcomes had exactly zero
paired gain, even while observed marginal correctness fluctuated around 0.8.
**Interpretation candidate — author review required:** duplicated correctness
outcomes provide no voting benefit in this model. **Limitation:** the mixture
sets dependence by construction; this is not empirical LLM performance, a
general diversity result or an equal-compute comparison. More voters produce
more outcomes per task; latency and inference costs were not measured.

### Automated validation

The scoped runner passed 41 orchestration and 39 voting cases, **80 total**,
with no skips or warnings. Coverage includes rejected evidence, cross-task
binding, repeated candidates, expected failure/recovery, strict inputs,
rounding, budgets, state immutability, exhaustive small binary spaces,
deterministic limits and seeded sampling agreement. Tests establish those
cases, not author approval, Linux CI or production behavior.

Repository-wide structural checks parsed 734 public Python files and checked
2,879 internal links across 437 Markdown files. Dependency compatibility passed
for the existing 103 installed packages with
`uv --no-cache --offline pip check --python .local/environments/n09-full-2026-11-13/Scripts/python.exe`.
`git diff --check` reported no whitespace errors; Git emitted its usual
LF-to-CRLF conversion notices for the three edited indexes. These checks do
not execute the full curriculum's tests or verify GitHub rendering.

## Further evaluation ideas — not executed

For an actual model system, compare a direct workflow, one agent with tools,
and specialized roles on the same held-out tasks, tools and evidence. Include
equal token/cost budgets, unsuccessful runs and multiple seeds. Measure routing
accuracy, end-to-end correctness, coverage, critic confusion rates, calls per
successful task and latency distributions.

A critic ablation, semantic router replacement, real model comparison,
heterogeneous-error model and parallel/decentralized executor remain proposed.
No outcome from these studies is claimed. A production extension would also
need scoped permissions, external-effect idempotency, deadlines, audit and
recovery; adding agent names or a framework does not provide those guarantees.
