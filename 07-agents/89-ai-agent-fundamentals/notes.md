# AI agent fundamentals — technical notes

## Definitions and control

Classical AI defines an agent through perception and action in an environment.
Reactive rules, search and learned policies can all implement agents. An LLM
is one possible policy component, and reinforcement learning is one possible
way to learn a policy. Neither is mandatory.

For LLM application design, the narrower workflow/agent distinction asks
whether authored transitions or model decisions control the sequence. This
study follows that useful convention while retaining the broader classical
meaning. Terminology varies; name the actual control mechanism when comparing
systems. [Anthropic's guide](https://www.anthropic.com/research/building-effective-agents)
provides the LLM-specific distinction.

The deterministic `decide` function is a classical rule-based policy. Its finite
choices are fully representable as a workflow; moving an `if` into a function
does not demonstrate a new level of autonomy. A workflow with feedback and loops
can adapt too. The example isolates responsibility for proposing versus executing
an action; it does not empirically distinguish general-purpose intelligence.

A chatbot is an interface property. State complexity, cost and predictability
cannot be inferred merely from a chat UI. Multi-agent systems require meaningful
decision-making roles and interaction, rather than several named prompts or
parallel model calls alone. A supervisor can delegate to specialists, peers can
exchange evidence, or a critic can request revisions. Shared permissions and
shared model errors can undermine the hoped-for independence.

## A minimal sequential model

Let $s_t$ be the external state, $o_t$ an observation, $z_t$ the controller's
internal state and $G$ the objective. One representation is:

$$
z_t=f(z_{t-1},a_{t-1},o_t),\qquad a_t\sim\pi(\cdot\mid z_t,G).
$$

A deterministic policy uses $a_t=\pi(z_t,G)$. Environment dynamics may be written
as $s_{t+1}\sim P(\cdot\mid s_t,a_t)$. Read-only actions can leave the external
state unchanged while changing what the controller knows. That is what happens
in this example: an order lookup reveals a tracking identifier before the
carrier lookup becomes useful.

An MDP additionally specifies a reward $R$ and discount $\gamma$; a common
finite-horizon objective is:

$$
\pi^*=\arg\max_\pi\mathbb{E}_\pi\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
$$

This formalism is conceptual here. The example does not learn a policy, estimate
transition probabilities or optimize this objective. Under partial observability,
a belief can be written $b_t(s)=P(s_t=s\mid h_t)$ for observation/action history
$h_t$. A message history or Python state object is not automatically such a
calibrated distribution. Relevant foundations appear in the
[AIMA contents](https://aima.cs.berkeley.edu/contents.html), Chapters 2 and 16–17.

## Policy, executor and evidence contract

`decide` proposes a tool based on observations and previously tried actions.
After the initial order lookup, it chooses among eligible tools by:

$$
a_t=\arg\max_{a\in U_t}\frac{I(a,z_t)}{C(a)}.
$$

$U_t$ excludes repeated or unavailable tools; $C$ is a positive synthetic cost.
Information values `0.8/0.9/0.6` are assigned scores, not entropy reductions or
success probabilities. The greedy policy does not plan around affordability:
if its top proposal is unaffordable, execution stops even if another action
could fit. Carrier precedes support on equal ratios for reproducibility.

The common executor checks the tool allowlist, order-lookup prerequisite,
repeated actions, maximum calls and remaining budget before executing. Failed
evidence lookups still consume their configured cost. A status is accepted only
from a fixture source: `processing` from order data, or `delivered/in_transit`
from carrier/support evidence after a shipped order is found. `shipped` alone
does not establish the current carrier status. Missing records leave uncertainty;
they are not fabricated “delivered” answers.

The chain intentionally continues after finding evidence, while workflow and
policy stop when the objective is met. All modes share the same execution limits.
At exact limits, an already completed objective remains `objective_met`; absence
of evidence after all eligible actions remains `no_evidence`. A rejected next
proposal records `budget_limit`, `step_limit` or `repeated_action`. Invalid tool
names and unmet prerequisites raise `ValueError` without executing a tool.

The comparison assumes trusted fixtures with compatible, fresh records and no
exceptions. First supported status wins; contradictory sources, timestamps and
source priority need a different evidence contract. These checks do not enforce
real IAM or isolate arbitrary Python policies. An LLM integration would need
validated structured proposals, independently enforced permissions, actual
deadlines, provider-error handling and end-to-end evaluation.

## Architectural trade-offs and evaluation

A stable OCR/extract/validate/persist procedure suits a chain or workflow. An
investigation whose evidence gaps determine subsequent searches may justify a
bounded agent. A hybrid can use a fixed approval workflow around an adaptive
investigation node. Calculations can remain ordinary deterministic functions.
These are design candidates, not measured rankings of architectures.

Extra agents add coordination, handoff and conflicting-state failure modes.
Compare against both a single-agent baseline and a suitable workflow before
attributing benefit to specialization. The
[Google Cloud design guide](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system)
discusses requirements and coordination patterns; no Google service runs here.

Outcome evaluation should distinguish correct completion, supported abstention
and operational termination. Trace evaluation should inspect chosen tools,
arguments, observations, redundant actions and constraint violations. A tool
call succeeding operationally does not prove the task was solved.

For $N>0$ episodes, task success is $N_{\text{correct}}/N$. Cost per correct
completion is $\sum_{i=1}^{N}c_i/N_{\text{correct}}$ and is undefined when no
tasks succeed. The script reports fixture-supported resolution, not a separate
real-world correctness estimate. No statistical generalization follows from
these four hand-authored cases.

If every one of $n$ decisions must be correct, and their correctness events are
independent with the same probability $p$, all-correct probability is $p^n$.
This is an illustrative identity, not an agent reliability estimator. Real
errors can be correlated and extra steps can recover mistakes. Similarly,
$J=Q-\lambda C-\mu L-\nu R$ is only a utility model if the weights put quality,
cost, latency and risk on compatible scales. Hard permission constraints belong
outside this weighted score. Neither formula is fitted to this demonstration.

## Executed diagnostic

**Run date:** 2026-12-02 (America/Sao_Paulo). Executed by Codex with Python
3.11.14 on Windows 10, build 19045, using the repository's stable local
interpreter. The example has no third-party dependencies or randomness.

**Hypothesis:** on these known paths, the default conditional workflow and
deterministic policy produce the same supported status and trajectory. Reducing
the budget or maximum calls blocks additional evidence collection without
inventing a delivery status.

**Configuration:** orders A–D from `demo_environment`; costs order/carrier/support
`1/2/4`; information scores `0.8/0.9/0.6`; three controllers per order. Three CLI
runs used `(budget, max_steps)` equal to `(7,3)`, `(3,3)` and `(7,1)`, producing
12 episodes each, 36 total. Commands from the repository root:

```sh
python 07-agents/89-ai-agent-fundamentals/example.py
python 07-agents/89-ai-agent-fundamentals/example.py --budget 3
python 07-agents/89-ai-agent-fundamentals/example.py --max-steps 1
```

**Observed default results:** each cell gives `calls / synthetic cost`.

| Order | Accepted status | Chain | Workflow | Policy loop |
|---|---|---:|---:|---:|
| A | processing | 3 / 7 | 1 / 1 | 1 / 1 |
| B | delivered | 3 / 7 | 2 / 3 | 2 / 3 |
| C | in_transit | 3 / 7 | 3 / 7 | 3 / 7 |
| D | unresolved | 3 / 7 | 3 / 7 | 3 / 7 |

Workflow and policy traces matched, including observation strings and status
sources, for each default order. C exhausted carrier evidence before using
support. D ended `no_evidence` for all modes and retained a null status.

With budget 3, A and B retained supported statuses in every mode; C and D
remained unresolved after two calls costing 3. The chain terminated
`budget_limit` on all four orders, including A and B where status was already
known; workflow and policy terminated `objective_met` on A and B. With maximum
one action, only A resolved; B–D stopped `step_limit` after order lookup. The
chain also recorded `step_limit` on A, while workflow and policy stopped on
success. No episode exceeded its budget or call limit.

Full JSON stdout captures and Python/platform metadata remain ignored under
`outputs/diagnostic-2026-12-02-184518Z/`; this small table is the intentional
public result summary. No generated asset is linked or selected for tracking.

**Interpretation candidate — author review required:** the authored workflow is
sufficient to reproduce this policy's default behavior, including early stopping
and fallback. The naive chain's extra calls reflect its deliberate design;
they do not establish inherent cost superiority of agents over chains. A final
status and the operational reason for termination answer different questions.

**Limitations:** four authored cases, synthetic accounting and deterministic
observations; no held-out tasks, model inference, real costs/latencies, source
conflicts, transport failures or production execution. The result does not show
when autonomous planning or additional agents improve task quality. Author
review of scenario labels and interpretations is still pending.

## Analytical suggestions and separate visual follow-up

The following items were suggestions at the analytical handoff. The separately
requested [visual companion](VISUAL_LAB.md) now implements the expanded-tool and
bounded transport-failure studies with its own configuration and records. It
does not replace the dated analytical results above.

- Add a new independent evidence tool and compare controller changes.
- Replace fixture misses with explicit timeout/exception observations and a
  bounded recovery contract; missing keys currently model only missing evidence.
- Evaluate freshness and conflicting sources before accepting a status.
- Compare a real LLM policy with the same tool schemas and workflow using held-out
  tasks, provider versions, actual usage and repeated runs.

The analytical tests also exercise changed costs and missing tracking as
contract checks. Source-conflict handling and real LLM policy evaluation remain
unexecuted suggestions; synthetic visual experiments do not supply those results.
