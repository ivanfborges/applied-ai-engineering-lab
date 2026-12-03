# Planning, execution and recovery

## Decomposition is an application contract

A planner maps an objective into tasks, dependencies and acceptance criteria.
A scheduler identifies eligible tasks; an executor invokes tools; an evaluator
decides whether the goal holds; a controller enforces limits and chooses recovery.
These are responsibilities, not a requirement for separate services or agents.

Sequential plans are easy to inspect. Hierarchical plans decompose subgoals.
Dependency graphs expose independent branches. Closed-loop replanning revises a
strategy when observations justify a change. An individual plan can remain a DAG
while the enclosing controller loops across revised plans.

An LLM may propose tasks, but structural validation and authorization remain
application responsibilities. This implementation validates names and dependencies;
it does not offer a generic argument-schema or resource-permission layer. Its
only tools operate on authored local data. Tool text is data, never an instruction
to modify the registry or the controller.

## State and readiness

A deterministic planning abstraction is $\mathcal{P}=(S,A,T,s_0,G)$, where actions
transform a state through $s_{t+1}=T(s_t,a_t)$ and success requires $s_H\in G$.
Uncertain transitions can instead be modeled by $P(s_{t+1}\mid s_t,a_t)$. An MDP
requires a state sufficient for those transitions; partial observability may
motivate a POMDP. The toy controller does not solve either optimization problem.

For tasks $V$, edges $E$ and validated completed tasks $C$, readiness is:

$$
R(C)=\{v\in V\setminus C:\operatorname{pred}(v)\subseteq C\}.
$$

Python's `TopologicalSorter` takes each node's **predecessors**, not successors.
The application rejects missing task IDs first because the library can otherwise
add predecessor-only nodes. It then rejects cycles and uses a topological order.
The executor accepts a task's output as completed even if the output is `False`;
the final fixture evaluator determines whether the objective is met. A failed
tool invocation never adds a completed record, so its descendants cannot run.

## Reuse and invalidation

Task identity alone is insufficient. The result key is conceptually:

$$
k_v=\operatorname{SHA256}(\text{task specification}_v,
                         \{(k_u,\text{output}_u):u\in\operatorname{pred}(v)\}).
$$

The specification includes the ID, tool, arguments, dependencies and manual
revision. Every execution first reconciles the whole plan in topological order.
If a result is missing or its fingerprint differs, dependent records are excluded
before any new calls. Removed tasks are also discarded. Extraction survives the
backup replan; source, draft and check do not. Tools receive copies of predecessor
outputs so accidental mutation cannot silently change stored upstream values.

This is cache invalidation under a **declared-input contract**. A tool's code,
environment or remote data can change without changing its name. The caller must
bump revisions or include data versions in arguments. There is no automatic
external-freshness detector, semantic equivalence checker or content authentication.
Inputs and outputs must serialize as finite JSON. Do not use this local checkpoint
format as an untrusted cross-tenant job interface.

## Budgets and failure classes

`max_retries` excludes the first attempt. For a given signature, at most
$1+\text{max\_retries}$ calls are allowed. Attempts are stored separately from
successful records; failed calls still consume the global cap. Permanent task
failures persist in a separate ledger so reopening the checkpoint does not repeat
them. An input or revision change creates a new signature but does not reset the
job's global consumed-call counter.

The rule controller changes the source once after either an unsatisfied goal or
an exhausted task attempt allowance. Pausing or exhausting the global budget
does not trigger recovery. A larger replan cap does not invent additional
strategies. No retry policy repairs absent evidence automatically: `None` is a
completed source observation, followed by goal failure and a possible source swap.

Unexpected programmer exceptions propagate. A checkpoint made before invocation
has already charged that attempt; an interrupted invocation can therefore consume
an allowance without producing an output. This favors conservative accounting,
and can leave no retry available even when an operation never reached its receiver.

## Long-running jobs and effects

The CLI writes a temporary JSON file and replaces the working checkpoint after
counting an invocation and after storing its output. The controller also persists
the recovery stage. Reloading restores counters and results, then reconciliation
decides what can be reused. This is single-writer local recovery at task boundaries,
not a queue, distributed lease or transactional database. Atomic replacement does
not guarantee survival of a power failure; no `fsync` durability protocol is used.

There is still a gap between invoking an external effect and saving its result.
If a payment succeeds in that gap, replay can duplicate it. Use a stable operation
identity tied to the intended business effect, receiver-side deduplication or a
transactional design. The cache fingerprint here is **not** an external idempotency
key: changing a plan should not automatically authorize repeating a business action.
The tools in this topic are pure; duplicate-effect prevention is not implemented
or measured. A conversation transcript also cannot replace an execution ledger.

## Parallelism and reliability: analytical models only

With task durations $t_v$, sequential time is $T_{seq}=\sum_v t_v$. With unlimited
workers, fixed durations and negligible overhead, the critical-path time is:

$$
T_{ideal}=\max_{p\in\mathcal{C}}\sum_{v\in p}t_v.
$$

For extraction taking 3 units, two parallel branches taking 5 and 4, and a join
taking 2, the sequential sum is 14 and ideal path length is 10. These are
calculated illustrations, not measured runtime. Worker limits, contention and
shared effects can prevent safe or useful parallel execution even without an edge.

If all $n$ required tasks succeed independently with identical probability $p$:

$$
P(\text{goal success})=p^n.
$$

For at most $k$ independent attempts per task with the same success probability:

$$
P(\text{all tasks succeed within allowances})=[1-(1-p)^k]^n.
$$

These formulas assume a correct plan and evaluator, no correlated failures,
no alternative routes, no global budget shortfall and no duplicated effects.
They are not reliability estimates for a real agent. A common outage or incorrect
initial assumption breaks independence. The original analytical protocol did not
run Monte Carlo; the separate [visual lab](VISUAL_LAB.md) now compares seeded
sequence simulations with these formulas and a shared-outage model.

## Choosing and evaluating an architecture

| Approach | Decision timing | Useful property | Main boundary |
|---|---|---|---|
| Fixed conditional workflow | Developer defines branches | Predictable known process | New goals need authored logic |
| ReAct-style loop | Next action depends on observations | Exploration and feedback | Long trajectories need explicit state and limits |
| Plan-and-execute | Decompose before execution, optionally revise | Inspectable dependencies and partial recovery | A valid graph can encode the wrong objective |
| Multi-agent coordination | Several workers or decision makers | Specialization when needed | Communication and shared-state complexity |

ReWOO separates planning from observations using references to intermediate
evidence. LLMCompiler studies dependency-aware parallel function execution.
Neither paper's reported results are reproduced by this sequential toy executor;
see the [primary reading](references.md). Planning and multi-agent coordination
are orthogonal; this study does not execute multiple agents.

Evaluate plan validity, task completion and goal success separately. Include
failed and interrupted trajectories. Operation counts are not token cost or
latency, and a sophisticated-looking plan is not evidence of useful completion.
Measure actual effects and counterfactual baselines before claiming an advantage.
The [executed table](README.md#executed-synthetic-diagnostic--2026-12-02) includes
the unavailable-source case precisely because reuse cannot repair missing inputs.

The [visual lab](VISUAL_LAB.md) adds bounded event-clock concurrency, local SQLite
checkpoints, a simulated receiving-system deduplication ledger and correlated-
failure simulations. Real distributed workers, external-service effect recovery
and an LLM planner tested on unseen objectives against a conditional workflow
baseline remain proposals. Interpretation candidates require author review.
