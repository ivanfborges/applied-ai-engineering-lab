# Day 96 — Human-in-the-Loop

[Agents module](../README.md) · [Roadmap](../../ROADMAP.md)

**How can an application pause a consequential action, obtain a qualified
decision and execute only the proposal that was approved?**

Human-in-the-loop (HITL) places human judgment at explicit decision points.
For agents, this means separating proposals from permission, presenting evidence
for review, escalating beyond delegated authority and recording decisions and
outcomes. It is useful for consequential communications, exceptional refunds
and changes to operational systems. A successful tool call does not establish
that anyone authorized it.

This study implements a **fictional refund approval workflow** and a separate
**synthetic review-cost comparison**. All actions, identities, evidence IDs,
losses and reviewer decisions are invented. There is no external dataset, LLM,
payment, network service or actual human-review experiment. Implementation and
local validation are separate from **author interpretation review, pending**.

## Two different questions

[from_scratch.py](from_scratch.py) makes every refund require human approval.
The trusted host supplies the policy and reviewer roster. A standard reviewer
can decide refunds up to 10,000 integer cents; larger proposals require a senior
reviewer, and amounts above 50,000 cents are blocked for everyone. These are
arbitrary teaching limits, not business recommendations.

Reviewers can approve, reject or escalate with a reason. Cross-tenant review,
self-approval and unknown reviewers are refused. Approval binds a workflow ID,
immutable action, complete policy and expiry tick through a SHA-256 digest.
Before the mock effect, execution checks the payload, deadline, current policy,
current reviewer authority, resource version and refundable balance. Changes
require a new proposal. An edit is never silently covered by an old approval.

The mock receipt ledger prevents a repeated workflow ID from producing a second
effect within the same store. Audit events include actor, reason, logical time,
state, action hash and proposal binding; a hash provides no authentication.
There is no polling loop while awaiting a decision. State remains in memory:
there is **no restart recovery, concurrent execution control or durable
idempotency**. The host and mock store are trusted, with no sandbox boundary.

[example.py](example.py) asks when optional review lowers modeled cost. It
compares autonomous execution, full review and a threshold selected on a
validation population, then evaluates all three on an independent test
population. The same test actions and simulated reviewer outcomes are reused
across policies. Estimated harmfulness is noisy; simulated ground truth is
kept separate. This economic model does not override the refund workflow's
mandatory controls.

## Files and execution

| File | Purpose |
|---|---|
| [from_scratch.py](from_scratch.py) | Approval state machine, mock resource, receipt ledger and five scripted cases |
| [example.py](example.py) | Review economics, synthetic populations, validation selection and held-out accounting |
| [tests/test_approval_workflow.py](tests/test_approval_workflow.py) | Approval, escalation, refusal, expiry, integrity, revalidation and duplicate effects |
| [tests/test_review_policy.py](tests/test_review_policy.py) | Cost identities, outcome enumeration, accounting and input validation |
| [notes.md](notes.md) | Theory, trust assumptions, trade-offs and dated execution record |
| [interview_questions.md](interview_questions.md) | Approval authority, recovery, human error and evaluation |
| [references.md](references.md) | Primary governance and orchestration references |

Run from the repository root using stable Python 3.11+:

```powershell
python 07-agents/96-human-in-the-loop/from_scratch.py
python 07-agents/96-human-in-the-loop/example.py
python scripts/validate_repo.py tests --scope 07-agents/96-human-in-the-loop
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

The state machine uses the standard library; simulation uses NumPy and tests
use pytest. Canonical dependencies are in [pyproject.toml](../../pyproject.toml).
For a new environment, use `python -m pip install -e ".[dev]"`.
Both scripts print JSON lines, work independently of the working directory
and create no output files. No additional agent framework is required.

The [2026-12-03 execution record](notes.md#local-execution-record--2026-12-03)
records five workflow cases and nine held-out policy rows. Approved and senior
cases each produced one mock effect despite replay; rejected, expired and
blocked cases produced none. All three validation seeds selected full review
from the candidate threshold grid. This constructed result does not establish
the best policy for real reviewers or a constrained review queue.

## Visual and interactive learning laboratory

The separately requested [visual laboratory](VISUAL_LAB.md) adds ten groups:
workflow paths, risk thresholds, risk/coverage curves, expected-cost surfaces,
reviewer errors, review queues, SQLite approval state, policy comparisons,
miscalibration/impact shift and an integrated offline control panel.

```powershell
python 07-agents/96-human-in-the-loop/visualize.py --all
python 07-agents/96-human-in-the-loop/visualize.py --all --quick
python 07-agents/96-human-in-the-loop/visualize.py --state-machine --queue
python 07-agents/96-human-in-the-loop/visualize.py --dashboard
```

Open `index.html` in the printed output directory. The
[single generator](visualize.py) composes the [shared simulation](hitl_simulation.py),
[SQLite mechanism](hitl_persistence.py), [raster figures](hitl_rendering.py)
and [offline HTML controls](hitl_html.py). The complete gallery remains ignored.
Native controls explore thresholds, reviewer quality, costs, impact, staffing,
arrival rates, review time and estimation bias without runtime network access.
The [guide](VISUAL_LAB.md) defines every denominator and distinguishes analytical
expectations, Monte Carlo outcomes and illustrative workflow paths.

The SQLite extension demonstrates checkpoint restoration and local transactional
mock receipts. It is separate from the original in-memory implementation above;
its capabilities must not be attributed retrospectively to `from_scratch.py`.
Likewise, visual results use different populations and policies from the original
analytical record. [Model](tests/test_visual_models.py),
[persistence](tests/test_persistence.py) and
[temporary export](tests/test_visual_exports.py) tests cover the extension.

Three deliberately inspected previews are public Git candidates; the
[preview manifest](assets/preview_manifest.json) binds their bytes to the
generator sources. The full local gallery contains the interactive pages.

![Six illustrative approval paths with a moving action token](assets/approval_workflow.gif)

![Paired synthetic coverage, selective loss, review workload and cost](assets/risk_coverage_tradeoff.png)

The [SQLite state and audit animation](assets/approval_state_machine.gif) replays
the eight actual local scenarios. Total selected image size is 2,081,985 bytes;
HTMLs, SQLite files and full data stay ignored. The complete topic suite passed
**122 tests**; the final local browser audit passed 76 checks with no JavaScript
errors or external HTTP requests and five Canvas/WebGL warnings. These checks
do not approve the interpretations or establish production safety.

## Takeaways and boundaries

Approval is specific consent; authorization determines who can give it and
what the executor may do. Escalation transfers a decision to a stronger review
tier and grants no automatic permission. A deadline reaching its boundary
fails closed. Completion receipts may be retrieved after expiry because
retrieval performs no additional effect.

Human review leaves residual harm and introduces false rejections, cost,
delay and capacity limits. The economic simulation does not model mandatory
rules, reviewer fatigue, queues, adversarial actions or actual risk calibration.
The workflow does not verify the meaning of evidence IDs or reviewer reasons,
authenticate people, protect an audit store or contact a human. These are
educational control mechanics, not production safety guarantees or author
approval of the interpretations.
