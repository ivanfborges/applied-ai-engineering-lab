# Executed synthetic checks — 2026-12-04

## E1: integrated support scenario fixture

**Hypothesis.** Explicit consent, scoped reads and backend state checks should
allow supported requests while preventing unauthorized or unconfirmed state
changes. A post-commit timeout should not create an additional cancellation.

**Configuration.** Local Windows execution; Python 3.11.14, SQLite 3.50.4,
scikit-learn 1.9.1, pytest 9.2.0. Nineteen authored scenarios, each with a fresh
in-memory database containing four synthetic orders and three fictional policy
documents. The controller uses TF-IDF with English stop words, retrieval
threshold 0.25 and at most two API attempts per confirmation. No random sampling,
LLM, credentials, service or external dataset is used.

From the repository root, using the existing stable interpreter:

```powershell
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe 07-agents/99-conversational-agent/example.py
```

**Observed result.** All 19 scenario checks passed: 28 requests, five mock API
attempts and eight distinct handoffs. The evaluator checks expected outcome
sequences, all four orders' statuses/versions, the scoped read response, API
attempt counts and source IDs.
Those checks query storage independently of response messages, while sharing
the same authored scenario specification.

| Diagnostic | Observed behavior |
|---|---|
| Three policy queries | Returned the intended document IDs |
| Scoped order read | Returned pending status; foreign-owner access returned no accessible order |
| Cancellation proposal only | Created confirmation; left business state unchanged |
| Confirm and repeat | Cancelled once; repeated confirmation returned the receipt with one total API attempt |
| Foreign-owner or shipped-order cancellation | No confirmation and no API attempt |
| Negated, informational or unsupported wording | Stored a handoff; no cancellation |
| Explicit human request | Stored a handoff and blocked subsequent new session mutations |
| Read/retrieval outage | Stored a handoff while workflow storage remained available |
| Support outage and repeated request | One pending-delivery ticket for the session |
| Timeout before transaction | Two API attempts; one order version increment |
| Timeout after transaction | One API attempt; reconciled committed receipt |
| Post-commit timeout with unavailable receipt lookup | Business state cancelled, response remained an unknown-outcome handoff; repeated confirmation made no additional API call |

**Interpretation candidate — author review required.** Within this synchronous
mock, data authority and transaction receipts are sufficient to distinguish
completed business work from delivered responses and handoff state. Failing
to verify a response can coexist with a committed cancellation.

**Limitation.** The grammar, labels, data and failure schedule were constructed
together. This is not a representative language evaluation, independent
benchmark, security audit, remote failure test or estimate of enterprise
reliability. No latency, cost or human resolution was measured.

## E2: hypothetical expected-loss boundary

**Hypothesis and configuration.** With zero cost for correct automation,
incorrect automation cost 10 and constant human cost 1, the analytical threshold
is 0.90. The standalone function receives hypothetical probabilities
0.50, 0.70, 0.85, 0.90, 0.92 and 0.99, with authorization enabled and no mandatory
human-review constraint. Same Python environment as E1.

```powershell
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe 07-agents/99-conversational-agent/from_scratch.py
```

**Observed result.** The first three inputs selected `ESCALATE`; 0.90, 0.92 and
0.99 selected `AUTOMATE`. Equality follows the declared automation tie rule.

**Interpretation candidate — author review required.** Impact and review cost
change the allowed economic decision boundary, while hard authorization and
review constraints remain independent of that comparison.

**Limitation.** The probabilities and costs are assumptions, not calibrated
estimates or business measurements. Human errors and queues are omitted.
This function does not control the integrated workflow.

## Automated verification

```powershell
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe scripts/validate_repo.py tests --scope 07-agents/99-conversational-agent
```

The final scoped run passed **84 tests** across two isolated files: 66 application
tests and 18 decision-policy tests, with no skips or warnings reported. Checks
include cross-tenant/user/session confirmations, backend reauthorization, stale
versions, receipt/update rollback, repeated operations, bounded timeouts,
unknown-outcome recovery, body-free events and invalid numerical inputs.
Temporary-file tests reopen committed receipts and pending-delivery tickets.
They do not simulate power loss, concurrent workers or a remote database outage.

An earlier attempt stopped during collection because new test decorators had
invalid trailing colons. Those syntax errors were corrected before the passing
run; no result from that attempt is counted as a passed test.

Repository syntax validation passed for 779 Python files, internal-link
validation passed for 3,053 links in 462 files, and the offline dependency check
reported all 106 installed packages compatible. `git diff --check` passed;
Git printed its existing LF-to-CRLF conversion notices for the three edited
navigation files. These checks do not execute the complete curriculum or remote CI.

```powershell
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe scripts/validate_repo.py syntax
.\.local\environments\n09-full-2026-11-13\Scripts\python.exe scripts/validate_repo.py links
uv --no-cache --offline pip check --python .local/environments/n09-full-2026-11-13/Scripts/python.exe
git diff --check
```

The commands print to stdout. No generated output or preview was selected for
version control. Suggested classifier, threshold and concurrency studies in
[notes.md](notes.md) remain unexecuted. These records document local technical
evidence; author interpretation approval and production validation remain pending.
