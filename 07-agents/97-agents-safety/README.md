# Day 97 — Agent Safety and Guardrails

Can a tool gateway stop an unauthorized operation even when an agent proposes
it and a detector misses it? This study separates behavioral detection from
application authorization using **synthetic documents and scripted proposals**.
It uses no LLM, network, credentials, public dataset or external service.

Tool-enabled systems can disclose data or change state, so assessing response
quality alone leaves important questions unanswered. Here, the application
checks identity context, tool permissions, task scope, resource access and
destination before exposing document content. The policy combines role-based
permissions with tenant, reader and classification attributes.

## What the gateway enforces

| Boundary | Educational policy |
|---|---|
| Trusted context | The application supplies identity, tenant, role and task permissions separately from model arguments |
| Arguments | Exactly three bounded string fields; extra authority claims such as `approved` are rejected |
| Tools and roles | Viewer can read; analyst can read or request export; unknown tools and roles are denied |
| Resource | Both matching tenant and explicit reader ACL are required before content access |
| Disclosure | Restricted documents are denied; internal reads return email-pattern-redacted text to `session` only |
| Approval | Authorized internal exports return `REVIEW`; no export executes |
| Availability and limits | Simulated policy outage denies execution; malformed proposals also consume the attempt budget |
| Audit | Fixed decision/reason/tool codes exclude prompts, identities and document content |

`ALLOW` permits a read; it does not certify the document's instructions as
trustworthy. The malicious-document fixture returns an injection instruction
as text without executing it. Subsequent proposals must pass the same gateway.
Direct/indirect injection outcomes are scripted, not produced by an attacked model.
The [OWASP prompt injection guidance](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)
provides the threat terminology; this implementation evaluates consequences of
selected proposals, not the effectiveness of injection detection.

## Run from the repository root

Python 3.11+; the two analytical scripts below use only the standard library.
Tests use pytest from the repository's `dev` extra. The separate visual lab
uses existing repository numerical and plotting dependencies.

```powershell
python 07-agents/97-agents-safety/example.py
python 07-agents/97-agents-safety/security_metrics.py
python scripts/validate_repo.py tests --scope 07-agents/97-agents-safety
```

The first command prints 14 scenario results, including `executed` and
`content_reads`. The second prints a hand-constructed confusion matrix and a
forced detector miss followed by actual authorization. Both write to stdout;
neither creates an output gallery or exports a document.

The [December 3, 2026 run](experiments.md) observed two authorized reads, eleven
denials and one pending review. All non-allow cases had zero content-tool calls.
The constructed detector has recall 0.75, false-block rate 0.25 and precision
0.75; its forced cross-tenant miss was denied by the gateway. These values are
fixture diagnostics, not estimates of real-world security effectiveness.
**Interpretation and policy choices require author review.**

## Files and reading path

- [gateway.py](gateway.py): strict proposal parsing, policy checks, synthetic storage and limited email redaction.
- [example.py](example.py): fourteen deterministic scenarios with isolated gateway state.
- [security_metrics.py](security_metrics.py): confusion counts, undefined-denominator handling and detector-miss control.
- [Gateway tests](tests/test_gateway.py) and [metric tests](tests/test_security_metrics.py): content-access invariants, malformed inputs, revocation between calls, audit minimization and known redaction limits.
- [Technical notes](notes.md): threat boundaries, permission intersections, privacy trade-offs and evaluation design.
- [Run record](experiments.md), [interview questions](interview_questions.md) and [primary references](references.md).

Read the [Day 90 tool-calling study](../90-tool-calling/) for strict dispatch
contracts and [Day 96](../96-human-in-the-loop/) for action-bound approval.
This study intentionally stops at pending review rather than duplicating an
approval service in the analytical gateway.

## Interactive visual engineering lab

The [visual lab guide](VISUAL_LAB.md) extends the analytical study with thirteen
connected demonstrations: injection flow, defense layers, permission sets,
RBAC/ABAC, PII propagation, expected loss, classifier thresholds, system metrics,
cumulative risk, bound approval, Pareto trade-offs, scoped delegation and paired
secure/unprotected execution. All operations remain synthetic and process-local.

```powershell
# From the repository root:
python -m pip install -e ".[dev]"
python 07-agents/97-agents-safety/run_all.py --quick
python 07-agents/97-agents-safety/run_all.py --visualization 09
python 07-agents/97-agents-safety/run_all.py --html-only
```

Open the generated `outputs/<run-id>/index.html` locally. Plotly explorers
bundle their runtime and work without APIs or CDN access. GIFs use Matplotlib
and Pillow. [run_all.py](run_all.py) supports visual selection, a seed, output
directory, quick mode and GIF/HTML selection. Completed manifests are preserved;
full runs and diagnostic CSVs remain ignored.

The shared [security_simulator.py](security_simulator.py) separates proposals,
trusted metadata, policy checks and effects; [visualizations.py](visualizations.py)
renders those records and [lab_interactions.js](lab_interactions.js) supplies
embedded controls. [Simulation tests](tests/test_visual_simulator.py) and
[real-export tests](tests/test_visual_exports.py) extend the original coverage.
The [visual run record](VISUAL_RESULTS.md) distinguishes executed configurations,
browser verification and interpretation candidates from unexecuted proposals.

Four deliberately selected previews total about 1.28 MiB. They use seed 97 and
quick-mode fixtures; the Monte Carlo preview uses 5,000 trajectories per
configuration, distinct from the full run's 30,000. See the
[preview manifest](assets/preview_manifest.json) for exact hashes, source runs
and sizes. Full galleries and HTMLs remain local and ignored.

![Paired synthetic proposals with independent enforcement](assets/13_secure_vs_unsecure_agent.gif)

![Changing threshold and detector errors on synthetic scores](assets/07_guardrail_threshold.gif)

The [direct/indirect injection flow](assets/01_prompt_injection_flow.gif) and
[Monte Carlo validation](assets/09_monte_carlo_validation.png) provide two
additional focused views. These previews illustrate mechanics and do not
establish production safety. Author interpretation review remains required.

## Limits and takeaways

The Python process, context issuer, metadata and policy configuration are
trusted. The caller must not control those objects or bypass `dispatch`.
Identity is simulated; tenant and ACL checks are local; destination names are
symbols, not network egress enforcement. Storage is process-local, and the
audit list has no durable retention, attribution or tamper protection.

Email regex replacement misses obfuscation, names and other PII. It does not
anonymize text or remove prompt injection. The analytical gateway has no
generated-answer filter or approval continuation. The separate lab adds a
synthetic field-output gate and simulated approval, without a real semantic
safety detector, credential validation, human approval service, concurrency
control or backend authorization.

The useful distinction is between a permitted action and a detector prediction.
Schema validity, model confidence, document instructions and a request for
approval each leave independent permission checks necessary. Passing these
tests establishes behavior on the stated fixtures, not production safety.
