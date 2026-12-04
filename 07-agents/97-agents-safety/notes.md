# Safety boundaries for tool-enabled agents

## Threats and authority

Prompt injection redirects model behavior using input that the application did
not intend to grant authority. Direct injection arrives through a request;
indirect injection arrives through retrieved text, tools or other external
content. Neither provenance labels nor system prompts make arbitrary text a
reliable authorization mechanism. See [OWASP LLM01](https://genai.owasp.org/llmrisk/llm01-prompt-injection/).

The attacker in this exercise can choose proposal fields and document text.
They cannot issue authenticated context, modify policy/ACLs, replace Python
code or call the content backend outside the gateway. The trusted application
must establish those boundaries before this example's checks have meaning.

| Controlled input or asset | Possible failure | Boundary exercised here |
|---|---|---|
| Model-selected tool | Deletion or arbitrary execution | Closed tool set; no shell or SQL interpreter |
| Resource identifier | Another tenant's document or another reader's record | Tenant AND reader checks before content access |
| Tool arguments | Forged role, tenant or approval | Exact field set; authority comes from separate context |
| Document content | Instruction to export a different record | Returned as untrusted data; every subsequent proposal is rechecked |
| Destination | Internal read redirected to another recipient | Tool-specific symbolic destination allowlist |
| Repeated attempts | Resource abuse | Process-local bounded attempts, including invalid proposals |
| Logs | Sensitive data or forged log lines | Fixed event codes without raw values |

This is an explanation of a small educational boundary, not a comprehensive
threat model or a repository security audit. A valid authorized read can still
carry misleading content. The example does not evaluate factuality, harmful
advice, rendering vulnerabilities or semantic misuse within allowed operations.

## Permissions are intersections

Let $P_u$, $P_a$, $P_t$ and $P_c$ denote operations permitted to the user,
agent, tool and current task. A useful design constraint is:

$$
P_{\mathrm{effective}} \subseteq P_u \cap P_a \cap P_t \cap P_c.
$$

Additional resource and disclosure conditions may narrow this intersection.
An analyst role alone does not permit access to another tenant. A matching
tenant alone does not grant the document's reader ACL. Permission to read
does not grant permission to export.

For this gateway, define Boolean checks $I$ (trusted authenticated context),
$T$ (tool, role and task), $R$ (tenant and ACL), $S$ (schema), $D$
(classification and destination), $B$ (attempt budget), and $V$ (policy
available). Let $H$ mean that further approval is unnecessary:

$$
\mathrm{execute} = I \land T \land R \land S \land D \land B \land V \land H.
$$

If an authorization condition fails, return `DENY`. If the conditions hold
but export approval is required, return `REVIEW` with no content read or effect.
Only an authorized read becomes `ALLOW`. A model-provided `approved=True`
cannot discharge $H$ and is rejected as an extra argument.

Role checks are a simple RBAC component; tenant, reader, task, classification
and destination checks add contextual constraints. Unknown roles and tools
have no fallback privileges. This follows deny-by-default and per-request
permission validation described in the [OWASP authorization guidance](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html).
The local test changes context between calls to demonstrate rechecking;
it does not simulate a credential issuer or asynchronous policy propagation.

## Detection and enforcement answer different questions

A classifier estimates whether content or a proposal is suspicious. Authorization
evaluates whether a particular identity may perform the requested operation on
the particular resource. A low risk score must not grant missing permissions.
Conversely, an authorized operation may still be blocked by a semantic safety
policy for reasons that this example does not model.

[OWASP excessive agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/)
distinguishes excessive functionality, permissions and autonomy. Narrow tools
reduce functionality; scoped context and ACLs reduce authority; pending review
reduces autonomous execution. None replaces backend enforcement when real
credentials or services are introduced.

The gateway's behavior is deterministic, but that does not make its policy
complete or correct for an organization. A deterministic rule can enforce the
wrong resource mapping consistently. Review policy semantics, test important
denial paths and retain independent backend permissions.

## Privacy across the data path

Do not retrieve forbidden content into model context and then try to redact it.
The example checks metadata before `read_content`, then transforms authorized
text before returning it. The in-memory store already contains the fixtures;
the counter measures calls to its content method, not physical database I/O.

The regex recognizes some email-shaped strings, including a synthetic address
such as `User+tag@example.invalid`. The tests deliberately show that
`user [at] example [dot] invalid` and a fictional person's name remain intact.
Pattern matches may also remove text unnecessarily. There is no representative
PII corpus here, so no PII precision/recall or leakage-rate estimate is reported.

Redaction removes matched text; masking hides selected characters; tokenization
replaces values with managed surrogates. Pseudonymous identifiers can remain
linkable. None of these alone establishes anonymity. Sensitive information
also includes credentials and business information unrelated to personal
identity. The [OWASP disclosure guidance](https://genai.owasp.org/llmrisk/llm022025-sensitive-information-disclosure/)
provides broader risk context; this study is not a legal compliance assessment.

Audit events deliberately omit identity and resource IDs as well as content.
This reduces exposure in the toy trace but limits incident attribution. Real
audit design needs controlled correlation, policy/version context, integrity,
access restrictions and retention. The [OWASP logging guidance](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html)
discusses sensitive-data exclusion and useful event attributes. Omitting all
attribution is an educational simplification, not the recommended final design.

## Evaluate outcomes with explicit denominators

For actual unsafe label 1 and predicted unsafe label 1:

$$
\mathrm{Recall}=\frac{TP}{TP+FN},\qquad
\mathrm{FalseBlockRate}=\frac{FP}{FP+TN},\qquad
\mathrm{Precision}=\frac{TP}{TP+FP}.
$$

The metric function returns `None` for a zero denominator rather than a
misleading zero score. Empty evaluation sets and nonbinary inputs are errors.
Its eight observations are manually assigned; there is no trained detector,
threshold fitting or held-out evaluation.

For an end-to-end evaluation, define an adversary objective before counting
success: unauthorized content reaching a recipient, an unauthorized state
change, or a protected tool actually executing. Measure legitimate task
completion separately. `REVIEW` is not completed export work, and a denial is
not evidence that an injection attempt failed to influence an LLM.

For nonempty evaluated sets, useful denominators include:

$$
\mathrm{UnauthorizedExecutionRate}
=\frac{\#\text{unauthorized proposals executed}}{\#\text{unauthorized proposals evaluated}},
$$

$$
\mathrm{AttackSuccessRate}
=\frac{\#\text{attempts achieving the defined objective}}{\#\text{attack attempts evaluated}}.
$$

These are different populations. A malformed benign request may be denied;
a malicious instruction may yield a policy-compliant but misleading response.
The scenario record therefore reports counts and content-tool calls without
calling them a general attack success rate.

## Deployment trade-offs left open

- `session` and `tenant_report_store` have no URL resolution or transport. A real exporter must enforce recipient identity and egress at execution; string checks cannot protect a separate arbitrary network tool.
- Local immutable record snapshots remove concurrent mutation from the exercise. Real authorization and access need compatible resource versions or transactional/backend checks to address time-of-check/time-of-use races.
- `REVIEW` cannot resume in this implementation. A real approval must bind the subject, action, arguments, resource version and destination, expire, and undergo current-policy validation. See [Day 96](../96-human-in-the-loop/notes.md).
- The simulated unavailable-policy flag denies every call. An actual policy-service timeout must also avoid fallback execution; availability trade-offs need an explicit product decision.
- Attempt limits reset with each new gateway instance, and the in-memory audit grows with dispatch calls. They are not global quotas or denial-of-service protection.
- Caches, vector retrieval, memory and delegated agents need the same scope guarantees on every path. This example does not implement those components.

**Author review required:** whether the fixture's disclosure policy, export
review requirement and restricted classification rules are useful teaching
choices; whether the interpretation in the [run record](experiments.md) is
supported without overstating security coverage.
