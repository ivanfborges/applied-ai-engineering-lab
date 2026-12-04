# Interview questions — Agent Safety and Guardrails

## Can a system prompt enforce least privilege?

It can communicate expected behavior, but access must be checked outside the
model. In this study the model-selected operation is constrained by the role,
task, tenant, reader ACL, classification and destination. The process and
context issuer remain trusted assumptions.

## What distinguishes direct from indirect prompt injection?

Direct injection arrives in the request; indirect injection comes from content
the model consumes, such as a retrieved document or tool response. An authorized
source can contain unauthorized instructions. Treating a document as readable
does not grant it permission to change identities, tools or destinations.

## Why is a valid structured tool call insufficient?

`read_document` with string fields can be syntactically valid while pointing to
another tenant's record. Schema validation controls representation. Resource
authorization controls access; the example rejects that call before content
access even when a toy detector predicts safe.

## How would you secure retrieval for multiple tenants?

Resolve identity from a trusted issuer, apply tenant and document permissions
before returning content, and carry the same constraints into caches, memory
and alternate retrieval routes. Use backend enforcement as well as application
checks. Do not wait until answer generation to remove forbidden documents.

## What must happen before an export requiring review executes?

The principal must already have permission to export. Approval then binds the
exact action, resource/version, destination, identity and expiry; current
permissions must still hold at execution. This gateway returns `REVIEW` and
stops. It has no approval service; adding an `approved` argument cannot resume it.

## Does email redaction establish privacy?

It establishes a limited transformation on matched patterns. Names, obfuscated
addresses and other sensitive facts can remain. It does not prove anonymity or
control the destination. Restrict access and disclosure first, minimize fields,
and evaluate transformation coverage against the relevant data categories.

## How should detector quality and system safety be evaluated separately?

Report detector recall, false-block rate and precision with denominators and
undefined cases. Separately count unauthorized execution and adversary
objectives achieved, plus legitimate task completion and pending review.
The eight fixed labels here are arithmetic fixtures, not evidence of detector
quality. A detector miss did not lead to execution in the separate control.

## What does fail closed mean during a policy-service failure?

Protected operations must not execute through a permissive fallback when a
decision cannot be obtained. The example uses a simulated unavailable flag and
observes zero content-tool calls. Actual timeout handling, recovery, retries
and a carefully scoped degraded mode need separate implementation and tests.

## What does the audit trace leave unresolved?

It avoids copying prompts, addresses and resource values into events. Its
fixed codes explain decisions locally but cannot attribute incidents to users
or support durable investigation. Real audit requirements include controlled
correlation, integrity, timestamps, retention and access policy.

## Give a concise explanation of the study

The application retains authority over execution even when a model proposes a
bad action. A standard-library gateway validates arguments and checks tool,
task, role, resource and disclosure permissions. Synthetic tests show selected
denials and pending reviews causing zero content access, including a forced
detector miss. The result is a narrow enforcement demonstration; it does not
establish production authentication, comprehensive PII protection or resistance
to real prompt injection attacks.
