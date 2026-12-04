# Interview questions: a practical inventory agent

## Why call this an agent project if the policy is deterministic?

It exposes the proposal/observation/control boundary used by tool-using agents.
Its actual behavior is a deterministic workflow with fallback. That is the
appropriate baseline when the request and recovery rules are fixed; it does not
demonstrate a model's reasoning, online learning or autonomous planning.

## What is insufficient about a JSON schema?

A correctly typed quantity can belong to a different SKU or a stale snapshot.
This runtime additionally binds the request, checks permissions before each
dispatch, rejects future observations and labels cache provenance. Schema
validation does not establish the truth of the returned stock count.

## Which errors should select a fallback?

Explicit timeout, service unavailability, missing record and rejected evidence
are recoverable here. Permission denials stop. Unexpected errors propagate after
a failure event. Catching all exceptions as recoverable could hide a bug or
turn an authorization failure into access through a weaker source.

## How do you make fallback observable without exposing payloads?

Correlate events by trace ID, record ordered attempts and separate tool return
from result acceptance. Include fixed error categories and terminal status.
This example omits raw requests, quantities and exception messages from events.
Real observability additionally needs retention, access controls and failure
handling for the logging system; process-local events are insufficient.

## Does accepting more cached answers improve reliability?

It increases accepted completion under the configured rule, but may reduce
correctness if inventory changed. Recovery must be evaluated conditional on
primary failure, with source freshness and task-level truth checked separately.
The synthetic threshold diagnostic cannot estimate service availability.

## What must change before this can reserve stock?

Reading a snapshot does not reserve it. A mutation needs authoritative
authorization, atomic stock checks, action-bound consent where required,
idempotency or deduplication, durable receipts and reconciliation after ambiguous
timeouts. Automatically repeating the read controller's fallback policy would
not establish safe effect execution.

## What would justify an orchestration framework?

Durable resumable state, long-running steps and complex approval/recovery paths
could justify one. Two bounded read calls do not need a graph framework. A
framework would not replace application permissions or acceptance rules.
