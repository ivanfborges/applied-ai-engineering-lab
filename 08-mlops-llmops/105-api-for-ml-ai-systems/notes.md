# API contracts for inference

[Day 104](../104-model-serving-patterns/) compared delivery patterns. Day 105
puts an online inference contract on the wire so a caller can distinguish bad
input, unavailable capacity and server failures without knowing how scoring works.

## Validation and model semantics

| Feature | Accepted JSON values | Meaning |
|---|---|---|
| `monthly_income` | Finite number in $(0, 10^6]$ | Monthly income in BRL |
| `debt_ratio` | Finite number in $[0, 1]$ | Fraction, so 35% is `0.35` |
| `credit_score` | Integer in $[300, 850]$ | Synthetic example scale |

All fields are required. Pydantic accepts integer literals for the two
floating-point fields and rejects numeric strings, booleans and unknown keys.
For `credit_score`, a JSON number written as `720.0` arrives as a float
under Python's JSON decoding and the strict integer field rejects it. The
generated OpenAPI schema gives clients types and bounds. JSON Schema models
integer-valued numbers differently from this runtime parsing rule, so pin the
expected behavior with examples and integration tests.
[Pydantic strict mode](https://docs.pydantic.dev/latest/concepts/strict_mode/)
[OpenAPI Schema Object](https://spec.openapis.org/oas/v3.1.0#schema-object)

For income $i$, debt ratio $d$ and credit score $c$, the synthetic score is

$$
z=-1.5+4d-0.004(c-600)-0.00005i,\qquad s=\frac{1}{1+e^{-z}}.
$$

The toy threshold assigns `high_risk` when $s \ge 0.5$. Higher values
represent greater modeled risk. The coefficients and threshold are authored
constants. There is no dataset, fitting or calibration. A plausible monthly
income in the wrong currency can pass every structural check. Semantic
validation also relies on upstream feature definitions, units and freshness.
For a fitted model, use versioned training transformations and confirm
online/offline parity. A schema-valid LLM response similarly requires a
separate check for evidence and factual correctness.

## HTTP design and failures

REST is an architectural style built around constraints such as a uniform
resource interface and stateless requests. `POST /v1/predict` is an
action-oriented HTTP interface. POST lets clients submit structured input in
the body. Producers should still keep feature
values out of access logs and traces. `/v1` versions the client interface;
`model_version` identifies which scoring rule produced the result. A model
update can materially change decisions even when the schema stays compatible.
Changing a field from monthly to annual income is a breaking change in meaning.
Adding an optional request field lets old clients talk to new servers, but
new clients sending it to an old strict server will be rejected. For a rolling
release, test both directions and sequence the rollout.
[HTTP semantics](https://www.rfc-editor.org/rfc/rfc9110.html)
[FastAPI response models](https://fastapi.tiangolo.com/tutorial/response-model/)

Input validation runs before scoring. A known missing predictor yields 503
after a valid request reaches inference. Liveness continues to return 200 in
that case, while readiness returns 503. An invalid score or unexpected
predictor exception yields 500. This example publishes its error model in
OpenAPI and uses server-generated request IDs for correlation. The generic
client response does not control which diagnostics an ASGI server writes to
internal logs. Real readiness can depend on artifact loading or essential
backends, and each worker owns its own runtime state.
[FastAPI exception handlers](https://fastapi.tiangolo.com/tutorial/handling-errors/)

A retryable hint identifies a potentially transient failure class. The caller
still needs an overall deadline, bounded attempts and backoff with jitter.
Use a durable idempotency key, scoped to the caller and bound to the request
payload, if submission creates a chargeable job or an effect. A timeout can
happen after the server has applied the effect. A correlation ID identifies a
request attempt, so it cannot deduplicate retries.
[HTTP idempotency semantics](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2.2)

## gRPC comparison

JSON and OpenAPI are convenient for HTTP clients and public integrations.
Native gRPC generally uses HTTP/2, a protocol buffer contract and generated
clients. It supports unary calls, server streaming, client streaming and
bidirectional streaming. For an internal typed inference service, a request
could carry the same features as follows.
[gRPC core concepts](https://grpc.io/docs/what-is-grpc/core-concepts/)

```proto
syntax = "proto3";
package scoring.v1;

service Scoring {
  rpc Predict(PredictRequest) returns (PredictResponse);
}

message PredictRequest {
  optional double monthly_income = 1;
  optional double debt_ratio = 2;
  optional int32 credit_score = 3;
}

message PredictResponse {
  enum Label {
    LABEL_UNSPECIFIED = 0;
    LABEL_LOW_RISK = 1;
    LABEL_HIGH_RISK = 2;
  }
  Label prediction = 1;
  double risk_score = 2;
  string model_version = 3;
}
```

This is an illustrative schema. Explicit field presence lets the server
distinguish omitted debt ratio from a present zero. The server still needs
to enforce required presence, ranges and finite values. Keep tag numbers stable
and reserve removed fields. Correlation can travel in response metadata.
`INVALID_ARGUMENT`, `UNAVAILABLE` and `INTERNAL` cover similar failure classes
to the demo's 422, 503 and 500, with transport-specific semantics. Set gRPC
deadlines explicitly and propagate the remaining budget to upstream calls.
Serialization, proxies, network and model execution all affect latency.
[Protocol Buffers proto3 guide](https://protobuf.dev/programming-guides/proto3/)
[gRPC status codes](https://grpc.io/docs/guides/status-codes/)
[gRPC deadlines](https://grpc.io/docs/guides/deadlines/)

## Serving and measurement

Use request-response when inference fits the client deadline. An `async def`
handler can overlap nonblocking upstream I/O. CPU-bound work still needs
capacity controls, and blocking calls can stall the event loop. For long
document or agent workflows, a durable job can return HTTP 202 and a status
URL after acceptance, with completion and retry state stored independently of
the connection. Streaming changes when output becomes useful and how partial
results, cancellation and backpressure reach the client.
[FastAPI concurrency and path operation functions](https://fastapi.tiangolo.com/async/#path-operation-functions)

For a sequential request, separate network, queue, validation, preprocessing,
inference and postprocessing time. Parallel stages require critical-path
timing. For a stable system, Little's Law gives $L = \lambda W$, where $L$ is
mean in-flight work, $\lambda$ is completion rate and $W$ is mean elapsed
time using the same system boundary. It gives no worker or replica count.
Track queue time, completion errors and p95/p99 by workload class. For
streaming, also track time to first useful output.

## Local contract check — December 11, 2026

**Hypothesis.** The same HTTP interface can distinguish malformed JSON,
invalid features, absent model readiness and an internal inference failure
while preserving the documented response shape and request correlation.

**Configuration.** Windows with Python 3.11.14, FastAPI 0.166.0,
Starlette 1.10.0, Pydantic 2.14.4, HTTPX 0.28.1 and pytest 9.2.0.
The scoped repository command exercises synthetic payloads via
HTTPX's in-process ASGI transport. It injects an absent predictor, failing
predictor and invalid scores through the application factory. A separate
Uvicorn 0.56.0 process listened on `127.0.0.1:8000` and accepted sequential
requests from HTTPX and PowerShell using the command in the [README](README.md).
[HTTPX ASGI transport](https://www.python-httpx.org/advanced/transports/#asgi-transport)

**Observed.** All 26 scoped cases passed. The fixture with monthly income
8000, debt ratio 0.35 and credit score 720 returned HTTP 200, `low_risk`
and a score of approximately 0.272892. Invalid JSON returned 400, invalid
features returned 422 and the absent predictor returned 503 for readiness
and valid prediction requests while liveness returned 200. Invalid scores
and a thrown exception returned 500. The cases checked the returned error
codes and request IDs against the contract.

Over loopback, liveness, readiness, OpenAPI and valid prediction returned
200. A numeric string in `credit_score` returned `422 INVALID_INPUT` and a
truncated JSON body returned `400 INVALID_JSON`. PowerShell returned the
same score as HTTPX for the valid fixture.

**Interpretation candidate (author review required).** In the exercised
cases a client can distinguish input correction, temporary unavailability
and an internal failure by status and error code. Real recovery still depends
on the caller's deadline, operation semantics and retry policy.

**Limitations.** The HTTP run used a single local worker and checked the
default predictor. The absent and failed predictors were tested in-process.
Performance, real model health, calibration, multi-worker and gRPC behavior
require separate evidence.

## Proposed follow-ups

- Compare strict validation with coercion using the same recorded payloads.
  Check which upstream integration bugs would be hidden.
- Send the same request through an old and new schema across both client and
  server versions. Add a field that is optional on the new version and see
  which requests still fail during a rolling release.
- Compare HTTP and gRPC only after fixing identical payload semantics, model,
  hardware and request budgets. Measure warm and cold runs separately.
