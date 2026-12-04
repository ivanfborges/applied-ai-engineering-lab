# Agent observability — interview questions

## Why is HTTP 200 insufficient for an agent?

It establishes a transport outcome, not task quality. A report can be delivered
with unsupported claims or missing evidence. Define independent success criteria,
link the evaluator result to the execution, and report evaluation coverage.
The example's semantic-failure control finishes operationally but fails its label.

## Why can tool errors rise while task success stays constant?

Retries or fallbacks can hide the impact on completion while raising cost,
latency and dependency pressure. Compare attempt error rate, retry amplification,
task outcome and tail latency for the same versioned cohort. A stable success
rate alone cannot establish that the system is healthy.

## Which latency should I optimize?

Start with task root duration and the dependency path responsible for waiting.
Summing nested or overlapping spans overstates elapsed time. A slow tool outside
the critical path may consume resources without determining response latency.
Segment human waiting, queue time, inference, tools and retries before selecting
an intervention; verify the effect on a comparable workload.

## How do you calculate cost per successful task?

Sum every task's direct model/tool/other costs, including failed tasks, and
divide by the number meeting the success criterion. With zero successes it is
undefined. Distinguish incomplete usage data and missing evaluation labels from
zero cost and failure. Reconcile provider charges and avoid adding parent rollups
to the child charges they already include.

## How would you instrument a distributed agent service?

Use maintained SDK instrumentation and supported context injection/extraction
across HTTP and messaging boundaries. Carry trace/span correlation into logs,
record bounded version and operation metadata, and export through a controlled
pipeline. Link delayed/fan-in work where a single parent is insufficient. Add
unsampled counters, outcome evaluation, retention policy and exporter health.
The local tracer demonstrates nesting only; it does not implement that system.

## Can you compute production failure rate from traces retaining every error?

Only with an appropriate population/design. Retaining fewer successful traces
inflates a naive failure proportion. Use unsampled counters or a justified
estimator with known inclusion probabilities and uncertainty. Tail sampling
cannot recover events already discarded upstream.

## What would you record after a prompt regression?

Compare application, prompt, model, tool and index versions on a held-out cohort.
Inspect routing, tool attempts, token/context growth, operational outcomes,
evaluation labels, coverage and root-latency distributions. Check workload shift
and missing telemetry before attributing causality to the prompt change.
Observational traces suggest explanations; a controlled comparison tests them.

## How do observability and privacy fit together?

Record actions, bounded metadata and outcomes without default payload capture.
Minimize before export, restrict access and define retention. Do not log secrets,
complete prompts or exception messages indiscriminately. Observability does not
require private model reasoning and does not replace execution authorization.

## A short explanation

Agent observability links task outcomes to model calls, tools, retries, latency
and resource consumption. Traces explain individual execution paths; metrics
describe populations; evaluation establishes task quality. I would combine them
with explicit versions and privacy controls, then optimize cost and latency
subject to the required task success and safety criteria.
