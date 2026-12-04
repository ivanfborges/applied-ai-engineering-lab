# Executed diagnostic — December 3, 2026

Executed by the AI coding assistant on Windows using Python 3.11.14 and
pytest 9.2.0. Runtime logic uses only the standard library. This is a new
constructed accounting diagnostic, not a production experiment or a rerun of
historical studies. **Interpretation candidates require author review.**

## Hypothesis and configuration

Keeping every failed attempt and using independent task labels should expose
three distinct quantities: operational completion, evaluated success and
tool-attempt errors. Including all spending should produce a higher cost per
successful task than the average cost per attempted task in this fixture.

The five scenarios in `example.py` use one planning call (1,000 input and 200
output tokens), up to two tool attempts and a generation call when the tool
succeeds. Normal generation uses 2,000 input and 500 output tokens. The
failed-generation control records 2,000 input and 100 output tokens, assumed
known despite the failure. Tool failure counts are scripted, not sampled.

Hypothetical USD prices: 2 per million input tokens, 8 per million output
tokens and 0.002 per tool attempt. Only direct model/tool spans carry costs.
Logical durations: plan 20 ms, successful tool 10 ms, failed tool 30 ms,
retry backoff 5 ms, generation 40 ms and failed generation 15 ms.
No seed is needed because there is no random sampling.

Commands from the repository root, using the stable local interpreter:

```powershell
$py = ".local/environments/n09-full-2026-11-13/Scripts/python.exe"
& $py 07-agents/98-agent-observability/example.py
& $py 07-agents/98-agent-observability/from_scratch.py
& $py scripts/validate_repo.py tests --scope 07-agents/98-agent-observability
```

## Observed fixture output

All times below come from the synthetic clock. They are not execution-time
measurements or estimates of a model's performance.

| Scenario | Root status | Evaluated success | Tool attempts / errors | Logical latency (ms) | Hypothetical USD |
|---|---|---|---|---:|---:|
| Clean | OK | true | 1 / 0 | 70 | 0.0136 |
| Recovered | OK | true | 2 / 1 | 105 | 0.0156 |
| Exhausted | ERROR | false | 2 / 2 | 85 | 0.0076 |
| Semantic failure | OK | false | 1 / 0 | 70 | 0.0136 |
| Model failure | ERROR | false | 1 / 0 | 45 | 0.0104 |

- Operational completions: 3 of 5. Evaluated successes: 2 of 5, with full coverage.
- Tool-attempt errors: 3 of 7 (approximately 42.86%).
- Input/output tokens: 13,000 / 2,600.
- Total cost: USD 0.0608. Cost per attempt: USD 0.01216.
- Cost per evaluated success, including all spending: USD 0.0304.
- Nearest-rank root P50/P95: 70 / 105 synthetic ms.

The focused test run passed 47 cases without skips or warnings. It covered
trace identity/hierarchy, interleaved asyncio roots, cancellation, restored and
stale context, exception-message exclusion, retry budgets, failed-call costs,
missing evaluation, empty denominators, invalid records and overlapping intervals.
Repeated fresh `run_demo()` calls produced equal records in the deterministic test.

`from_scratch.py` also executed with its default `perf_counter_ns` clock. The
failed tool remained `ERROR`, the replacement tool and root finished `OK`, and
both children referenced the same root/trace. Those durations measure local
context-manager overhead around trivial operations and are deliberately not
reported as a performance result.

## Interpretation candidates and limits

1. The recovered scenario demonstrates that a tool error and task success can
   coexist. The semantic-failure control demonstrates the reverse distinction
   between exception-free completion and task quality.
2. Failed calls and tasks consume declared resources. Averaging only successful
   tasks would omit part of the fixture's spending.
3. Root intervals avoid double counting nested/overlapping operations. The
   overlap assertion checks a constructed interval identity; it does not measure
   a real parallel workflow's speedup.

These outcomes follow from deliberately chosen fixtures, not estimated failure
probabilities or causal policy comparisons. The semantic labels are supplied,
prices are hypothetical, usage is complete by construction and latencies are
logical. Five tasks cannot support claims about production P95, availability,
LLM quality or retry-policy superiority. No SDK, collector, backend, distributed
propagation, trace sampling, real provider billing or human evaluation was tested.
The proposed follow-ups in [notes.md](notes.md) remain unexecuted.
