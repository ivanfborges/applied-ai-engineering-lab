# Executed synthetic diagnostics

## 2026-12-04 — Inventory validation and freshness policy

**Status:** executed locally by Codex; interpretation candidates require author
review. No earlier experiment record was replaced. These are designed functional
diagnostics, not availability, latency or inventory-correctness benchmarks.

### Hypotheses

1. With the default 300-second age limit, invalid primary evidence and stale
   cache evidence terminate without inventory data; a valid 60-second cache
   can recover a simulated timeout as a visibly degraded response.
2. Holding requests and source records fixed, relaxing only the age threshold
   changes which cached snapshots are accepted.

### Configuration and reproduction

Windows, Python **3.11.14**, pytest **9.2.0**. The runtime uses only the standard
library. Five requests are fixed in `example.py`, with no random sampling or seed.
The fixture clock is `2026-12-04T12:00:00+00:00`; it is synthetic observation context,
not the measured wall-clock time of execution. Primary observations have age 0;
cache ages are 60 and 900 seconds. At most two reads are permitted per task.
UUID4 trace identifiers vary; diagnostic rows and business outcomes do not.

Commands executed from the repository root, using the validated local interpreter:

```powershell
$py = ".\.local\environments\n09-full-2026-11-13\Scripts\python.exe"
& $py 07-agents/100-agent-project/example.py --logs --output 07-agents/100-agent-project/outputs/2026-12-04-default.json
& $py 07-agents/100-agent-project/example.py --freshness-study --output 07-agents/100-agent-project/outputs/2026-12-04-freshness.json
& $py scripts/validate_repo.py tests --scope 07-agents/100-agent-project
```

### Observed default outcomes

| Request | Outcome | Tool calls | Accepted quantity | Accepted source age |
|---|---|---:|---:|---:|
| `SKU-001` | `success` | 1 | 25 | 0 s |
| `SKU-002` | `degraded` | 2 | 12 | 60 s |
| `SKU-003` | `escalated` | 2 | None | None |
| `SKU-999` | `escalated` | 2 | None | None |
| `invalid` | `rejected` | 0 | None | None |

Seven source invocations occurred across the five cases. One primary quantity
failed validation; the corresponding fallback failed the age gate. The timeout
case retained its primary failure event and accepted cache provenance. The
invalid request emitted start/terminal events and never invoked a source.
All five traces had exactly one terminal event. The scoped suite passed **57
tests**, without skips or warnings in the inspected output; this was not the
repository-wide suite.

### Observed threshold diagnostic

All five requests were executed at each threshold, for 20 rows. Each row records
terminal status, call count and accepted source/quantity if present.

| Inclusive age limit | Primary accepted | Cache accepted | Escalated | Rejected | All calls |
|---:|---:|---:|---:|---:|---:|
| 30 s | 1 | 0 | 3 | 1 | 7 |
| 60 s | 1 | 1 | 2 | 1 | 7 |
| 300 s | 1 | 1 | 2 | 1 | 7 |
| 1,000 s | 1 | 2 | 1 | 1 | 7 |

The 60-second boundary was accepted inclusively. At 1,000 seconds, `SKU-003`
returned the cache's 8 units as `degraded`, despite its invalid primary quantity.
Changing the threshold did not change the seven attempted calls per group.

### Interpretation candidates — author review required

- Evidence validation prevented acceptance of negative inventory and excessive
  age in the default constructed case.
- Increasing the age limit increased accepted completion on these fixtures,
  without reducing the number of attempted source reads.
- The accepted 900-second snapshot illustrates a freshness trade-off. It is not
  evidence that 1,000 seconds is an appropriate business threshold.

### Limitations and artifacts

There is no independent changing-stock ground truth. Accepted completion does
not prove inventory correctness. Failure frequencies were chosen, not sampled;
no uncertainty interval, service reliability estimate or causal effect is claimed.
There was no LLM, network service, actual human escalation, enforced timeout,
latency measurement, token accounting, cost measurement or visual generation.

The complete JSON exports remain ignored in the topic's `outputs/` directory;
their contents were inspected and their ignored status checked. No generated
artifact was selected for versioning or linked as a public asset. This small
record is the intentional public result summary. Re-running the baseline yields
new trace IDs and should use a new output filename if preserving an earlier run.
