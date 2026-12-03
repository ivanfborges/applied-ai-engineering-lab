# Primary references

Checked on 2026-12-03. These sources support the wider concepts; neither
certifies this educational implementation or provides its synthetic parameters.

- [NIST AI RMF 1.0 — Core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/).
  Governance, risk measurement and documented responsibilities across the AI
  lifecycle. This is a voluntary framework, not evidence of compliance or
  operational safety for the example. The page identifies its content as the
  2023 framework and notes that a revision is in progress.
- [LangGraph — Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts).
  Framework guidance for pausing, checkpointing and resuming with external input;
  also explains why side effects before an interrupt must tolerate replay.
  Consult current documentation when choosing a framework. This study neither
  installs nor executes LangGraph, and framework resumption does not itself
  authenticate a reviewer or enforce this application's policy.

All workflow limits, IDs, probability distributions, loss units, reviewer
performance assumptions and random seeds originate in the educational code.
No personal project history or private raw-study content is required to run it.

## Visual-phase implementation references

- [Python 3.11 sqlite3 — transaction control](https://docs.python.org/3.11/library/sqlite3.html#transaction-control).
  Connection contexts commit successful transactions and roll back exceptions;
  closing/reopening a connection is distinct from distributed recovery. The lab
  keeps the mock balance and receipt inside the same local transaction.
- [Plotly.js function reference](https://plotly.com/javascript/plotlyjs-function-reference/).
  The offline pages use bundled Plotly and `Plotly.react` with new data arrays
  when controls change. These pages do not depend on a hosted chart service.

Consulted on 2026-12-03. Installed versions are recorded in each generated run.
