# Day 87 — RAG Chain vs RAG Agent

When should retrieval be a fixed pipeline, and when should it be a tool?
The distinction is control over execution: application code specifies a
workflow; a model-directed agent selects actions from observations. Both can
use the same retriever. Multiple searches, retries, conditional branches or
function calling alone do not establish agentic behavior.

This matters when deciding whether dynamic investigation earns its added
decision cost, operational variability and evaluation burden. A wider retrieval
or a fixed route may solve the problem before model-directed control is needed.
The terminology follows [Anthropic's workflow/agent distinction](references.md).

## What the example isolates

[example.py](example.py) uses four **synthetic, fictional policy documents**,
document-fitted TF-IDF, explicit topic requirements and a shared extractive
response builder. It compares:

| Strategy | Control rule | Diagnostic purpose |
|---|---|---|
| Fixed chain, k=1 | Search once, then finish | Narrow baseline |
| Fixed chain, k=2 | Search once with a wider result set | Avoid attributing a top-k handicap to architecture |
| Routed chain, k=2 | Skip search for an explicitly labeled greeting | Show that routing need not be agentic |
| Adaptive simulation, k=1 | Search the question, then search a missing topic | Inspect state-dependent retrieval under 0/1/2/3-call caps |

The adaptive policy is handwritten Python. Under the model-directed definition
used here it is still a programmed workflow, **not an implemented LLM agent**.
It makes the policy/executor boundary inspectable without a framework, API,
download or credential. Replacing that policy with an LLM would require separate
evaluation; it would not make the existing proxy checks semantic validators.

Every strategy receives the same authored topic requirements. Greetings are
explicitly labeled. Coverage checks document topic metadata, not whether prose
supports a claim. The `covered` status means only that required labels were
retrieved. Incomplete cases abstain and retain their evidence in the trace.
A conflict control deliberately reaches full topic coverage while quoting
incompatible vacation allowances.

## Run from the repository root

Python 3.11+. Runtime dependencies already belong to the canonical
[pyproject.toml](../../pyproject.toml); `dev` adds pytest:

```powershell
python -m pip install -e ".[dev]"
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/example.py
python 06-rag-semantic-search/87-rag-chain-vs-rag-agent/example.py --save
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/87-rag-chain-vs-rag-agent
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

Ordinary execution prints 35 rows and the conflict control. `--save` additionally
writes a new dated JSON in ignored `outputs/`, containing source fixtures,
configurations, versions, evidence, public action traces and review status.
Paths resolve relative to the script, so execution does not depend on the
current working directory. No output preview is selected for publication.

## Read and inspect

- [Technical notes](notes.md): state, formulas, stopping rules, fairness,
  operational trade-offs and dated execution evidence.
- [Executable example](example.py): retriever, common output contract,
  bounded executor, comparison and conflict control.
- [Tests](tests/test_orchestration.py): coverage oracles, wider baseline,
  greeting route, invalid actions, budgets, repeated/no-progress searches,
  premature stopping, conflicts and CLI execution.
- [Interview questions](interview_questions.md) and [primary references](references.md).

The simulation does not measure language generation, model tool selection,
semantic relevance, factual verification, token usage, monetary cost or service
latency. It cannot establish that agents outperform chains. The practical
takeaway is to compare retrieval breadth and fixed routing alongside adaptation,
and to evaluate evidence sufficiency independently from loop termination.
**Author review required** for fixture labels and interpretation candidates.

[Module index](../README.md) · [Previous: RAG Evaluation](../86-rag-evaluation/)

## Private visual learning lab

The separate [visual learning guide](VISUAL_LAB.md) documents a larger synthetic
corpus, independent evaluation labels and four comparable control paths. Use
[visualize.py](visualize.py) to generate trace-driven animations, evidence
matrices, offline 3D explorers, modeled latency/utility controls and an empirical
dashboard. Generated galleries and experiment records remain ignored; there are
no curated public previews. This extension does not alter the analytical run
record above or turn the deterministic controller into an LLM agent.
