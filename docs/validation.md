# Validation contract

Run commands from the repository root with **stable Python 3.11 or newer**.
The canonical dependency bounds are in [pyproject.toml](../pyproject.toml).
Ranges are not a frozen numerical environment: retain versions with measured
results, and do not silently replace historical experiment records.

## Choose the scope

The full curriculum also requires **Node.js on PATH** for JavaScript parity
tests, including Day 86. Check `node --version` before running it; Python extras
do not install Node. Day 86's analytical-only file does not require Node.

```bash
python -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,imbalance,explainability,boosting,manifold,experimentation,deep-learning,nlp,embeddings,vector-search,agents,mlops]"
python -m nltk.downloader -d .local/nltk_data wordnet
python 06-rag-semantic-search/78-modern-embeddings/example.py --prepare-model
python 06-rag-semantic-search/84-reranking/example.py --prepare-model
python -m pip check
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
python scripts/validate_repo.py tests
python scripts/validate_repo.py apps
```

`python scripts/validate_repo.py all` combines the last four checks and is the
local check sequence used by [CI](../.github/workflows/quality.yml). CI also
checks installed optional-library imports. Install the complete extras above
before interpreting a full-suite result; otherwise optional tests can skip.
The `deep-learning` extra supplies PyTorch for Day 55 autograd and actual
CPU MLP tests; these tests require it and do not silently skip. Installing
the CPU wheel first avoids requiring GPU libraries. The Day 55 guide records
its tested environment separately from the historical reference runs below.
The `manifold` extra supplies UMAP for Day 40; its integration smoke test is
required and does not skip when that dependency is absent.
The `experimentation` extra supplies statsmodels for the Day 46 visual lab,
Day 48 correction checks and Day 51 clustered inference; their relevant tests
require the dependency.
Day 90's [tool calling study](../07-agents/90-tool-calling/) uses `.[dev,agents]`
for strict Pydantic v2 validation and HTTPX MockTransport integration. The focused
command is `python scripts/validate_repo.py tests --scope 07-agents/90-tool-calling`.
Tests require those libraries directly and use no network, credentials or LLM.
CI installs the same extra; mock timeout exceptions do not validate real network
timing. Notebooks additionally use `.[notebooks]` and are not executed by this runner.
Day 63's visual lab uses the `nlp` extra for NLTK and an explicit WordNet
download for resource-backed morphology. Its analytical scripts need neither.
CI installs both for the real morphology tests; runtime sections report a missing
resource and allow unrelated demonstrations to continue. Widgets never download
resources. WordNet data stays ignored under `.local/nltk_data/`.

Day 72 uses `tiktoken` from the same `nlp` extra. Its real-encoding tests
require `cl100k_base` and `o200k_base` resources and do not skip on missing
dependencies. Prepare them with
`python -c "import tiktoken; [tiktoken.get_encoding(n) for n in ('cl100k_base', 'o200k_base')]"`
while online, as CI does during dependency installation. Later runs use the
hash-verified cache. `TIKTOKEN_CACHE_DIR` can select an ignored local directory;
otherwise the library uses a system temporary cache. These are tokenizer files,
not model weights. Tests do not send text to an LLM API.
Its visual lab additionally uses the same extra's `tokenizers` and `sentencepiece`
to train small synthetic local models. No Hugging Face model download or account
is used. Topic tests include AppTest interactions and two temporary real-export
checks; `--exclude-rendering` omits those exports only. The ten-section app is
checked directly by its topic tests rather than added to the six-app global registry.

Day 78's [modern embeddings study](../06-rag-semantic-search/78-modern-embeddings/)
uses the `embeddings` extra for Sentence Transformers. Prepare its pinned public
MiniLM files explicitly while online using the command above (roughly 90 MB of
weights plus configuration). Resources stay under the topic's ignored
`outputs/model-cache/`. Its required CPU integration test loads local files only
and fails if the model or package is missing; it never downloads or silently skips.
The NumPy and TF-IDF paths need only the base runtime. For focused verification:

```bash
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/78-modern-embeddings
```

This checks geometry, independent sklearn agreement, token-limit rejection and
real encoder shapes, not a relevance benchmark or production retrieval system.

Day 79's [vector database study](../06-rag-semantic-search/79-vector-databases/)
uses `.[dev,vector-search]` for CPU FAISS. Its integration tests require the real
library, exercise Flat/HNSW/IVFFlat and a temporary index persistence round-trip,
and do not skip when FAISS is absent. The synthetic inputs require no model
download, database server or credentials. Run its focused checks with:

```bash
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/79-vector-databases
```

That scope also includes the separately authorized visual laboratory's numerical
and real-export tests: PQ/ADC, eligibility, RRF, context budgets, temporary
GIF/PNG/HTML generation and a small measured FAISS CSV grid. Tests do not overwrite
curated previews or historical runs. Browser interaction has separate evidence
in the topic's visual guide.

Day 84's [reranking study](../06-rag-semantic-search/84-reranking/) uses the
existing `.[dev,embeddings]` extra and a pinned cross-encoder. Prepare it with
`python 06-rag-semantic-search/84-reranking/example.py --prepare-model` before
running `python scripts/validate_repo.py tests --scope 06-rag-semantic-search/84-reranking`.
Preparation may download the public weights; ordinary inference and tests
require the local snapshot and do not silently download or skip integration.
The default model cache is shared with Day 78. CI prepares both models explicitly.
For a fresh full Day 84 scope, run **both** preparation commands above: sharing a
cache directory does not mean that preparing either model prepares the other.
That topic scope also includes its visual numerical tests and real temporary
PNG/GIF/offline-HTML/CSV exports. The eager-attention integration test requires
the actual pinned reranker and bi-encoder; it does not download or silently
skip them. Browser/client parity and local timing have separate dated evidence
in the [visual guide](../06-rag-semantic-search/84-reranking/VISUAL_LAB.md).

For a small change, run its specific test file, then syntax and links:

```bash
python -m pytest -q scripts/tests/test_validate_repo.py
```

## Focused iteration and resource limits

Do not rerun the whole curriculum after every local change. Select a public
topic directory or test file; the runner still isolates each selected file:

```bash
python scripts/validate_repo.py tests --scope scripts/tests
python scripts/validate_repo.py tests --scope 03-statistics-experimentation/47-product-metrics-guardrails
python scripts/validate_repo.py tests --scope 02-unsupervised-recommender-systems/37-dbscan-density-based-clustering --exclude-rendering
```

`--exclude-rendering` requires an explicit test scope and deselects only tests
marked `rendering`. Seven real-export functions in Days 37/38/40/48 are initially
classified; other legacy rendering may be unmarked and remains eligible. This
is a **partial check**, not a guarantee of zero rendering or full coverage.
Numerical/integration checks in those visual test files remain eligible.
Read pytest's actual passed, skipped and deselected counts. An empty selection
fails instead of being presented as a successful validation.

Keep real-export tests when changing visual behavior. `tests` without a scope
and `all` retain every test, including rendering; `all` rejects selection flags.
Scope also works for `apps`, but only selects entries from its explicit registry.
For documentation-only edits, run `syntax` and `links`; for shared logic or
dependency changes, use wider regression coverage and the complete CI gate.

Test/app child processes default to one numeric thread per OpenBLAS, MKL,
OpenMP, NumExpr and Numba pool, with the Agg backend and Streamlit telemetry off.
Use `--threads 2` explicitly to request two. These settings are applied before
child imports without changing the parent shell; they are not a total CPU/RAM
cap. Do not add process-level parallelism on top without measuring resource use.
Avoid running installation, training and full visual exports concurrently.

### Daily Deep Learning checks

Keep standalone use and repository validation separate. Days 53/54 retain
minimal `requirements.txt` lists for copying those educational labs outside
the repository; these are runtime conveniences, not frozen environments or
alternate dependency bounds. For repository tests, use the root `pyproject.toml`
and `dev` extra, plus `deep-learning` for PyTorch tests. Day 61's requirements
file is a root-install shortcut, not a standalone package. No new shared
framework is needed to make these independent studies uniform.

After changing numerical logic, run its analytical file, then syntax/links.
Use the repository-relative path of the linked analytical file as `--scope`:

| Day | Analytical checks for routine iteration |
|---:|---|
| 53 | [test_perceptron_mlps.py](../04-deep-learning/53-perceptron-mlps/tests/test_perceptron_mlps.py) |
| 54 | [test_backpropagation.py](../04-deep-learning/54-backpropagation/tests/test_backpropagation.py) |
| 55 | [test_activation_functions.py](../04-deep-learning/55-activation-functions/tests/test_activation_functions.py) |
| 56 | [test_optimizers.py](../04-deep-learning/56-optimizers/tests/test_optimizers.py) |
| 57 | [test_regularization.py](../04-deep-learning/57-regularization/tests/test_regularization.py) |
| 58 | [test_initialization.py](../04-deep-learning/58-weight-initialization/tests/test_initialization.py) |
| 59 | [test_cnns.py](../04-deep-learning/59-cnns/tests/test_cnns.py) |
| 60 | [test_recurrent.py](../04-deep-learning/60-rnn-lstm-gru/tests/test_recurrent.py) |
| 61 | [test_autoencoders.py](../04-deep-learning/61-autoencoders/tests/test_autoencoders.py) |
| 62 | [test_training_loop.py](../04-deep-learning/62-pytorch-training-loop/tests/test_training_loop.py) |

For example:

```bash
python scripts/validate_repo.py tests --scope 04-deep-learning/54-backpropagation/tests/test_backpropagation.py
python scripts/validate_repo.py tests --scope 04-deep-learning/62-pytorch-training-loop/tests/test_training_loop.py
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

To include a topic's non-rendering visual invariants, use an explicit partial
selection such as `tests --scope 04-deep-learning/54-backpropagation --exclude-rendering`.
Run the topic without that exclusion when exports change, and retain the full
CI gate. Tests within visual files can still fit models, draw canvases or
exercise widgets even when marked export tests are excluded.

In the November 19 local review at `7153bd4`, the 20 Deep Learning test files
passed 696 cases. The serial syntax/link/test/diff commands took about 800 s
on that Windows CPU environment. Visual test files for Days 54, 55 and 57 took
approximately 107, 120 and 107 s respectively, including their numerical and
integration work. These are dated execution durations, not a CI prediction or
equal-coverage speed benchmark. Subsequent focused checks must report their
own changed scope rather than relabeling this baseline as a new full run.

### Daily NLP, Transformers and LLMs checks

For Days 63–77, use an analytical test file for a routine numerical edit rather
than exporting an entire topic gallery. To run the complete analytical set,
install `.[dev,deep-learning,nlp]`; individual topics may need fewer extras.
Day 72's analytical tests require the prepared real-encoding resources described
above. WordNet is required by Day 63's visual morphology, not its analytical
file. Do not download or install anything during a test just to hide a missing
prerequisite.

Use the repository-relative path of the linked file as `--scope`. Each selected
file still runs in its own process:

| Day | Analytical checks for routine iteration |
|---:|---|
| 63 | [test_classical_nlp.py](../05-transformers-llms/63-classical-nlp/tests/test_classical_nlp.py) |
| 64 | [test_tfidf.py](../05-transformers-llms/64-bow-tfidf-text-similarity/tests/test_tfidf.py) |
| 65 | [test_embeddings.py](../05-transformers-llms/65-static-embeddings/tests/test_embeddings.py) |
| 66 | [test_attention.py](../05-transformers-llms/66-attention-mechanism/tests/test_attention.py) |
| 67 | [test_transformer_architecture.py](../05-transformers-llms/67-transformer-architecture-i/tests/test_transformer_architecture.py) |
| 68 | [test_multi_head_attention.py](../05-transformers-llms/68-transformer-architecture-ii/tests/test_multi_head_attention.py) |
| 69 | [test_positional_encoding.py](../05-transformers-llms/69-positional-encoding/tests/test_positional_encoding.py) |
| 70 | [test_transformer_components.py](../05-transformers-llms/70-transformer-ffn-residual-norm/tests/test_transformer_components.py) |
| 71 | [test_architectures.py](../05-transformers-llms/71-encoder-decoder-models/tests/test_architectures.py) |
| 72 | [test_tokenization.py](../05-transformers-llms/72-tokenization/tests/test_tokenization.py) |
| 73 | [test_pretraining.py](../05-transformers-llms/73-llm-pretraining/tests/test_pretraining.py) |
| 74 | [test_alignment.py](../05-transformers-llms/74-fine-tuning-alignment/tests/test_alignment.py) |
| 75 | [test_decoding.py](../05-transformers-llms/75-llm-inference-decoding/tests/test_decoding.py) |
| 76 | [test_prompt_evaluation.py](../05-transformers-llms/76-prompt-engineering/tests/test_prompt_evaluation.py) |
| 77 | [test_structured_outputs.py](../05-transformers-llms/77-structured-outputs/tests/test_structured_outputs.py) |

For example, from the repository root:

```powershell
python scripts/validate_repo.py tests --scope 05-transformers-llms/63-classical-nlp/tests/test_classical_nlp.py
python scripts/validate_repo.py tests --scope 05-transformers-llms/75-llm-inference-decoding/tests/test_decoding.py
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

To prepare a predictable ignored cache location in PowerShell, set it **before**
running the resource-preparation command or tests:

```powershell
$env:TIKTOKEN_CACHE_DIR = "$PWD/.local/tiktoken"
$env:NLTK_DATA = "$PWD/.local/nltk_data"
```

Changing the cache path does not populate it. Prepare resources explicitly
while online using the commands above; subsequent offline checks must use that
same populated location. These variables select data directories, not a Python
interpreter; keep the intended isolated environment active. Other shells should
set the equivalent environment variables using their own syntax.

Choose additional checks according to the change:

- Numerical visual logic: run the topic's visual-core file too. Such tests may
  fit small CPU models; they are not guaranteed cheap because no GIF is saved.
- App behavior: run the topic's AppTest file. Days 63, 64, 72 and 75 have direct
  topic tests; the global `apps` registry does not automatically discover every
  new `app.py` or `interactive_demo.py`. AppTest is not browser validation.
- Export or presentation behavior: include the relevant rendering/export file,
  preferably before requesting a full gallery. A directory scope includes all
  its test files, including exports. `--exclude-rendering` is a partial selection,
  not a no-compute mode.
- Documentation only: syntax, links and diff review; exercise a changed command
  proportionately rather than repeating historical training protocols.

Day 76's [visual guide](../05-transformers-llms/76-prompt-engineering/VISUAL_LAB.md)
separates simulation, offline replay and opt-in provider collection. Its tests
use fixtures/fakes, not paid API requests. Do not enable real-provider mode to
complete the repository test workflow.

In the November 26 local review at `bf6edf3`, 1,170 module cases passed across
48 isolated files: 605 analytical and 565 visual/app/export cases. The serial
test commands took about 766 s including two AppTest-file retries after fixing
the private offline harness's Windows-loopback restriction. The Day 70 export
file took about 120 s and Day 77's about 77 s. These are dated observations with
different coverage, not speed benchmarks or CI predictions. The full curriculum
numerical suite was not repeated in that review. Keep complete tests and app
smokes in CI; scoped daily checks do not replace that gate.

### Daily embeddings, semantic search and RAG checks

For Days 78–88, select an analytical file for routine iteration. The table lists
resources required by that file, not by every visual/app/export test in its topic.
Use the root `dev` extra in every case; base means the root runtime dependencies.
Prepare model snapshots explicitly while online using the commands above, then
run tests offline with the same populated cache. Do not download during tests.

| Day | Analytical file (`--scope` uses its repository-relative path) | Additional requirement |
|---:|---|---|
| 78 | [test_embeddings.py](../06-rag-semantic-search/78-modern-embeddings/tests/test_embeddings.py) | `embeddings` extra and pinned MiniLM snapshot |
| 79 | [test_retrieval.py](../06-rag-semantic-search/79-vector-databases/tests/test_retrieval.py) | `vector-search` extra (real CPU FAISS) |
| 80 | [test_ann.py](../06-rag-semantic-search/80-approximate-nearest-neighbors/tests/test_ann.py) | `vector-search` extra (real CPU FAISS) |
| 81 | [test_rag_architecture.py](../06-rag-semantic-search/81-rag-architecture/tests/test_rag_architecture.py) | Base runtime |
| 82 | [test_chunking.py](../06-rag-semantic-search/82-rag-chunking-strategies/tests/test_chunking.py) | Base runtime |
| 83 | [test_retrieval.py](../06-rag-semantic-search/83-retrieval-strategies/tests/test_retrieval.py) | `embeddings` extra and pinned MiniLM snapshot |
| 84 | [test_reranking.py](../06-rag-semantic-search/84-reranking/tests/test_reranking.py) | `embeddings` extra and pinned cross-encoder snapshot |
| 85 | [test_grounding.py](../06-rag-semantic-search/85-grounding-and-citations/tests/test_grounding.py) | Base runtime |
| 86 | [test_evaluation.py](../06-rag-semantic-search/86-rag-evaluation/tests/test_evaluation.py) | Base runtime; no Node for this file |
| 87 | [test_orchestration.py](../06-rag-semantic-search/87-rag-chain-vs-rag-agent/tests/test_orchestration.py) | Base runtime |
| 88 | [test_production.py](../06-rag-semantic-search/88-rag-in-production/tests/test_production.py) | Standard library at runtime; pytest for tests |

For example, run one file, then general checks:

```powershell
python scripts/validate_repo.py tests --scope 06-rag-semantic-search/80-approximate-nearest-neighbors/tests/test_ann.py
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

Changing shared numerical logic also requires its affected visual-core tests.
A directory scope includes all its tests: exports, AppTest interactions and
neural integration where present. Day 84's full scope needs both pinned models;
Day 86's full scope needs Node. `--exclude-rendering` neither removes all neural
inference nor guarantees no widget execution or temporary artifact creation.
Keep complete export/parity checks when changing those behaviors. Do not relabel
a focused run as complete module validation or repeat historical timing runs
just to check Markdown. The runner's existing serial/thread limits still apply.

### Daily agents checks

For Days 89–100, choose the analytical file(s) below for routine logic changes.
Every row needs the root `dev` extra; base means the root runtime dependencies.
The `agents` extra supplies Pydantic, HTTPX and OpenTelemetry, but not Node.js.
Do not install or download resources automatically during tests.

| Day | Analytical file(s); use the repository-relative path as `--scope` | Runtime beyond the standard library |
|---:|---|---|
| 89 | [test_execution.py](../07-agents/89-ai-agent-fundamentals/tests/test_execution.py) | None |
| 90 | [test_tool_calling.py](../07-agents/90-tool-calling/tests/test_tool_calling.py) | `agents` extra: strict Pydantic and HTTPX MockTransport |
| 91 | [test_react.py](../07-agents/91-react-pattern/tests/test_react.py) | None |
| 92 | [test_planning.py](../07-agents/92-planning-agents/tests/test_planning.py) | None |
| 93 | [test_reflection.py](../07-agents/93-reflection/tests/test_reflection.py) | None |
| 94 | [test_memory.py](../07-agents/94-agent-memory/tests/test_memory.py) | Base NumPy and scikit-learn |
| 95 | [test_orchestration.py](../07-agents/95-multi-agent-systems/tests/test_orchestration.py), [test_voting.py](../07-agents/95-multi-agent-systems/tests/test_voting.py) | Base NumPy for voting; supervisor is standard-library-only |
| 96 | [test_approval_workflow.py](../07-agents/96-human-in-the-loop/tests/test_approval_workflow.py) | None |
| 97 | [test_gateway.py](../07-agents/97-agents-safety/tests/test_gateway.py), [test_security_metrics.py](../07-agents/97-agents-safety/tests/test_security_metrics.py) | None |
| 98 | [test_observability.py](../07-agents/98-agent-observability/tests/test_observability.py) | None; no SDK or Node for this file |
| 99 | [test_conversational_agent.py](../07-agents/99-conversational-agent/tests/test_conversational_agent.py), [test_decision_policy.py](../07-agents/99-conversational-agent/tests/test_decision_policy.py) | Base scikit-learn for the integrated application |
| 100 | [test_inventory_agent.py](../07-agents/100-agent-project/tests/test_inventory_agent.py) | None |

For example, from the repository root:

```powershell
python scripts/validate_repo.py tests --scope 07-agents/99-conversational-agent/tests/test_conversational_agent.py
python scripts/validate_repo.py tests --scope 07-agents/99-conversational-agent/tests/test_decision_policy.py
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

Choose additional checks by the changed behavior:

- Visual model logic: run the affected simulator/model file too. Names alone
  do not identify analytical scope: some visual tests are called `test_simulation`
  or `test_memory_engine` rather than `test_visual_*`.
- UI state: run the topic AppTest. Days 92, 94 and 100 exercise their apps in
  `test_visual_exports.py`, `test_visual_lab.py` and `test_lab_exports.py`, respectively.
  These are headless checks, not browser rendering or media playback.
- Exports: include the relevant rendering tests. A whole-directory scope includes
  GIF/PNG/HTML generation, SQLite fixtures and AppTests where present; they use
  temporary destinations, not curated assets. `--exclude-rendering` leaves
  unmarked plots, integration, imports and UI work eligible.
- Full Day 98: install `.[dev,agents]` explicitly beforehand and provide Node.
  The SDK test creates real local spans with in-memory export; it never starts
  an external collector. Full Day 99 also requires Node for client parity.

The existing complete CI gate and skip policy are unchanged. A scoped daily
check does not replace full-topic, repository-wide or remote CI evidence.

The December 7, 2026 read-only review at `cc08a3a` passed 1,379 cases across all
42 Module 7 test files, including three AppTests, local SDK integration and
temporary exports; there were no skips or warnings in the inspected logs.
Serial test commands totaled 712.55 s on that Windows/Python 3.11.14 environment.
The Day 92 export/AppTest file took 170.27 s, Day 90 exports 96.14 s and Day 91
exports 95.69 s. Those are dated, different-coverage durations, not benchmark
speedups or predictions for CI. Documentation edits after that review do not
constitute a new full test run. Keep the current isolated process/thread limits.

## Daily MLOps checks

Day 101's [MLOps overview](../08-mlops-llmops/101-mlops-overview/) requires
`.[dev,mlops]` for real local MLflow/SQLite registry integration. Tests create
temporary databases and artifacts; they require MLflow directly and do not
skip when it is absent. No tracking server, cloud credentials or LLM is used.

```powershell
python scripts/validate_repo.py tests --scope 08-mlops-llmops/101-mlops-overview
python scripts/validate_repo.py syntax
python scripts/validate_repo.py links
```

This checks policy boundaries, synthetic split integrity, train-fitted
preprocessing, conditional registration, pinned-version inference and
mean-shift calculations. It does not establish deployment, production drift
detection, rollback or author approval. CI installs the `mlops` extra as part
of its complete dependency contract; focused local checks are separate from
a completed remote CI run.

Day 105's [inference API](../08-mlops-llmops/105-api-for-ml-ai-systems/)
uses the same `.[dev,mlops]` extra for FastAPI, Pydantic, Uvicorn and HTTPX.
Run its tests with `python scripts/validate_repo.py tests --scope 08-mlops-llmops/105-api-for-ml-ai-systems`.
The tests send in-process ASGI requests and require no service listener.
The topic README shows the separate Uvicorn loopback example.

## What the runner establishes

| Check | Contract | Boundary |
|---|---|---|
| `syntax` | AST-parses public Python source without compiling bytecode | Does not execute imports or algorithms |
| `links` | Checks local paths against tracked and non-ignored Git candidates | Does not check remote URLs, heading existence or rendered layout; checks HTML attributes inside Markdown, not standalone HTML |
| `tests` | Discovers public `test_*.py` and runs each file in a separate Python process | Passing assertions cover their stated cases, not every topic claim; inspect skips/warnings |
| `apps` | Runs the explicitly registered Streamlit entries through headless AppTest | Initial app smoke, not every interaction or browser appearance |

The [runner](../scripts/validate_repo.py) obtains publication candidates using
`git ls-files --cached --others --exclude-standard`. A local file does not
become a valid documentation target just because it exists under ignored outputs.

The plain `python -m pytest` default targets Foundations as configured in
`pyproject.toml`; it is **not the repository-wide command**. Repeated names such
as `example.py` and `from_scratch.py` can collide if all topic tests are imported
in one process. Use the isolated runner for the complete curriculum. Its own
[contract tests](../scripts/tests/test_validate_repo.py) protect that behavior.

Topic tests also cover selected app branches, including the Day 18 and Day 35
labs; this is separate from the registered `apps` smoke list. Neither mechanism
launches a server. Full visual exports, notebook execution, screenshot review,
Linux clean-install CI and scientific interpretation require separate evidence.

## Publication gate

Record the exact commands, environment, failures/skips and scope actually run.
Do not describe focused checks as the full suite. Do not infer author approval
from test success or represent synthetic measurements as production results.
See [methodology](methodology.md) and the [ML module](../01-classical-machine-learning/).

## Stable reference check — October 8, 2026

The AI assistant ran the four commands above on the review working tree on
Windows x64, using an isolated Python 3.11.14 environment with all four extras.
This includes the new tests from the review, not just the earlier committed
revision. Dependency compatibility and optional-library import checks passed.

- Syntax: 231 public Python files parsed.
- Local links: 659 targets checked across 162 Markdown files.
- Tests: 999 passed, plus 133 subtests, across all 61 discovered isolated files;
  no skips or failures. Three SHAP/Matplotlib pending-deprecation warnings.
- Apps: all six registered headless AppTest smoke checks passed. Bare-mode
  ScriptRunContext warnings were emitted; no app exceptions were found.

Key versions: NumPy 2.4.6, pandas 3.0.6, SciPy 1.17.1, scikit-learn 1.9.1,
Matplotlib 3.11.2, pytest 9.1.1, Streamlit 1.65.0, SHAP 0.50.0,
imbalanced-learn 0.14.2, XGBoost 3.2.0, LightGBM 4.7.0 and CatBoost 1.2.10.
This is a dated compatibility reference, not a dependency lock or replacement
for the environments recorded with historical experiments.

Tracked-file hashes remained unchanged throughout the run; the author's
original environment configuration and installed-package metadata were also
unchanged. Complete logs and the 66-package environment manifest are retained
as ignored local review records, not public assets. No historical tables or
tracked previews were regenerated. This run does not establish Linux CI,
notebook execution, browser/GitHub rendering, production readiness or personal
review of scientific interpretations.

## Browser review — November 13, 2026

The AI assistant checked existing local exports for Days 49/52 and the running
Streamlit apps for Days 44/46/47/51 using cached Playwright CLI 0.1.24 and
Chrome 157.0.8103.51 on Windows. HTTP servers bound only to loopback; external
page HTTP(S) requests were blocked, and Streamlit telemetry was disabled.
No application changes or historical-asset regeneration were needed for this
browser review. Implementation fixes elsewhere in the review have separate tests.

| Surface | Verified scope |
|---|---|
| Day 49 causal explorer | 55 scenarios, including 35 stored Python expectation cases, path/adjustment controls, keyboard operation, animation and real 3D camera interaction |
| Day 52 uplift explorer | 33 checks across nine modules: surface identities, ranking endpoints, fixed policies, overlap regimes, synchronized camera and selected mobile layout |
| Day 44 ranking app | Eight sections; rank swap updates RR@5; desktop and selected mobile rendering |
| Day 46 power app | Eight sections and reset; desktop and selected mobile rendering |
| Day 47 product-metrics app | Nine sections, confirmed-incident hard stop and reset; desktop and selected mobile rendering; no GIF-export button triggered |
| Day 51 DiD app | Seven tabs, keyboard-operated oracle toggle, spillover/anticipation modes and 3D rendering; selected mobile layout |

The completed runs had no JavaScript/console errors or external page requests.
Ten Plotly Canvas2D readback-performance warnings were observed. Headless Chrome
used software WebGL (SwiftShader): this is not a native-GPU performance test,
cross-browser review, GitHub rendering check or full accessibility audit.
Desktop viewport was 1440×1000; selected mobile views used 430×900.
Day 49 mobile was not checked. Scientific interpretations remain a separate review.

Initial harness attempts read an asynchronous metric too early, carried a mobile
viewport into another app and misidentified a native switch's interaction model.
The harness was corrected using rendered DOM and keyboard behavior; failed
attempts and completed-run logs are preserved separately as ignored local records.
Browser checks do not replace the canonical automated suite or Linux CI.

## Full reference check — November 14, 2026

The AI assistant ran `python scripts/validate_repo.py all` on the review working
tree on Windows x64 in a separate stable Python 3.11.14 environment. The six
optional extras used on that date were installed together. Dependency
compatibility and imports of imbalanced-learn, SHAP, XGBoost, LightGBM,
CatBoost, UMAP, statsmodels and NetworkX passed before the suite.

- Syntax: 355 public Python files parsed.
- Local links: 1,195 targets checked across 238 Markdown files.
- Tests: 2,214 passed, plus 133 subtests, in 103 isolated files; no failures or skips.
- Apps: all six registered headless AppTest smoke checks passed.

The tests emitted three SHAP/Matplotlib pending-deprecation warnings. The app
smokes emitted six bare-mode ScriptRunContext warnings and no app exceptions.
The canonical command took 960 seconds locally; this is validation duration,
not an application-performance benchmark.

Key versions: NumPy 2.4.6, pandas 3.1.1, SciPy 1.17.1, scikit-learn 1.9.1,
Matplotlib 3.11.2, pytest 9.2.0, Streamlit 1.67.0, Plotly 6.9.0,
imbalanced-learn 0.14.2, SHAP 0.50.0, XGBoost 3.2.0, LightGBM 4.7.0,
CatBoost 1.2.10, UMAP 0.5.12, statsmodels 0.15.0 and NetworkX 3.6.1.
The complete 72-distribution manifest and logs remain ignored local review records.

Tracked-file hashes were unchanged during validation. No historical tables,
notebooks or tracked previews were regenerated, and existing environments were
not modified. This dated compatibility reference is not a lockfile or a rerun
of historical experiments. Linux CI for the published revision is separate
evidence; this local run does not establish notebook execution, cross-browser
compatibility, production readiness or personal author approval.
