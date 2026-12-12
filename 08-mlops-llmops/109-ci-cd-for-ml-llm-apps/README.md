# Day 109 — CI/CD for ML and LLM Apps

Can a candidate pass integration and smoke checks and still be blocked from
promotion? This study runs a local release check for a synthetic document QA
application. It combines functional checks with explicit quality, regression
and critical-abstention gates. A separate paired bootstrap shows how
uncertainty can change a decision based on the observed quality difference.

## Run the study

From the repository root with Python 3.11 or newer. The examples use only the
standard library. Install the `dev` extra to run the tests.

```bash
python 08-mlops-llmops/109-ci-cd-for-ml-llm-apps/example.py --candidate healthy
python 08-mlops-llmops/109-ci-cd-for-ml-llm-apps/example.py --candidate regressed
python 08-mlops-llmops/109-ci-cd-for-ml-llm-apps/from_scratch.py
```

```bash
python -m pip install -e ".[dev]"
python scripts/validate_repo.py tests --scope 08-mlops-llmops/109-ci-cd-for-ml-llm-apps
```

- The release CLI emits JSON with functional checks, failed case IDs and gate
  decisions. Exit `0` means eligible under the fixture policy and exit `1`
  means blocked. The `regressed` command intentionally exits `1`.
  [Release check](example.py)
- The bootstrap CLI reports the mean paired difference, a one-sided lower
  bound and its gate decision on a separate synthetic fixture. Its exit
  status reflects script execution. Read the JSON `passes` field for the result.
  [Paired bootstrap](from_scratch.py)
- Tests exercise the schema, local component integration, smoke failure,
  non-compensable safety gate, actual CLI exit codes and seeded resampling.
  [Tests](tests/test_pipeline.py)

## What the local run shows

Both candidates passed the functional checks. Against the same 12 cases, the
stable version passed 11, `healthy` passed 12 and `regressed` passed 8. The
regressed candidate returned a schema-valid answer with a citation where the
fixture required abstention. The quality, non-regression and critical gates
blocked it. [Dated run and limitations](notes.md#local-synthetic-runs--2026-12-12)

Each stage answers a different release question. An integration check exercises
a known dependency path. A smoke check probes a small subset of service
behavior. Behavioral evaluation measures a defined case set against an
explicit policy. Staging and a canary would add evidence about the actual
deployed revision and operating conditions. [Release design and trade-offs](notes.md)

The runs use hand-built synthetic data, deterministic responses and
illustrative thresholds. The retrieval and generation steps run in process.
Real models, networked staging, cloud CI and production rollout are outside
the local evidence. **Author review of the interpretations is pending.**

## Interactive visual lab

Follow two synthetic releases through the pipeline, change the quality
thresholds, and compare paired bootstrap evidence with simulated canary
promotion and rollback. The Python generator exports 11 modules to an offline
HTML gallery with animated GIFs, static plots and standalone Plotly controls.
The visual runs have their own configurations and evidence records.
[Run the visual lab](VISUAL_LAB.md) · [Dated visual results](VISUAL_RESULTS.md)
