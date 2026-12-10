# Feature Stores

Module 8 — MLOps and LLMOps · Day 102

[Module index](../README.md) · [Roadmap](../../ROADMAP.md)

## Which feature could the model have used?

An offline feature store keeps the history needed to build training datasets
and support batch scoring. An online store serves the latest published values
by entity for request-time inference. A shared, versioned feature definition
lets multiple models reuse the same inputs and gives both paths a contract for
timestamps, types and missing values.

The example uses **synthetic** customer transaction-count snapshots. It compares
a point-in-time lookup with two deliberately faulty joins. A record can have a
valid event time and still be unavailable at prediction time. Even after it
becomes available in history, the online snapshot can serve a previous record
until the next materialization.

## Run from the repository root

The example uses only the Python 3.11+ standard library. For tests, install the
repository's `dev` extra if needed. [Dependency configuration](../../pyproject.toml)

```sh
python 08-mlops-llmops/102-feature-stores/example.py
python -m pip install -e ".[dev]"
python scripts/validate_repo.py tests --scope 08-mlops-llmops/102-feature-stores
```

- The executable compares three historical join policies and two online refresh cutoffs. [example.py](example.py)
- The in-memory implementation defines event-time ordering, availability, and expiration for one feature. [from_scratch.py](from_scratch.py)
- The tests exercise cutoffs, revisions, invalid input, snapshot parity and stale reads. [test_feature_store.py](tests/test_feature_store.py)
- The notes cover the feature contract, design trade-offs and dated local observations. [notes.md](notes.md)

## Interactive visual lab

The visual companion simulates UTC transaction history, delayed feature
availability, materialization jobs, feature parity and TTL. It also fits two
logistic regressions and evaluates four feature paths on the same chronological
holdout. Rotate the freshness surface, explore the ten dashboard sections, or
open the self-contained interactive HTML exports locally. The generated gallery
and preview candidates remain in ignored output directories.

From this topic directory, use the repository dependency configuration and run
the generator or dashboard.

```sh
python -m pip install -e "../..[dev]"
python -m visual_lab.run --all --seed 42
python -m streamlit run visual_lab/dashboard.py
```

- Parameters, controls, simulated clocks and export names. [Visual lab guide](VISUAL_LAB.md)
- Actual observations, limitations and preview candidates. [Visual execution record](VISUAL_RESULTS.md)
- Numerical and interface verification. [Simulation tests](tests/test_visual_simulation.py) · [Application and render tests](tests/test_visual_apps.py)

## Takeaways and limits

- A historical row needs both a prediction cutoff and a rule for when each feature revision became usable. Preserve that availability when backfilling data.
- A source update and an online refresh are separate events. A parity comparison needs the same feature definition, cutoff, source state and freshness policy.
- Keep a missing feature distinct from a computed zero. The example returns missing when no eligible record can be served and uses an inclusive four-day maximum event age.

The analytical example uses precomputed counts and in-memory snapshots. The
visual companion computes features and model metrics on a distinct synthetic
fixture. Both are local educational implementations without persistent storage,
distributed writes or production serving benchmarks. **Interpretations and
feature policies require author review.**
