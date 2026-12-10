# Day 103 — Model Registry and Versioning

If a classifier changes, can you recover the previous artifact, identify its
training inputs and explain which evaluation led to its selection? A model
registry gives each artifact a stable version reference and connects it to a
training run. A mutable alias makes a version easy to find. Retain the resolved
version in decision or inference records so they stay interpretable after the
alias moves.

[The MLflow example](example.py) trains two random forests on the same
**synthetic** binary classification dataset. Both versions retain their
hyperparameters, validation metrics, run IDs, data snapshot and split
membership, source files and package versions. Validation F1 selects one
version for holdout evaluation. The script reloads that version by number,
checks its serialized payload against the recorded SHA-256 digest and verifies
its probabilities on the validation rows. It separately repeats training on
the same inputs and compares probabilities. The `candidate` alias records
the local selection.

[The SQLite example](from_scratch.py) registers opaque mock artifacts with
metadata. It moves a `champion` alias to a second version and restores the
original target, preserving the transition history. This example illustrates
registry mechanics without a fitted model. [The tests](tests/test_registry.py)
cover integrity failures, competing alias changes and the real MLflow lineage
round trip.

## Run locally

From the repository root with Python 3.11 or newer:

```sh
python -m pip install -e ".[dev,mlops]"
python 08-mlops-llmops/103-model-registry/example.py
python 08-mlops-llmops/103-model-registry/from_scratch.py
python scripts/validate_repo.py tests --scope 08-mlops-llmops/103-model-registry
```

The SQLite example uses only the standard library. Each script creates a fresh
directory under the topic's ignored `outputs/` and prints its path. To supply
your own path, pass `--output-dir` with a new directory. The MLflow run keeps
`mlflow.db`, `dataset.npz`, local artifacts and `report.json`. The
SQLite example keeps `registry.db` and its alias transition report.
Version numbers are scoped to each local registry. The commands need no cloud
service or credentials.

## Interactive visual lab

The [visual generator](visualize.py) measures seven local model versions and
creates figures, animations and standalone Plotly pages. It uses one fixed
independent validation set for both training snapshots. Explore which model
fits the latency and size limits, inspect prediction differences, and replay
the interval in which the registry alias and serving revision disagree.

![Two model versions share the source code and use different training snapshots.](assets/01_model_lineage.gif)

[Measured 3D promotion preview](assets/03_model_promotion_space.png) ·
[Alias promotion and rollback](assets/04_model_promotion_and_rollback.gif) ·
[Preview provenance](assets/preview_manifest.json)

```sh
python 08-mlops-llmops/103-model-registry/visualize.py --quick
python -m streamlit run 08-mlops-llmops/103-model-registry/app.py
```

Open `index.html` in the gallery directory printed by the generator to
browse the offline exports. Run without `--quick` for the full measurement
configuration. Add `--mlflow` to mirror the run into a separate local
MLflow/SQLite registry using `.[mlops]`.

[Lab guide](VISUAL_LAB.md) · [Dated results](VISUAL_RESULTS.md) · [Visual lab tests](tests/test_visual_lab.py)

## What the evidence covers

- A version identifies a registered release, a digest identifies particular
  bytes, and an alias identifies whichever version it currently points to.
- A model can be recovered from a stored artifact and behave equivalently on a
  fixed input set. Repeated training and cross-environment reproduction require
  their own checks.
- A registry alias records a reference change. A serving rollback requires a
  compatible deployment revision, traffic reconciliation and health checks.

The scripts exercise local storage and one fixed synthetic split. The example
loads cloudpickle artifacts created by the same run. Use trusted artifacts and
compatible runtimes when loading persisted models. **Interpretations and
selection-policy choices await author review.** [Technical notes and execution record](notes.md)
