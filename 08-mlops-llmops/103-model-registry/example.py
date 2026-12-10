"""Register two synthetic classifiers in local MLflow and recover the selected version."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from from_scratch import new_output_dir


MODEL_NAME = "day103_synthetic_classifier"
SEED = 42
DATA_CONFIG = {
    "n_samples": 2000,
    "n_features": 12,
    "n_informative": 8,
    "n_redundant": 2,
    "weights": [0.7, 0.3],
    "random_state": SEED,
}
CANDIDATES = {
    "shallow": {"n_estimators": 40, "max_depth": 3},
    "deeper": {"n_estimators": 100, "max_depth": 8},
}
ATOL = 1e-12


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def synthetic_snapshot() -> dict[str, np.ndarray]:
    X, y = make_classification(**DATA_CONFIG)
    train, held = train_test_split(
        np.arange(len(y)), test_size=0.4, stratify=y, random_state=SEED
    )
    validation, test = train_test_split(
        held, test_size=0.5, stratify=y[held], random_state=SEED
    )
    return {"X": X, "y": y, "train": train, "validation": validation, "test": test}


def source_context() -> dict:
    topic = Path(__file__).resolve().parent
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=topic, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    return {
        "git_head_context": head,
        "file_sha256": {name: file_sha256(topic / name) for name in ("example.py", "from_scratch.py")},
    }


def scores(model: RandomForestClassifier, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {
        "f1": float(f1_score(y, model.predict(X), zero_division=0)),
        "roc_auc": float(roc_auc_score(y, model.predict_proba(X)[:, 1])),
    }


def probability_error(reference: np.ndarray, compared: np.ndarray) -> float:
    np.testing.assert_allclose(compared, reference, rtol=0, atol=ATOL)
    return float(np.max(np.abs(reference - compared)))


def run_experiment(output_dir: Path | None = None) -> dict:
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError('Install the canonical extra from the repository root: python -m pip install -e ".[mlops]"') from exc
    if mlflow.active_run() is not None:
        raise ValueError("run_experiment requires no active MLflow run")

    output = new_output_dir(output_dir, "mlflow")
    tracking_uri = "sqlite:///" + (output / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    experiment_id = client.create_experiment(
        "day103_model_registry", artifact_location=(output / "artifacts").as_uri()
    )

    snapshot = synthetic_snapshot()
    X, y = snapshot["X"], snapshot["y"]
    train, validation, test = (snapshot[split] for split in ("train", "validation", "test"))
    snapshot_path = output / "dataset.npz"
    np.savez(snapshot_path, **snapshot)
    dataset_sha256 = file_sha256(snapshot_path)
    versions = {
        name: version(name)
        for name in ("mlflow", "SQLAlchemy", "scikit-learn", "numpy", "scipy",
                     "joblib", "threadpoolctl", "cloudpickle")
    }
    requirements = [
        f"{name}=={release}" for name, release in versions.items() if name != "SQLAlchemy"
    ]
    lineage = {
        "dataset": {"kind": "synthetic", "generator": "sklearn.datasets.make_classification",
                    "config": DATA_CONFIG, "sha256": dataset_sha256},
        "protocol": {"split": "60/20/20 stratified", "split_seed": SEED, "positive_label": 1,
                     "f1_decision": "estimator predict", "selection": "max validation F1, first in order on ties"},
        "code": source_context(),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": versions},
    }
    candidates = []
    models = {}
    for name, config in CANDIDATES.items():
        model = RandomForestClassifier(**config, random_state=SEED, n_jobs=1)
        model.fit(X[train], y[train])
        metrics = scores(model, X[validation], y[validation])
        with mlflow.start_run(experiment_id=experiment_id, run_name=name) as run:
            run_id = run.info.run_id
            if not candidates:
                mlflow.log_artifact(str(snapshot_path))
                for filename in lineage["code"]["file_sha256"]:
                    mlflow.log_artifact(str(Path(__file__).with_name(filename)), artifact_path="source")
                lineage["dataset"]["uri"] = f"runs:/{run_id}/dataset.npz"
                lineage["code"]["uri"] = f"runs:/{run_id}/source"
            mlflow.log_dict(lineage, "lineage.json")
            mlflow.log_params(model.get_params())
            mlflow.log_metrics({f"validation_{key}": value for key, value in metrics.items()})
            model_info = mlflow.sklearn.log_model(
                model, name="classifier", serialization_format="cloudpickle",
                signature=infer_signature(X[train[:3]], model.predict(X[train[:3]])),
                pip_requirements=requirements,
            )
            bundle = Path(mlflow.artifacts.download_artifacts(artifact_uri=model_info.model_uri))
            model_sha256 = file_sha256(bundle / "model.pkl")
            registered = mlflow.register_model(model_info.model_uri, MODEL_NAME)
            for key, value in {
                "artifact_sha256": model_sha256,
                "dataset_sha256": dataset_sha256,
                "review_status": "author_review_required",
            }.items():
                client.set_model_version_tag(MODEL_NAME, registered.version, key, value)
            candidates.append({
                "name": name, "run_id": run_id, "version": str(registered.version),
                "parameters": model.get_params(), "validation": metrics, "artifact_sha256": model_sha256,
            })
            models[name] = model

    selected = max(candidates, key=lambda candidate: candidate["validation"]["f1"])
    model = models[selected["name"]]
    reference = model.predict_proba(X[validation])
    repeated = clone(model).fit(X[train], y[train])
    retraining_error = probability_error(reference, repeated.predict_proba(X[validation]))

    pinned_uri = f"models:/{MODEL_NAME}/{selected['version']}"
    pinned_bundle = Path(mlflow.artifacts.download_artifacts(artifact_uri=pinned_uri))
    if file_sha256(pinned_bundle / "model.pkl") != selected["artifact_sha256"]:
        raise ValueError("registered model payload differs from the logged artifact")
    recovered = mlflow.sklearn.load_model(str(pinned_bundle))
    recovery_error = probability_error(reference, recovered.predict_proba(X[validation]))
    holdout = scores(recovered, X[test], y[test])
    for key, value in holdout.items():
        client.log_metric(selected["run_id"], f"holdout_{key}", value)
    client.set_registered_model_alias(MODEL_NAME, "candidate", selected["version"])
    resolved = client.get_model_version_by_alias(MODEL_NAME, "candidate")
    if str(resolved.version) != selected["version"]:
        raise RuntimeError("candidate alias did not resolve to the selected version")

    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "hypothesis": "A registered version preserves run lineage and recovers predictions within a fixed tolerance.",
        "lineage": lineage,
        "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "candidates": candidates,
        "selected": selected["name"],
        "candidate_uri": f"models:/{MODEL_NAME}@candidate",
        "pinned_uri": pinned_uri,
        "holdout": holdout,
        "prediction_check": {"partition": "validation", "atol": ATOL,
                             "retraining_max_abs_error": retraining_error,
                             "recovery_max_abs_error": recovery_error},
        "interpretation_candidate": "Run, version and byte identities let us recover and evaluate one pinned model.",
        "interpretation_status": "author_review_required",
        "limitations": "One synthetic split and runtime. No cross-environment or bitwise retraining claim.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Output: {output}")
    print(json.dumps({key: report[key] for key in ("selected", "pinned_uri", "holdout", "prediction_check")}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New directory. Default: topic outputs/")
    run_experiment(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
