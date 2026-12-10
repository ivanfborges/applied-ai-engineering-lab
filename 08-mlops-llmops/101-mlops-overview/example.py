"""Local MLflow lifecycle on synthetic data; no service or deployment."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import uuid

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from from_scratch import auc_gate, finite_number, mean_shift


TOPIC = Path(__file__).resolve().parent
REPO = TOPIC.parent.parent
MODEL_NAME = "day101_synthetic_classifier"
DATA_CONFIG = {"n_samples": 2000, "n_features": 10, "n_informative": 5,
               "n_redundant": 2, "flip_y": 0.01, "class_sep": 1.0}


def fingerprint(*arrays):
    """Hash shape, dtype, order and bytes; representation-specific identity."""
    digest = hashlib.sha256()
    for values in arrays:
        array = np.ascontiguousarray(values)
        if array.dtype.hasobject or not np.issubdtype(array.dtype, np.number):
            raise ValueError("fingerprint requires numeric arrays")
        if not np.isfinite(array).all():
            raise ValueError("fingerprint requires finite values")
        header = json.dumps([array.shape, array.dtype.str]).encode("utf-8")
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(array.tobytes())
    return digest.hexdigest()


def synthetic_splits(seed):
    X, y = make_classification(**DATA_CONFIG, random_state=seed)
    ids = np.arange(len(y))
    train, held = train_test_split(ids, test_size=0.4, stratify=y, random_state=seed)
    validation, test = train_test_split(held, test_size=0.5, stratify=y[held], random_state=seed)
    return X, y, {"train": train, "validation": validation, "test": test}


def source_identity():
    """Public code hashes identify uncommitted implementation as well as HEAD."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=REPO, text=True
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unavailable", None
    return {"git_head": commit, "worktree_dirty": dirty,
            "sha256": {name: hashlib.sha256((TOPIC / name).read_bytes()).hexdigest()
                       for name in ("example.py", "from_scratch.py")}}


def run_lifecycle(output_dir=None, *, seed=42, minimum_auc=0.8):
    """Select once on validation; evaluate only that candidate on the test split."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    minimum_auc = finite_number(minimum_auc, "minimum_auc", upper=1.0)
    # Explicit local stores override any ambient remote tracking configuration.
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    try:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError('Install the canonical extra from the repository root: pip install -e ".[dev,mlops]"') from exc
    if mlflow.active_run() is not None:
        raise ValueError("run_lifecycle requires no active MLflow run")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (Path(output_dir) if output_dir is not None else
              TOPIC / "outputs" / f"{stamp}-{uuid.uuid4().hex[:8]}").resolve()
    # Refuse to overwrite a dated run, including a partially completed one.
    output.mkdir(parents=True, exist_ok=False)
    tracking_uri = "sqlite:///" + (output / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    experiment_id = client.create_experiment("day101_mlops_overview",
                                              artifact_location=(output / "artifacts").as_uri())
    X, y, splits = synthetic_splits(seed)
    train, validation, test = (splits[k] for k in ("train", "validation", "test"))
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "packages": {d.metadata["Name"]: d.version
                                for d in importlib.metadata.distributions()}}
    lineage = {"source": "sklearn.make_classification; synthetic, no external dataset",
               "dataset_config": {**DATA_CONFIG, "random_state": seed},
               "dataset_sha256": fingerprint(X, y),
               "split_ids": {k: v.tolist() for k, v in splits.items()},
               "split_sha256": {k: fingerprint(X[v], y[v], v) for k, v in splits.items()},
               "code": source_identity(), "environment": environment}
    candidates = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000,
                                                                       random_state=seed)),
        "forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed,
                                           n_jobs=1),
    }
    results = []
    for name, model in candidates.items():
        with mlflow.start_run(experiment_id=experiment_id, run_name=name) as run:
            model.fit(X[train], y[train])
            probabilities = model.predict_proba(X[validation])[:, 1]
            metrics = {"validation_auc": float(roc_auc_score(y[validation], probabilities)),
                       "validation_f1": float(f1_score(y[validation], model.predict(X[validation])))}
            mlflow.log_params({"seed": seed, "minimum_test_auc": minimum_auc,
                               "train_rows": len(train), "validation_rows": len(validation),
                               "test_rows": len(test)})
            mlflow.log_params({f"model.{k}": v for k, v in model.get_params(deep=True).items()})
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"data_kind": "synthetic", "dataset_sha256": lineage["dataset_sha256"],
                             "interpretation_status": "author_review_required"})
            mlflow.log_dict(lineage, "lineage.json")
            # Explicit requirements avoid automatic dependency-inference subprocesses.
            requirements = [f"{p}=={importlib.metadata.version(p)}"
                            for p in ("scikit-learn", "numpy", "scipy", "cloudpickle")]
            info = mlflow.sklearn.log_model(
                model, name="classifier", input_example=X[train[:3]],
                signature=infer_signature(X[train[:3]], model.predict(X[train[:3]])),
                pip_requirements=requirements, serialization_format="cloudpickle",
            )
            results.append({"name": name, "run_id": run.info.run_id,
                            "model_uri": info.model_uri, **metrics})
    # Stable tie break follows the declared candidate order; never consult test scores here.
    selected = max(results, key=lambda row: row["validation_auc"])
    model = candidates[selected["name"]]
    test_auc = float(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))
    gate = auc_gate(test_auc, minimum_auc)
    registry = None
    with mlflow.start_run(run_id=selected["run_id"]):
        mlflow.log_metric("test_auc", test_auc)
        mlflow.log_dict(gate, "quality_gate.json")
        mlflow.set_tag("quality_gate", "passed" if gate["eligible"] else "rejected")
        if gate["eligible"]:
            version = mlflow.register_model(selected["model_uri"], MODEL_NAME)
            client.set_model_version_tag(MODEL_NAME, version.version, "review_status", "author_review_required")
            client.set_registered_model_alias(MODEL_NAME, "challenger", version.version)
            # Resolve once and pin the actual loaded version, rather than a mutable alias.
            resolved = client.get_model_version_by_alias(MODEL_NAME, "challenger")
            pinned_uri = f"models:/{MODEL_NAME}/{resolved.version}"
            loaded = mlflow.sklearn.load_model(pinned_uri)
            np.testing.assert_allclose(loaded.predict_proba(X[test[:5]]),
                                       model.predict_proba(X[test[:5]]), rtol=1e-12, atol=1e-12)
            registry = {"name": MODEL_NAME, "alias": "challenger", "version": resolved.version,
                        "pinned_uri": pinned_uri, "roundtrip_predictions_equal": True,
                        "local_predictions": loaded.predict(X[test[:5]]).tolist()}
        # A paired perturbation is a diagnostic, not an independent production sample.
        current = X[validation].copy()
        shifted = current.copy()
        shifted[:, 0] += 1.5 * X[train, 0].std(ddof=0)
        monitoring = {"baseline": mean_shift(X[train], current),
                      "shifted": mean_shift(X[train], shifted),
                      "shift": "add 1.5 training SD to validation feature 0; labels not evaluated"}
        mlflow.log_dict(monitoring, "monitoring.json")
    report = {"executed_at_utc": datetime.now(timezone.utc).isoformat(),
              "hypothesis": "A fixed quality gate controls registration; a mean shift can trigger a monitoring rule.",
              "configuration": {"seed": seed, "minimum_auc": minimum_auc, "split": "60/20/20 stratified"},
              "lineage": lineage, "candidates": results, "selected": selected["name"],
              "gate": gate, "registry": registry, "monitoring": monitoring,
              "interpretation_candidate": "Registration eligibility and a feature alert answer different questions.",
              "interpretation_status": "author_review_required",
              "limitations": "Single synthetic seed; no service, measured latency/cost, production labels or deployment.",
              "tracking_uri": tracking_uri}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"output_dir": str(output), "selected": selected["name"],
                      "gate": gate, "registry": registry,
                      "monitoring": monitoring, "interpretation_status": "author_review_required"}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="New, nonexistent directory; default: dated topic outputs/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-auc", type=float, default=0.8)
    args = parser.parse_args()
    run_lifecycle(args.output_dir, seed=args.seed, minimum_auc=args.minimum_auc)


if __name__ == "__main__":
    main()
