"""Real, local MLflow experiments and registry actions for the visual lab."""

from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from time import perf_counter
import uuid

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "true"

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from example import fingerprint, source_identity, synthetic_splits
from lab_statistics import predictive_metrics

TOPIC = Path(__file__).resolve().parent


def new_directory(parent=None, prefix="visual"):
    parent = Path(parent) if parent is not None else TOPIC / "outputs"
    name = prefix + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid.uuid4().hex[:6]
    result = parent / name
    result.mkdir(parents=True, exist_ok=False)
    return result.resolve()


def train_experiments(directory, seed=101, quick=False):
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    uri = "sqlite:///" + (directory / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.create_experiment("day101_visual_tracking", artifact_location=(directory / "artifacts").as_uri())
    X, y, splits = synthetic_splits(seed)
    train, validation, test = (splits[k] for k in ("train", "validation", "test"))
    models = []
    for C in (0.1, 1.0):
        models.append((f"LR-C{C}", "Logistic", "C", C,
                       make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, random_state=seed))))
    for depth in (2, 6):
        models.append((f"RF-d{depth}", "Forest", "max_depth", depth,
                       RandomForestClassifier(n_estimators=40 if quick else 100, max_depth=depth, random_state=seed, n_jobs=1)))
    for estimators in (30, 80):
        models.append((f"GB-n{estimators}", "Boosting", "n_estimators", estimators,
                       GradientBoostingClassifier(n_estimators=estimators, max_depth=2, random_state=seed)))
    rows, fitted = [], {}
    repeats = 12 if quick else 50
    for name, family, parameter, value, model in models:
        with mlflow.start_run(experiment_id=experiment, run_name=name) as run:
            started = perf_counter()
            model.fit(X[train], y[train])
            training_seconds = perf_counter() - started
            probabilities = model.predict_proba(X[validation])[:, 1]
            metrics = predictive_metrics(y[validation], probabilities)
            model.predict_proba(X[validation[:1]])
            timings = []
            for _ in range(repeats):
                started = perf_counter()
                model.predict_proba(X[validation[:1]])
                timings.append((perf_counter() - started) * 1000)
            mlflow.log_params({"seed": seed, "parameter": parameter, "value": value, "timing_repeats": repeats,
                               **{f"model.{k}": v for k, v in model.get_params().items()}})
            mlflow.log_metrics({"validation_auc": metrics["auc"], "validation_f1": metrics["f1"],
                                "training_seconds": training_seconds, "local_p95_ms": float(np.percentile(timings, 95))})
            mlflow.set_tags({"dataset_sha256": fingerprint(X, y), "data_kind": "synthetic",
                             "interpretation_status": "author_review_required"})
            requirements = [f"{p}=={importlib.metadata.version(p)}" for p in ("numpy", "scipy", "scikit-learn", "cloudpickle")]
            info = mlflow.sklearn.log_model(model, name="classifier", serialization_format="cloudpickle",
                                           pip_requirements=requirements, input_example=X[train[:2]],
                                           signature=infer_signature(X[train[:2]], model.predict(X[train[:2]])))
            artifact_uri = client.get_logged_model(info.model_id).artifact_location
            # Serialization bytes are measured locally, not estimated infrastructure memory.
            from urllib.parse import unquote, urlparse
            parsed = unquote(urlparse(artifact_uri).path)
            if os.name == "nt" and parsed.startswith("/"):
                parsed = parsed[1:]
            artifact_bytes = sum(p.stat().st_size for p in Path(parsed).rglob("*") if p.is_file())
            p95 = float(np.percentile(timings, 95))
            row = {"name": name, "family": family, "parameter": parameter, "parameter_value": value,
                   "validation_auc": metrics["auc"], "validation_f1": metrics["f1"],
                   "training_seconds": training_seconds, "latency_ms": p95,
                   "local_median_ms": float(np.median(timings)), "timing_samples_ms": timings,
                   "artifact_bytes": artifact_bytes, "run_id": run.info.run_id,
                   "model_uri": info.model_uri, "artifact_uri": artifact_uri,
                   "dataset_sha256": fingerprint(X, y), "seed": seed,
                   "hypothetical_cost": 0.02 + 0.04 * p95 + 0.002 * artifact_bytes / 2**20}
            mlflow.log_dict(row, "visual_measurements.json")
            rows.append(row)
            fitted[name] = model
    selected = max(rows, key=lambda row: row["validation_auc"])
    test_quality = predictive_metrics(y[test], fitted[selected["name"]].predict_proba(X[test])[:, 1])
    client.log_metric(selected["run_id"], "test_auc", test_quality["auc"])
    report = {"rows": rows, "selected": selected["name"], "test_quality": test_quality,
              "tracking_uri": uri, "seed": seed, "quick": quick,
              "executed_at_utc": datetime.now(timezone.utc).isoformat(),
              "hypothesis": "Recorded lineage and validation evidence separate candidate comparison from final test evaluation.",
              "configuration": {"split_counts": {k: len(v) for k, v in splits.items()},
                                "dataset_sha256": fingerprint(X, y), "split_ids": {k: v.tolist() for k, v in splits.items()},
                                "timing": f"single-row predict_proba, warm-up, {repeats} sequential repeats, p95",
                                "cost": "hypothetical units/1000 = .02 + .04*p95_ms + .002*artifact_MiB"},
              "source": source_identity(),
              "visual_source_sha256": {p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
                                      for p in TOPIC.glob("lab_*.py")},
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}},
              "interpretation_candidate": "Feasibility can change with operational assumptions; local timings are workload-specific.",
              "interpretation_status": "author_review_required",
              "limitations": "One synthetic seed, unequal model budgets; noisy local timings, hypothetical costs, no production service."}
    (directory / "tracking.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def latest_tracking():
    candidates = sorted((TOPIC / "outputs").glob("visual-*/tracking/tracking.json"))
    return json.loads(candidates[-1].read_text(encoding="utf-8")) if candidates else None


class RegistryLab:
    """Actual local MLflow versions; approval and serving are educational session state."""

    def __init__(self, report):
        from mlflow.tracking import MlflowClient
        self.client = MlflowClient(tracking_uri=report["tracking_uri"], registry_uri=report["tracking_uri"])
        self.name = "day101_visual_" + uuid.uuid4().hex[:10]
        self.client.create_registered_model(self.name)
        self.versions = {}
        self.serving = None
        self.loaded = None
        self.events = []

    def register(self, row):
        version = self.client.create_model_version(self.name, row["artifact_uri"], run_id=row["run_id"],
                                                   tags={"dataset_sha256": row["dataset_sha256"], "status": "pending"})
        key = str(version.version)
        self.versions[key] = {"version": key, "run_id": row["run_id"], "dataset_sha256": row["dataset_sha256"],
                              "auc": row["validation_auc"], "registered_at_ms": version.creation_timestamp,
                              "source": version.source, "status": "pending"}
        self.events.append(f"Registered v{key}; serving unchanged")
        return key

    def review(self, version, approve=True):
        row = self.versions[version]
        if approve and row["auc"] < 0.8:
            raise ValueError("candidate fails the illustrative minimum validation AUC 0.8")
        if self.serving == version and not approve:
            raise ValueError("roll back serving before rejecting its version")
        row["status"] = "approved (simulated)" if approve else "rejected"
        self.client.set_model_version_tag(self.name, version, "status", row["status"])
        self.events.append(f"v{version}: {row['status']}")

    def alias(self, version, alias="challenger"):
        if self.versions[version]["status"] == "rejected":
            raise ValueError("cannot alias a rejected candidate")
        if alias == "champion" and self.versions[version]["status"] != "approved (simulated)":
            raise ValueError("promotion requires simulated approval")
        self.client.set_registered_model_alias(self.name, alias, version)
        self.events.append(f"{alias} → v{version}; serving unchanged")

    def deploy(self, version):
        import mlflow.sklearn
        if self.versions[version]["status"] != "approved (simulated)":
            raise ValueError("local serving simulation requires approved version")
        exact = self.client.get_model_version(self.name, version)
        self.loaded = mlflow.sklearn.load_model(exact.source)
        self.serving = version
        self.events.append(f"Local model loaded from pinned v{version}; no service deployed")

    def snapshot(self):
        aliases = dict(self.client.get_registered_model(self.name).aliases)
        return [{**row, "aliases": ", ".join(k for k, v in aliases.items() if str(v) == version),
                 "serving": self.serving == version} for version, row in self.versions.items()]
