"""Measured synthetic models, local registrations and validated run reuse."""

import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import sqlite3
from tempfile import mkdtemp
from time import perf_counter

import joblib
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from example import file_sha256, source_context
from from_scratch import IntegrityError, LocalRegistry
from registry_lifecycle import deployment_events, rag_releases, simulate_telemetry


TOPIC = Path(__file__).resolve().parent
RUN_ROOT = TOPIC / "outputs" / "visual"
MODEL_NAME = "day103_visual_classifier"
BASE_TREES = 48
BASE_DEPTH = 6
ATOL = 1e-12
OPTIMIZED_PACKAGES = ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def content_sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def verify_payload(payload, expected):
    actual = content_sha256(payload)
    if actual != expected:
        raise IntegrityError("artifact digest mismatch")
    return actual


def integrity_demo(payload):
    expected = content_sha256(payload)
    verify_payload(payload, expected)
    offset = len(payload) // 2
    modified = bytearray(payload)
    modified[offset] ^= 1
    observed = content_sha256(modified)
    try:
        verify_payload(modified, expected)
    except IntegrityError:
        rejected = True
    else:
        raise RuntimeError("one-byte change escaped verification")
    return {
        "expected": expected, "observed": observed, "offset": offset,
        "original_byte": payload[offset], "changed_byte": modified[offset],
        "hamming_bits": (int(expected, 16) ^ int(observed, 16)).bit_count(),
        "original_verified": True, "modified_rejected_before_load": rejected,
    }


def dataset_fixture(seed, n_samples):
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError("seed must leave room for a second sklearn seed")
    X, y = make_classification(
        n_samples=n_samples, n_features=12, n_informative=8, n_redundant=2,
        weights=[0.72, 0.28], flip_y=0.02, random_state=seed,
    )
    pool, held = train_test_split(np.arange(len(y)), test_size=0.4, stratify=y, random_state=seed)
    val, test = train_test_split(held, test_size=0.5, stratify=y[held], random_state=seed)
    rng = np.random.default_rng(seed)
    positive = rng.permutation(pool[y[pool] == 1])
    negative = rng.permutation(pool[y[pool] == 0])
    # Keep sample count fixed and reuse the same within-class ordering across snapshots.
    size = int(0.70 * len(pool))
    baseline_count = round(size * len(positive) / len(pool))
    shifted_count = round(size * 0.12)

    def sample(n_positive):
        if len(negative) < size - n_positive or not 0 < n_positive <= len(positive):
            raise ValueError("the training pool cannot support the two fixed-size snapshots")
        return np.sort(np.concatenate((positive[:n_positive], negative[:size - n_positive])))

    return {"X": X, "y": y, "pool": pool, "validation": val, "test": test,
            "A": sample(baseline_count), "B": sample(shifted_count)}


def binary_scores(y, probabilities, classes):
    return {
        "accuracy": float(accuracy_score(y, classes)),
        "precision": float(precision_score(y, classes, zero_division=0)),
        "recall": float(recall_score(y, classes, zero_division=0)),
        "f1": float(f1_score(y, classes, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
    }


def compare_probabilities(reference, other, reference_classes, other_classes, atol=ATOL):
    arrays = [np.asarray(a) for a in (reference, other, reference_classes, other_classes)]
    if (arrays[0].ndim != 1 or arrays[0].size == 0 or
            any(a.shape != arrays[0].shape or not np.isfinite(a).all() for a in arrays)):
        raise ValueError("comparison requires nonempty, finite, aligned vectors")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    reference, other, reference_classes, other_classes = arrays
    differences = np.abs(reference - other)
    return {
        "max_abs": float(differences.max()),
        "mean_abs": float(differences.mean()),
        "agreement": float(np.mean(reference_classes == other_classes)),
        "allclose": bool(np.allclose(other, reference, atol=atol, rtol=0.0)),
    }


def environment():
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(), "logical_cores": os.cpu_count(),
        "sqlite": sqlite3.sqlite_version,
        "packages": {package: version(package) for package in OPTIMIZED_PACKAGES},
    }


def run_configuration(seed, quick):
    if type(seed) is not int or not 0 <= seed < 2**32 - 1:
        raise ValueError("seed must be an integer in [0, 2**32 - 1)")
    return {
        "seed": seed, "quick": quick, "n_samples": 900 if quick else 2400,
        "warmup": 4 if quick else 10, "repeats": 18 if quick else 60,
        "batch_rows": 32, "atol": ATOL, "environment": environment(),
        "source": {name: file_sha256(TOPIC / name) for name in
                   ("registry_experiments.py", "registry_lifecycle.py", "example.py", "from_scratch.py")},
    }


def forests_and_logistic(seed):
    def forest(depth=BASE_DEPTH, estimators=BASE_TREES, random_state=seed):
        return RandomForestClassifier(max_depth=depth, n_estimators=estimators,
                                      random_state=random_state, n_jobs=1)
    return [
        ("Baseline forest", "A", forest()),
        ("Shallow forest", "A", forest(depth=2)),
        ("Deeper forest", "A", forest(depth=None)),
        ("More trees", "A", forest(estimators=96)),
        ("Different seed", "A", forest(random_state=seed + 1)),
        ("Shifted train prior", "B", forest()),
        ("Scaled logistic", "A", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))),
    ]


def inference_timing(model, batch, warmup, repeats):
    for _ in range(warmup):
        model.predict_proba(batch)
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        model.predict_proba(batch)
        elapsed.append((perf_counter() - start) * 1000)
    return float(np.median(elapsed)), float(np.quantile(elapsed, 0.95))


def model_outputs(model, X):
    return model.predict_proba(X)[:, 1], model.predict(X)


def complexity(model):
    if isinstance(model, RandomForestClassifier):
        return {"tree_nodes": sum(tree.tree_.node_count for tree in model.estimators_),
                "linear_terms": None}
    logistic = model.named_steps["logisticregression"]
    return {"tree_nodes": None, "linear_terms": int(logistic.coef_.size + logistic.intercept_.size)}


def run_key(config):
    return content_sha256(json.dumps(config, sort_keys=True).encode())


def read_run(run, expected_key=None):
    completion = load_json(run / "complete.json")
    if expected_key is not None and completion["key"] != expected_key:
        raise ValueError("configuration changed")
    report = None
    for name, digest in completion["files"].items():
        path = (run / name).resolve()
        if not path.is_relative_to(run.resolve()) or file_sha256(path) != digest:
            raise IntegrityError(f"run file failed verification: {name}")
        if name == "data/report.json":
            report = load_json(path)
    if report is None or run_key(report["configuration"]) != completion["key"]:
        raise IntegrityError("run manifest does not match its report")
    return report


def run_experiments(root=RUN_ROOT, *, seed=42, quick=False, force=False):
    root = root.resolve()
    config = run_configuration(seed, quick)
    key = run_key(config)
    if not force:
        for candidate in sorted(root.glob(f"run-{key[:12]}-*"), reverse=True):
            try:
                return candidate, read_run(candidate, key), True
            except (OSError, ValueError, TypeError, KeyError):
                # Partial and mismatched runs remain available for inspection.
                continue
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(mkdtemp(prefix=f"run-{key[:12]}-{stamp}-", dir=root))
    data = run / "data"
    data.mkdir()
    (run / "models").mkdir()
    registry = LocalRegistry(run / "registry.db")
    fixture = dataset_fixture(seed, config["n_samples"])
    np.savez(data / "splits.npz", **fixture)
    X, y = fixture["X"], fixture["y"]
    validation, test = fixture["validation"], fixture["test"]
    data_versions = {}
    for name in ("A", "B"):
        indices = fixture[name]
        path = data / f"dataset_{name}.npz"
        np.savez(path, indices=indices, X=X[indices], y=y[indices])
        data_versions[name] = {"sha256": file_sha256(path), "rows": len(indices),
                               "positive_fraction": float(np.mean(y[indices]))}

    rows, predictions, models = [], {}, {}
    with threadpool_limits(limits=1):
        for i, (label, dataset, model) in enumerate(forests_and_logistic(seed), start=1):
            train = fixture[dataset]
            started = perf_counter()
            model.fit(X[train], y[train])
            training_s = perf_counter() - started
            prob, classes = model_outputs(model, X[validation])
            predictions[i] = (prob, classes)
            median, p95 = inference_timing(
                model, X[validation[:config["batch_rows"]]], config["warmup"], config["repeats"]
            )
            destination = run / "models" / f"v{i}.joblib"
            joblib.dump(model, destination, compress=0, protocol=5)
            payload = destination.read_bytes()
            row = {
                "version": i, "label": label, "dataset": dataset,
                "dataset_sha256": data_versions[dataset]["sha256"],
                "source_sha256": run_key(config["source"]),
                "run_id": f"{run.name}-v{i}", "algorithm": type(model).__name__,
                "parameters": {k: v for k, v in model.get_params().items()
                               if v is None or isinstance(v, (str, int, float, bool))},
                "seed": getattr(model, "random_state", None), "training_s": training_s,
                **binary_scores(y[validation], prob, classes),
                "median_ms": median, "p95_ms": p95,
                "size_bytes": len(payload), "size_kib": len(payload) / 1024,
                "artifact_sha256": content_sha256(payload), "artifact": destination.relative_to(run).as_posix(),
                "registered_at_utc": datetime.now(timezone.utc).isoformat(),
                "python": config["environment"]["python"], "dependencies": config["environment"]["packages"],
                **complexity(model),
            }
            if registry.register(payload, row) != i:
                raise RuntimeError("unexpected version ID in new local registry")
            rows.append(row)
            models[i] = model

        winner = max(rows, key=lambda r: r["f1"])["version"]
        registry.set_alias("candidate", winner, expected_version=None)
        holdout = binary_scores(y[test], *model_outputs(models[winner], X[test]))
        baseline = rows[0]
        original, _ = registry.load(1)
        verify_payload(original, baseline["artifact_sha256"])
        reloaded = joblib.load(BytesIO(original))
        repeated = forests_and_logistic(seed)[0][2].fit(X[fixture["A"]], y[fixture["A"]])
        repeated_buffer = BytesIO()
        joblib.dump(repeated, repeated_buffer, compress=0, protocol=5)
        # Use stored fits for the three controlled variants and fresh fits for reload/repeat.
        pairs = [
            ("A", "Reload artifact", model_outputs(reloaded, X[validation]), baseline["artifact_sha256"]),
            ("B", "Repeat recipe", model_outputs(repeated, X[validation]),
             content_sha256(repeated_buffer.getvalue())),
            ("C", "Change seed", predictions[5], rows[4]["artifact_sha256"]),
            ("D", "Change training snapshot", predictions[6], rows[5]["artifact_sha256"]),
            ("E", "Change depth", predictions[3], rows[2]["artifact_sha256"]),
        ]
    reference, reference_classes = predictions[1]
    reproducibility = [
        {"scenario": code, "label": label, "probabilities": probs.tolist(),
         "hash_equal": digest == baseline["artifact_sha256"], "artifact_sha256": digest,
         **compare_probabilities(reference, probs, reference_classes, classes, config["atol"]),
         "metrics": binary_scores(y[validation], probs, classes)}
        for code, label, (probs, classes), digest in pairs
    ]
    if not reproducibility[0]["allclose"] or reproducibility[0]["agreement"] != 1.0:
        raise RuntimeError("recovered baseline does not match the stored fit")

    events = deployment_events()
    report = {
        "configuration": config, "run_id": run.name, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_kind": "synthetic binary classification", "code_context": source_context()["git_head_context"],
        "backend": "local educational SQLite registry",
        "datasets": data_versions, "versions": rows, "validation_winner": winner,
        "split_rows": {k: len(fixture[k]) for k in ("pool", "A", "B", "validation", "test")},
        "holdout": holdout, "reference_probabilities": reference.tolist(), "reproducibility": reproducibility,
        "integrity": integrity_demo(original), "lifecycle": events, "telemetry": simulate_telemetry(seed, events),
        "rag": rag_releases(), "review_status": "author_review_required",
    }
    dump_json(data / "report.json", report)
    dump_json(data / "release_manifests.json", report["rag"])
    fields = [field for field, value in rows[0].items() if not isinstance(value, dict)]
    with (data / "experiment_results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    contents = [path for path in run.rglob("*") if path.is_file()]
    dump_json(run / "complete.json", {"key": key, "files": {
        path.relative_to(run).as_posix(): file_sha256(path) for path in sorted(contents)
    }})
    return run, report, False


def mirror_to_mlflow(run, report):
    """Register the exact measured joblib payload in local MLflow's generic registry."""
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    try:
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise RuntimeError('For the MLflow mirror, install python -m pip install -e ".[mlops]"') from exc
    output = Path(mkdtemp(prefix="mlflow-", dir=run))
    uri = "sqlite:///" + (output / "mlflow.db").as_posix()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.create_experiment("Day 103 visual lab", artifact_location=(output / "artifacts").as_uri())
    client.create_registered_model(MODEL_NAME)
    mapping = {}
    for row in report["versions"]:
        model_run = client.create_run(experiment, run_name=row["label"])
        run_id = model_run.info.run_id
        try:
            for key, value in row["parameters"].items():
                client.log_param(run_id, key, value)
            for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
                client.log_metric(run_id, f"validation_{key}", row[key])
            for key in ("training_s", "median_ms", "p95_ms", "size_bytes"):
                client.log_metric(run_id, key, row[key])
            if row["version"] == report["validation_winner"]:
                for key, value in report["holdout"].items():
                    client.log_metric(run_id, f"holdout_{key}", value)
            client.log_artifact(run_id, str(run / row["artifact"]), "bundle")
            client.log_dict(run_id, row, "bundle/lineage.json")
            if row["version"] == 1:
                client.log_artifact(run_id, str(run / "data" / "splits.npz"), "data")
            model_version = client.create_model_version(
                MODEL_NAME, model_run.info.artifact_uri + "/bundle", run_id,
                tags={"artifact_sha256": row["artifact_sha256"], "dataset_sha256": row["dataset_sha256"],
                      "source_sha256": row["source_sha256"], "review_status": "author_review_required"},
            )
            artifact = Path(client.download_artifacts(run_id, f"bundle/v{row['version']}.joblib"))
            if file_sha256(artifact) != row["artifact_sha256"]:
                raise IntegrityError("mirrored artifact differs from measured bytes")
            mapping[str(row["version"])] = {"model_version": str(model_version.version), "run_id": run_id}
        except Exception:
            client.set_terminated(run_id, status="FAILED")
            raise
        client.set_terminated(run_id)
    expected = mapping[str(report["validation_winner"])]["model_version"]
    client.set_registered_model_alias(MODEL_NAME, "candidate", expected)
    resolved = client.get_model_version_by_alias(MODEL_NAME, "candidate")
    if str(resolved.version) != expected:
        raise RuntimeError("MLflow candidate alias did not resolve as expected")
    dump_json(output / "mirror.json", {"model": MODEL_NAME, "versions": mapping, "candidate": expected,
                                       "mlflow_version": version("mlflow")})
    return output
