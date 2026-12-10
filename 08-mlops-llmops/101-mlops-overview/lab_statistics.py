"""Synthetic joint distributions and monitoring statistics for the visual phase."""

import numpy as np
import pandas as pd
from typing import Any
from scipy.special import expit
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SCENARIOS = ("No drift", "Harmless covariate shift", "Harder covariate shift",
             "Concept drift", "Prediction drift", "Training-serving skew")


def vector(values):
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError("samples must be real")
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("samples require at least two finite observations")
    return data


def drift_metrics(reference, current, bins=12, smoothing=0.5):
    """Common reference-defined bins, overflow bins and additive count smoothing.

    JS is divergence in nats, not the square-root distance. A constant reference
    has undefined standardized mean shift: None plus an explicit value-change flag.
    """
    reference, current = vector(reference), vector(current)
    if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 100:
        raise ValueError("bins must be an integer from 2 to 100")
    if not np.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be finite and positive")
    low, high = float(reference.min()), float(reference.max())
    if low == high:
        low, high = low - 0.5, high + 0.5
    inner = np.linspace(low, high, bins + 1)[1:-1]
    edges = np.r_[-np.inf, inner, np.inf]
    a, _ = np.histogram(reference, edges)
    b, _ = np.histogram(current, edges)
    p = (a + smoothing) / (len(reference) + bins * smoothing)
    q = (b + smoothing) / (len(current) + bins * smoothing)
    sd = reference.std(ddof=0)
    return {"mean_shift": float(abs(current.mean() - reference.mean()) / sd) if sd > 0 else None,
            "constant_reference_changed": bool(sd == 0 and np.any(current != reference[0])),
            "psi": float(np.sum((q - p) * np.log(q / p))),
            "js_divergence": float(jensenshannon(p, q, base=np.e) ** 2),
            "ks": float(ks_2samp(reference, current).statistic),
            "wasserstein": float(wasserstein_distance(reference, current)),
            "hist_reference": p.tolist(), "hist_current": q.tolist(),
            "interior_bin_edges": inner.tolist(), "smoothing_count": float(smoothing)}


def sample_window(seed, n=600, scenario="No drift", intensity=1.0, shift=2.0,
                  scale=0.2, angle=80.0):
    if scenario not in SCENARIOS:
        raise ValueError("unknown distribution scenario")
    if isinstance(n, bool) or not isinstance(n, int) or not 50 <= n <= 20000:
        raise ValueError("sample size must be an integer in [50, 20000]")
    if not all(np.isfinite(v) for v in (intensity, shift, scale, angle)):
        raise ValueError("distribution controls must be finite")
    if not 0 <= intensity <= 1 or scale <= 0 or not 0 <= angle <= 180:
        raise ValueError("invalid intensity, scale or rotation")
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    theta = 0.0
    if scenario == "Harmless covariate shift":
        X[:, 1] += shift * intensity
    elif scenario == "Harder covariate shift":
        X[:, 0] *= 1 + intensity * (scale - 1)
    elif scenario == "Prediction drift":
        X[:, 0] += shift * intensity
    elif scenario == "Concept drift":
        theta = np.deg2rad(angle * intensity)
    direction = np.array([np.cos(theta), np.sin(theta)])
    probability = expit(3 * (X @ direction))
    y = (rng.random(n) < probability).astype(int)
    served = X.copy()
    if scenario == "Training-serving skew":
        served = (1 - intensity) * X + intensity * X[:, ::-1]
    return {"X": X, "served": served, "y": y, "true_direction": direction}


def train_reference(seed=101, n=2000):
    data = sample_window(seed, n)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, random_state=seed))
    model.fit(data["X"], data["y"])
    return model, data


def predictive_metrics(y, probabilities):
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)
    return {"auc": float(roc_auc_score(y, probabilities)) if len(np.unique(y)) == 2 else None,
            "f1": float(f1_score(y, predictions, zero_division=0)),
            "confusion": confusion_matrix(y, predictions, labels=[0, 1]).tolist()}


def drift_study(seed=101, scenario="No drift", windows=12, onset=4, n=600,
                intensity=1.0, shift=2.0, scale=0.2, angle=80.0):
    if not 4 <= windows <= 40 or not 0 <= onset < windows:
        raise ValueError("invalid window count or onset")
    model, reference = train_reference(seed)
    reference_p = model.predict_proba(reference["X"])[:, 1]
    rows, samples = [], []
    for t in range(windows):
        strength = 0.0 if t < onset else intensity * min(1.0, (t - onset + 1) / 3)
        data = sample_window(seed + 100 + t, n, scenario, strength, shift, scale, angle)
        probabilities = model.predict_proba(data["served"])[:, 1]
        features = [drift_metrics(reference["X"][:, j], data["served"][:, j]) for j in range(2)]
        metric_feature = 1 if scenario == "Harmless covariate shift" else 0
        feature = features[metric_feature]
        prediction = drift_metrics(reference_p, probabilities)
        row = {"window": t, "intensity": strength, **predictive_metrics(data["y"], probabilities),
               **{k: feature[k] for k in ("mean_shift", "psi", "js_divergence", "ks", "wasserstein")},
               "metric_feature": metric_feature,
               "max_mean_shift": max(item["mean_shift"] for item in features),
               "prediction_js": prediction["js_divergence"]}
        rows.append(row)
        samples.append({**data, "probabilities": probabilities})
    return {"rows": pd.DataFrame(rows), "samples": samples, "reference": reference,
            "reference_probabilities": reference_p, "model": model,
            "config": {"seed": seed, "scenario": scenario, "windows": windows,
                       "onset": onset, "n": n, "intensity": intensity,
                       "shift": shift, "scale": scale, "angle": angle}}


def recovery_study(seed=101, outcome="improves", windows=16, onset=4, delay=2, n=500):
    """Frozen arrival predictions; decisions only use labels matured by that time."""
    if outcome not in ("improves", "rejected", "rollback"):
        raise ValueError("unknown recovery scenario")
    if not 0 <= delay <= 5 or not 2 <= onset < windows - 4:
        raise ValueError("invalid label delay or onset")
    incumbent, reference = train_reference(seed)
    models = {"v1": incumbent}
    active = "v1"
    history: list[dict[str, Any]] = []
    events = []
    alert = None
    responded = False
    for t in range(windows):
        arrival_version = active
        data = sample_window(seed + 500 + t, n, "Concept drift", float(t >= onset), angle=80)
        served = data["served"].copy()
        if outcome == "rollback" and active == "v2":
            served = served[:, ::-1] * [-1, 1]  # explicit release-time transformation defect
        probabilities = models[active].predict_proba(served)[:, 1]
        quality = predictive_metrics(data["y"], probabilities)
        mature: dict[str, Any] | None = ({"window": t, "version": arrival_version, "eventual_f1": quality["f1"],
                   "eventual_auc": quality["auc"]} if delay == 0 else
                  history[t - delay] if t >= delay else None)
        observed = float(mature["eventual_f1"]) if mature else None
        if alert is None and mature and observed is not None and mature["window"] >= onset and observed < 0.72:
            alert = t
            events.append({"window": t, "event": "Alert → investigation", "evidence_window": mature["window"]})
        if alert is not None and not responded and t >= alert + 1:
            # Fresh disjoint synthetic training/validation cohorts in the changed regime.
            training = sample_window(seed + 800, 1600, "Concept drift", angle=80)
            validation = sample_window(seed + 801, 800, "Concept drift", angle=80)
            for cohort in (training, validation):
                if not np.isfinite(cohort["X"]).all() or len(np.unique(cohort["y"])) != 2:
                    raise ValueError("candidate data failed finite-feature / binary-label validation")
            candidate = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed))
            candidate.fit(training["X"], 1 - training["y"] if outcome == "rejected" else training["y"])
            candidate_auc = predictive_metrics(validation["y"], candidate.predict_proba(validation["X"])[:, 1])["auc"]
            incumbent_auc = predictive_metrics(validation["y"], incumbent.predict_proba(validation["X"])[:, 1])["auc"]
            passed = candidate_auc >= 0.75 and candidate_auc >= incumbent_auc + 0.03
            events.extend([{"window": t, "event": "Data validated; candidate trained", "training_rows": 1600},
                           {"window": t, "event": "Gate passed" if passed else "Candidate rejected",
                            "candidate_validation_auc": candidate_auc, "incumbent_validation_auc": incumbent_auc}])
            if passed:
                models["v2"] = candidate
                active = "v2"
                events.append({"window": t, "event": "Simulated controlled release v2 (next window)"})
            responded = True
        if outcome == "rollback" and active == "v2" and mature and observed is not None and mature["version"] == "v2" and observed < 0.65:
            active = "v1"
            events.append({"window": t, "event": "Rollback to v1 (next window)", "evidence_window": mature["window"]})
        rng = np.random.default_rng(seed + t)
        history.append({"window": t, "version": arrival_version,
                        "eventual_auc": quality["auc"], "eventual_f1": quality["f1"],
                        "observed_f1": observed, "observed_auc": mature["eventual_auc"] if mature else None,
                        "evidence_window": mature["window"] if mature else None,
                        "max_mean_shift": max(drift_metrics(reference["X"][:, j], served[:, j])["mean_shift"] for j in range(2)),
                        "prediction_js": drift_metrics(incumbent.predict_proba(reference["X"])[:, 1], probabilities)["js_divergence"],
                        "requests": n, "simulated_error_rate": float(rng.binomial(n, 0.01) / n),
                        "simulated_p95_ms": float(10 + 3 * rng.random())})
    return {"rows": pd.DataFrame(history), "events": events,
            "config": {"seed": seed, "outcome": outcome, "windows": windows, "onset": onset,
                       "label_delay": delay, "n": n}, "measurement": "quality measured on synthetic labels; operations simulated"}
