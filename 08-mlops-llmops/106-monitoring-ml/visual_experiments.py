
"""Experiment state and monitoring policies for the Day 106 visual lab."""

from dataclasses import dataclass
from itertools import chain

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from visual_data import (
    Condition, Drift, Window, class_pools, draws, drift, label_shift, quality,
    simulate, train_model,
)

PSI_ALERT = 0.25
SCORE_ALERT = 0.10
BRIER_INCREASE = 0.07
SEASON = 12
ROLLING_WINDOWS = 5
DASHBOARD_EVENTS = (
    "Stable", "Irrelevant drift", "Covariate shift",
    "Concept reversal", "Serving defect", "Recovery",
)


@dataclass(frozen=True)
class Lab:
    seed: int
    size: int
    frames: int
    quick: bool
    model: LogisticRegression
    reference: Window

    def rng(self, stream: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, stream])


def build_lab(seed: int, size: int, frames: int, quick: bool) -> Lab:
    model = train_model(np.random.default_rng([seed, 0]), max(5_000, size))
    reference = simulate(model, draws(np.random.default_rng([seed, 1]), size))
    return Lab(seed, size, frames, quick, model, reference)


@dataclass(frozen=True)
class Frame:
    title: str
    window: Window
    signal: Drift
    noise: Drift
    prediction: Drift
    quality: dict[str, float | None]
    condition: Condition | None = None
    prior: float | None = None

    def record(self) -> dict[str, float | str | None]:
        record = {"condition": self.title, **self.quality}
        if self.condition is not None:
            record.update(vars(self.condition))
        if self.prior is not None:
            record["target_prior"] = self.prior
        for name, statistics in (
            ("signal", self.signal), ("noise", self.noise), ("score", self.prediction)
        ):
            record.update({f"{name}_{key}": value for key, value in statistics.metrics().items()})
        return record


def compare(title: str, reference: Window, window: Window, condition=None, prior=None) -> Frame:
    return Frame(
        title, window,
        drift(reference.served[:, 0], window.served[:, 0]),
        drift(reference.served[:, 1], window.served[:, 1]),
        drift(reference.scores, window.scores),
        quality(window.labels, window.scores),
        condition, prior,
    )


def concept_path(frame_count: int) -> np.ndarray:
    if frame_count < 3:
        return np.linspace(1, -1, frame_count)
    frames = np.arange(frame_count)
    return np.interp(frames, [0, (frame_count-1)//2, frame_count-1], [1, 0, -1])


def conditions(name: str, frame_count: int) -> list[tuple[str, Condition]]:
    ramp = np.linspace(0, 1, frame_count)
    if name == "data_drift":
        return [
            (f"Mean {2*t:+.2f} · standard deviation {1+0.65*t:.2f}",
             Condition(mean=2*t, std=1+0.65*t))
            for t in ramp
        ]
    if name == "concept_drift":
        return [(f"Concept coefficient {c:+.2f}", Condition(concept=c)) for c in concept_path(frame_count)]
    if name == "irrelevant_drift":
        return [(f"Noise feature mean {3.5*t:+.2f}", Condition(noise_mean=3.5*t)) for t in ramp]
    if name == "serving_skew":
        return [(f"Serving offset {2.5*t:+.2f}", Condition(serving_offset=2.5*t)) for t in ramp]
    if name == "prediction_drift":
        groups = np.array_split(ramp, 3)
        return list(chain(
            ((f"Covariate mean {mu:+.2f}", Condition(mean=mu))
             for mu in np.linspace(0, 1.5, len(groups[0]))),
            ((f"Serving offset {offset:+.2f}", Condition(serving_offset=offset))
             for offset in np.linspace(0, 1.5, len(groups[1]))),
            ((f"Concept coefficient {c:+.2f}", Condition(concept=c))
             for c in concept_path(len(groups[2]))),
        ))
    raise ValueError(f"Unknown trajectory {name!r}.")


def trajectory(lab: Lab, name: str) -> list[Frame]:
    sample = draws(lab.rng(2), lab.size)
    return [
        compare(title, lab.reference, simulate(lab.model, sample, condition), condition)
        for title, condition in conditions(name, lab.frames)
    ]


def label_frames(lab: Lab) -> tuple[Window, list[Frame]]:
    rng = lab.rng(3)
    pools, uniforms = class_pools(rng, lab.size), rng.random(lab.size)
    other_pools, other_uniforms = class_pools(rng, lab.size), rng.random(lab.size)
    reference = label_shift(lab.model, other_pools, other_uniforms, 0.5)
    result = [
        compare(f"Target prior {prior:.2f}", reference,
                label_shift(lab.model, pools, uniforms, prior), prior=prior)
        for prior in np.linspace(0.08, 0.92, lab.frames)
    ]
    return reference, result


def performance_grid(lab: Lab) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    count = 9 if lab.quick else 25
    means, concepts = np.linspace(-2, 2, count), np.linspace(-1, 1, count)
    sample = draws(lab.rng(4), lab.size)
    metrics = {name: np.empty((count, count)) for name in (
        "accuracy", "auc", "brier", "log_loss", "score_wasserstein", "feature_wasserstein"
    )}
    from scipy.stats import wasserstein_distance

    for row, concept in enumerate(concepts):
        for column, mean in enumerate(means):
            window = simulate(lab.model, sample, Condition(mean=mean, concept=concept))
            evaluated = quality(window.labels, window.scores)
            evaluated["score_wasserstein"] = wasserstein_distance(lab.reference.scores, window.scores)
            evaluated["feature_wasserstein"] = wasserstein_distance(
                lab.reference.served[:, 0], window.served[:, 0]
            )
            for name, values in metrics.items():
                value = evaluated[name]
                values[row, column] = np.nan if value is None else value
    return means, concepts, metrics


def interaction_features(features: np.ndarray) -> np.ndarray:
    x1, x2 = features.T
    return np.column_stack((x1, x2, x1*x2, x1*x1, x2*x2))


def domain_auc(reference: np.ndarray, current: np.ndarray) -> float:
    """Fit a separate domain classifier and score on disjoint held-out rows."""
    ref, cur = interaction_features(reference), interaction_features(current)
    left, right = len(ref) // 2, len(cur) // 2
    if min(left, right) < 2:
        raise ValueError("Domain evaluation requires at least four rows per sample.")
    train = np.concatenate((ref[:left], cur[:right]))
    train_domain = np.r_[np.zeros(left), np.ones(right)]
    test = np.concatenate((ref[left:], cur[right:]))
    test_domain = np.r_[np.zeros(len(ref) - left), np.ones(len(cur) - right)]
    detector = LogisticRegression(max_iter=200).fit(train, train_domain)
    return float(roc_auc_score(test_domain, detector.predict_proba(test)[:, 1]))


def multivariate_frames(lab: Lab) -> tuple[Window, list[Frame], list[float]]:
    reference = simulate(lab.model, draws(lab.rng(5), lab.size), Condition(correlation=0.8))
    sample = draws(lab.rng(6), lab.size)
    result = []
    aucs = []
    for correlation in np.linspace(0.8, -0.8, lab.frames):
        condition = Condition(correlation=correlation)
        window = simulate(lab.model, sample, condition)
        result.append(compare(f"Production correlation {correlation:+.2f}", reference, window, condition))
        aucs.append(domain_auc(reference.raw, window.raw))
    return reference, result, aucs


def metric_experiments(lab: Lab) -> tuple[list[tuple[str, Drift]], np.ndarray, np.ndarray, np.ndarray]:
    rng = lab.rng(7)
    x, y = rng.standard_normal((2, lab.size))
    rare = rng.random(lab.size) < 0.06
    mixture = rng.random(lab.size) < 0.30
    variants = {
        "Stable": y, "Mean +0.7": y + 0.7, "Scale ×1.6": 1.6*y,
        "6% wide tails": np.where(rare, 4*y, y),
        "30% second mode": y + 2.5*mixture,
    }
    comparison = [(name, drift(x, values)) for name, values in variants.items()]
    sizes = np.unique(np.geomspace(40, max(2_000, 4*lab.size), min(lab.frames, 60)).astype(int))
    repetitions = 8 if lab.quick else 20
    max_size = int(sizes[-1])
    reference, current = rng.standard_normal((2, repetitions, max_size))
    current += 0.18
    d_values = np.empty((len(sizes), repetitions))
    p_values = np.empty_like(d_values)
    from scipy.stats import ks_2samp

    for i, n in enumerate(sizes):
        for trial, (ref, cur) in enumerate(zip(reference, current, strict=True)):
            statistic = ks_2samp(ref[:n], cur[:n], method="asymp")
            d_values[i, trial], p_values[i, trial] = statistic.statistic, statistic.pvalue
    return comparison, sizes, d_values, p_values


def dashboard(lab: Lab, windows: int, delay: int) -> tuple[list[dict], float]:
    """Compute each cohort's diagnostics and record when its labels are released."""
    if windows < 12 or delay < 0:
        raise ValueError("Require at least 12 cohorts and a nonnegative label delay.")
    rng = lab.rng(8)
    seasonal_means = 0.45*np.sin(2*np.pi*np.arange(SEASON)/SEASON)
    seasonal = [simulate(lab.model, draws(rng, lab.size), Condition(mean=mean))
                for mean in seasonal_means]
    prior_windows = []
    records = []
    reference_brier = quality(lab.reference.labels, lab.reference.scores)["brier"]
    for index in range(windows):
        phase = index % SEASON
        event = DASHBOARD_EVENTS[min(index*len(DASHBOARD_EVENTS)//windows, len(DASHBOARD_EVENTS)-1)]
        mean = seasonal_means[phase]
        condition = Condition(
            mean=mean + 1.3*(event == "Covariate shift"),
            noise_mean=2.2*(event == "Irrelevant drift"),
            concept=-0.8 if event == "Concept reversal" else 1.0,
            serving_offset=1.7*(event == "Serving defect"),
        )
        window = simulate(lab.model, draws(rng, lab.size), condition)
        baselines = {"fixed": (lab.reference.served, lab.reference.scores),
                     "seasonal": (seasonal[phase].served, seasonal[phase].scores)}
        if prior_windows:
            previous = prior_windows[-ROLLING_WINDOWS:]
            baselines["rolling"] = (
                np.concatenate([old.served for old in previous]),
                np.concatenate([old.scores for old in previous]),
            )
        evaluated = quality(window.labels, window.scores)
        row = {
            "window": index, "event": event, "label_available_at": index+delay,
            "positive_rate": evaluated["positive_rate"],
            "missing_rate": float(np.mean(~np.isfinite(window.served))),
            "parity_error": float(np.mean(np.abs(window.served[:, 0] - window.raw[:, 0]))),
        }
        for name in ("brier", "auc", "accuracy"):
            row[f"latent_{name}"] = evaluated[name]
        for name in ("fixed", "rolling", "seasonal"):
            if name not in baselines:
                row.update({f"{name}_{key}": None for key in ("psi_x1", "psi_x2", "ks", "score_w1", "alert")})
                continue
            features, scores = baselines[name]
            x1, x2 = (drift(features[:, j], window.served[:, j]) for j in range(2))
            prediction = drift(scores, window.scores)
            row.update({
                f"{name}_psi_x1": x1.psi, f"{name}_psi_x2": x2.psi,
                f"{name}_ks": max(x1.ks, x2.ks), f"{name}_score_w1": prediction.wasserstein,
                f"{name}_alert": (max(x1.psi or 0, x2.psi or 0) > PSI_ALERT
                                  or prediction.wasserstein > SCORE_ALERT),
            })
        records.append(row)
        prior_windows.append(window)
    return records, reference_brier


def monitor_as_of(records: list[dict], now: int, reference_brier: float) -> list[dict]:
    """Hide unreleased outcome metrics and omit predictions made after now."""
    operational = []
    for row in records:
        if row["window"] > now:
            break
        ready = row["label_available_at"] <= now
        released = {key: value for key, value in row.items() if not key.startswith("latent_")}
        for name in ("accuracy", "auc", "brier"):
            released[name] = row[f"latent_{name}"] if ready else None
        released["confirmed"] = (
            released["brier"] > reference_brier + BRIER_INCREASE if ready else None
        )
        operational.append(released)
    return operational


def temporal_patterns(lab: Lab) -> dict[str, list[tuple[str, np.ndarray, Drift]]]:
    rng = lab.rng(9)
    sample = draws(rng, lab.size)
    reference = lab.reference.raw[:, 0]
    patterns = {name: [] for name in ("Sudden", "Gradual mixture", "Incremental", "Recurring")}
    for t in np.linspace(0, 1, lab.frames):
        probability = float(np.clip((t-0.2)/0.6, 0, 1))
        mechanisms = {
            "Sudden": (f"shift={1.8*(t >= 0.4):.2f}", 1.8*(t >= 0.4)),
            "Gradual mixture": (f"new mix={probability:.2f}", 1.8*(sample.uniform < probability)),
            "Incremental": (f"shift={1.8*probability:.2f}", 1.8*probability),
            "Recurring": (f"shift={1.8*(0.2 <= t < 0.4 or 0.65 <= t < 0.85):.2f}",
                          1.8*(0.2 <= t < 0.4 or 0.65 <= t < 0.85)),
        }
        for name, (label, offset) in mechanisms.items():
            current = sample.normal[:, 0] + offset
            patterns[name].append((label, current, drift(reference, current)))
    return patterns
