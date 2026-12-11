"""Compare label-free monitoring signals with realized synthetic model quality."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from from_scratch import population_stability_index

SEED = 42
WINDOW_SIZE = 5_000
THRESHOLD = 0.5


@dataclass(frozen=True)
class ScoredWindow:
    features: NDArray[np.float64]
    probabilities: NDArray[np.float64]
    labels: NDArray[np.bool_]


def _outcomes(signal: NDArray[np.float64], draws: NDArray[np.float64]) -> NDArray[np.bool_]:
    return draws < expit(2.5 * signal)


def simulate_windows() -> dict[str, ScoredWindow]:
    """Train once, then score an independent reference and paired scenarios."""
    rng = np.random.default_rng(SEED)
    train = rng.normal(size=(WINDOW_SIZE, 2))
    train_labels = _outcomes(train[:, 0], rng.random(WINDOW_SIZE))
    model = LogisticRegression(solver="lbfgs", max_iter=200).fit(train, train_labels)

    reference = rng.normal(size=(WINDOW_SIZE, 2))
    reference_labels = _outcomes(reference[:, 0], rng.random(WINDOW_SIZE))
    stable = rng.normal(size=(WINDOW_SIZE, 2))
    draws = rng.random(WINDOW_SIZE)
    stable_labels = _outcomes(stable[:, 0], draws)

    noise_shift = stable + [0.0, 2.0]
    signal_shift = stable + [1.5, 0.0]
    scenarios = {
        "Reference": (reference, reference_labels),
        "Stable": (stable, stable_labels),
        "Irrelevant drift": (noise_shift, stable_labels),
        "Covariate shift": (signal_shift, _outcomes(signal_shift[:, 0], draws)),
        "Concept reversal": (stable, _outcomes(-stable[:, 0], draws)),
        # The serving offset changes the model input while outcomes stay paired.
        "Serving skew": (signal_shift, stable_labels),
    }
    return {
        name: ScoredWindow(features, model.predict_proba(features)[:, 1], labels)
        for name, (features, labels) in scenarios.items()
    }


def print_distribution_checks(windows: dict[str, ScoredWindow]) -> None:
    reference = windows["Reference"]
    reference_signals = (*reference.features.T, reference.probabilities)
    print("\nLabel-free checks against the independent reference")
    print(f"{'Scenario':<18} {'Signal':<12} {'KS D':>8} {'PSI':>8} {'W1':>8}")
    for name, window in windows.items():
        if name == "Reference":
            continue
        signals = (*window.features.T, window.probabilities)
        for signal, baseline, current in zip(
            ("signal", "noise", "probability"), reference_signals, signals, strict=True
        ):
            ks = ks_2samp(baseline, current, method="asymp").statistic
            psi = population_stability_index(baseline, current)
            distance = wasserstein_distance(baseline, current)
            print(f"{name:<18} {signal:<12} {ks:8.4f} {psi:8.4f} {distance:8.4f}")


def print_labeled_metrics(windows: dict[str, ScoredWindow]) -> None:
    print("\nLabeled evaluation (every synthetic outcome is available)")
    print(f"{'Scenario':<18} {'Pos. rate':>9} {'ROC-AUC':>8} {'Acc@0.5':>8} {'Brier':>8} {'Log loss':>8}")
    for name, window in windows.items():
        labels, scores = window.labels, window.probabilities
        auc = roc_auc_score(labels, scores)
        accuracy = accuracy_score(labels, scores >= THRESHOLD)
        brier = brier_score_loss(labels, scores)
        loss = log_loss(labels, scores)
        print(f"{name:<18} {labels.mean():9.4f} {auc:8.4f} {accuracy:8.4f} {brier:8.4f} {loss:8.4f}")


def main() -> None:
    print(f"Synthetic binary classification | seed={SEED} | {WINDOW_SIZE:,} rows per window")
    windows = simulate_windows()
    print_distribution_checks(windows)
    print_labeled_metrics(windows)


if __name__ == "__main__":
    main()
