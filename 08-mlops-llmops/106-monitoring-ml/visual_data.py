
"""Synthetic monitoring data and numerical metrics, independent of rendering."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, rel_entr
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from example import THRESHOLD

BETA = 2.5


@dataclass(frozen=True)
class Draws:
    normal: np.ndarray
    uniform: np.ndarray

    def __len__(self) -> int:
        return len(self.uniform)


@dataclass(frozen=True)
class Condition:
    mean: float = 0.0
    std: float = 1.0
    correlation: float = 0.0
    concept: float = 1.0
    intercept: float = 0.0
    noise_mean: float = 0.0
    serving_offset: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all():
            raise ValueError("Condition parameters must be finite.")
        if self.std <= 0 or not -1 < self.correlation < 1:
            raise ValueError("Require positive standard deviation and |correlation| < 1.")


@dataclass(frozen=True)
class Window:
    raw: np.ndarray
    served: np.ndarray
    labels: np.ndarray
    scores: np.ndarray


def draws(rng: np.random.Generator, size: int) -> Draws:
    if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size < 2:
        raise ValueError("Window size must be an integer of at least two.")
    return Draws(rng.standard_normal((size, 2)), rng.random(size))


def train_model(rng: np.random.Generator, size: int) -> LogisticRegression:
    training = draws(rng, size)
    labels = training.uniform < expit(BETA * training.normal[:, 0])
    if np.unique(labels).size != 2:
        raise ValueError("The training window must contain both classes.")
    return LogisticRegression(solver="lbfgs", max_iter=200).fit(training.normal, labels)


def latent_population(sample: Draws, condition: Condition) -> tuple[np.ndarray, np.ndarray]:
    z1, z2 = sample.normal.T
    rho = condition.correlation
    signal = condition.mean + condition.std * z1
    noise = condition.noise_mean + rho * z1 + np.sqrt(1 - rho**2) * z2
    raw = np.column_stack((signal, noise))
    probability = expit(BETA * condition.concept * signal + condition.intercept)
    return raw, sample.uniform < probability


def score(
    model: LogisticRegression, raw: np.ndarray, labels: np.ndarray, offset: float = 0.0
) -> Window:
    # The artificial serving defect enters after the outcome has been generated.
    served = raw + [offset, 0.0]
    return Window(raw, served, labels, model.predict_proba(served)[:, 1])


def simulate(model: LogisticRegression, sample: Draws, condition: Condition = Condition()) -> Window:
    raw, labels = latent_population(sample, condition)
    return score(model, raw, labels, condition.serving_offset)


def class_pools(rng: np.random.Generator, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw paired pools from the original P(X | Y) by rejection sampling."""
    groups = ([], [])
    counts = np.zeros(2, dtype=int)
    while np.min(counts) < size:
        raw, labels = latent_population(draws(rng, 3 * size), Condition())
        for label, group in enumerate(groups):
            values = raw[labels == label]
            group.append(values)
            counts[label] += len(values)
    return tuple(np.concatenate(group)[:size] for group in groups)


def label_shift(
    model: LogisticRegression, pools: tuple[np.ndarray, np.ndarray],
    uniforms: np.ndarray, prior: float,
) -> Window:
    if not 0 <= prior <= 1 or not len(pools[0]) == len(pools[1]) == len(uniforms):
        raise ValueError("Require compatible pool sizes and a prior in [0, 1].")
    labels = uniforms < prior
    raw = np.where(labels[:, None], pools[1], pools[0])
    return score(model, raw, labels)


@dataclass(frozen=True)
class Drift:
    ks: float
    p_value: float
    ks_x: float
    wasserstein: float
    psi: float | None
    kl: float | None
    js: float | None
    cuts: np.ndarray
    p: np.ndarray | None
    q: np.ndarray | None
    psi_terms: np.ndarray | None

    def metrics(self) -> dict[str, float | None]:
        return {
            "ks": self.ks, "ks_p_nominal": self.p_value, "wasserstein": self.wasserstein,
            "psi": self.psi, "kl_ref_to_current_nats": self.kl, "js_bits": self.js,
        }


def reference_cuts(reference: np.ndarray, bins: int = 10) -> np.ndarray:
    if not isinstance(bins, (int, np.integer)) or isinstance(bins, bool) or bins < 2:
        raise ValueError("Require at least two requested bins.")
    cuts = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1], method="higher"))
    return cuts[cuts > reference.min()]


def drift(reference: np.ndarray, current: np.ndarray, cuts: np.ndarray | None = None) -> Drift:
    """Metrics on finite 1D samples. Histogram divergences need a usable cut."""
    reference, current = np.asarray(reference, dtype=float), np.asarray(current, dtype=float)
    for sample in (reference, current):
        if sample.ndim != 1 or len(sample) < 2 or not np.isfinite(sample).all():
            raise ValueError("Drift requires finite one-dimensional samples of length at least two.")
    cuts = reference_cuts(reference) if cuts is None else np.asarray(cuts, dtype=float)
    if cuts.ndim != 1 or not np.isfinite(cuts).all() or np.any(np.diff(cuts) <= 0):
        raise ValueError("Cuts must be finite and strictly increasing.")
    ks = ks_2samp(reference, current, method="asymp")
    distance = float(wasserstein_distance(reference, current))
    if not cuts.size:
        return Drift(float(ks.statistic), float(ks.pvalue), float(ks.statistic_location),
                     distance, None, None, None, cuts, None, None, None)

    edges = np.r_[-np.inf, cuts, np.inf]
    p = np.histogram(reference, bins=edges)[0] / len(reference)
    q = np.histogram(current, bins=edges)[0] / len(current)
    epsilon = 1e-6
    p_smooth = (p + epsilon) / (1 + len(p) * epsilon)
    q_smooth = (q + epsilon) / (1 + len(q) * epsilon)
    terms = (p_smooth - q_smooth) * (np.log(p_smooth) - np.log(q_smooth))
    kl = float(np.sum(rel_entr(p_smooth, q_smooth)))
    js = float(jensenshannon(p, q, base=2.0) ** 2)
    return Drift(float(ks.statistic), float(ks.pvalue), float(ks.statistic_location),
                 distance, float(terms.sum()), kl, js, cuts, p, q, terms)


def confusion(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    positive = scores >= THRESHOLD
    return np.bincount(2 * labels.astype(int) + positive, minlength=4).reshape(2, 2)


def quality(labels: np.ndarray, scores: np.ndarray) -> dict[str, float | None]:
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if (labels.ndim != 1 or labels.shape != scores.shape or not len(labels)
            or not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))):
        raise ValueError("Quality requires aligned, nonempty binary labels and finite probabilities.")
    tn, fp, fn, tp = confusion(labels, scores).ravel()
    both_classes = bool((tn + fp) and (fn + tp))
    return {
        "prevalence": float(labels.mean()),
        "positive_rate": float((tp + fp) / len(labels)),
        "mean_score": float(scores.mean()),
        "accuracy": float((tn + tp) / len(labels)),
        "auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "average_precision": float(average_precision_score(labels, scores)) if both_classes else None,
        "brier": float(np.mean((labels - scores) ** 2)),
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        "precision": float(tp / (tp + fp)) if (tp + fp) else None,
        "recall": float(tp / (tp + fn)) if (tp + fn) else None,
    }


def reliability(labels: np.ndarray, scores: np.ndarray, bins: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean forecast and observed fraction, with counts for occupied bins."""
    index = np.minimum((scores * bins).astype(int), bins - 1)
    count = np.bincount(index, minlength=bins)
    forecast = np.bincount(index, weights=scores, minlength=bins)
    frequency = np.bincount(index, weights=labels, minlength=bins)
    occupied = count > 0
    return forecast[occupied] / count[occupied], frequency[occupied] / count[occupied], count[occupied]
