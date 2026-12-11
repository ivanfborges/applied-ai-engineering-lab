"""Educational population stability index for finite numerical samples."""

from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike


def population_stability_index(
    reference: ArrayLike,
    current: ArrayLike,
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Compare reference-quantile histograms with smoothed probabilities.

    Tied cuts are merged and the outer bins include observations beyond the
    reference range. A reference without a usable cut raises ValueError.
    """
    if isinstance(bins, bool) or not isinstance(bins, Integral) or bins < 2:
        raise ValueError("bins must be an integer of at least 2.")
    if not 0 < epsilon < 1:
        raise ValueError("epsilon must be between 0 and 1 (exclusive).")

    samples = []
    for name, values in (("reference", reference), ("current", current)):
        if np.iscomplexobj(values):
            raise ValueError(f"{name} must contain real values.")
        sample = np.asarray(values, dtype=float)
        if sample.ndim != 1 or sample.size == 0:
            raise ValueError(f"{name} must be a nonempty one-dimensional sample.")
        if not np.isfinite(sample).all():
            raise ValueError(f"{name} must be finite. Monitor missingness separately.")
        samples.append(sample)

    reference_sample, current_sample = samples
    quantiles = np.linspace(0.0, 1.0, int(bins) + 1)[1:-1]
    cuts = np.unique(np.quantile(reference_sample, quantiles, method="higher"))
    cuts = cuts[cuts > reference_sample.min()]
    if cuts.size == 0:
        raise ValueError("Reference has no usable quantile cut. Use domain bins or a parity check.")

    edges = np.r_[-np.inf, cuts, np.inf]
    reference_counts, _ = np.histogram(reference_sample, bins=edges)
    current_counts, _ = np.histogram(current_sample, bins=edges)
    scale = 1.0 + epsilon * (edges.size - 1)
    p = (reference_counts / reference_sample.size + epsilon) / scale
    q = (current_counts / current_sample.size + epsilon) / scale
    return float(np.sum((q - p) * (np.log(q) - np.log(p))))
