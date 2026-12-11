"""Numerical checks and paired controls for the synthetic monitoring study."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logit
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example import simulate_windows
from from_scratch import population_stability_index


def test_psi_is_zero_for_equal_proportions_at_different_sample_sizes():
    reference = np.arange(10)
    assert population_stability_index(reference, np.tile(reference, 3)) == 0.0


def test_psi_counts_both_tails_and_reference_boundary():
    # The upper order statistic for the reference median is 2.
    reference = [0.0, 1.0, 2.0, 3.0]
    current = [-5.0, 2.0, 2.5, 9.0]
    psi = population_stability_index(reference, current, bins=2, epsilon=0.01)
    assert psi == pytest.approx(0.25 / 1.02 * np.log(0.76 / 0.26))


def test_psi_merges_tied_bins_and_smooths_empty_current_bin():
    psi = population_stability_index([0, 0, 1, 1], [3, 3], bins=8, epsilon=0.01)
    assert psi == pytest.approx(0.5 / 1.02 * np.log(101))


def test_psi_handles_large_finite_values_without_interpolating():
    reference = [-1e308, 1e308]
    assert population_stability_index(reference, reference, bins=2) == 0.0


@pytest.mark.parametrize(
    ("reference", "current", "kwargs", "message"),
    [
        ([], [0], {}, "nonempty"),
        ([0, 1], [[0]], {}, "one-dimensional"),
        ([0, 1], [np.nan], {}, "current must be finite"),
        ([0, np.inf], [1], {}, "reference must be finite"),
        ([0, 1], [1 + 2j], {}, "real values"),
        ([2, 2, 2], [9], {}, "no usable quantile cut"),
        ([0, 1], [1], {"bins": 1}, "bins"),
        ([0, 1], [1], {"bins": 2.5}, "bins"),
        ([0, 1], [1], {"epsilon": 0}, "epsilon"),
        ([0, 1], [1], {"epsilon": np.nan}, "epsilon"),
    ],
)
def test_psi_rejects_invalid_inputs(reference, current, kwargs, message):
    with pytest.raises(ValueError, match=message):
        population_stability_index(reference, current, **kwargs)


@pytest.fixture(scope="module")
def windows():
    return simulate_windows()


def test_concept_reversal_preserves_inputs_and_scores_but_harms_quality(windows):
    stable = windows["Stable"]
    reversal = windows["Concept reversal"]
    np.testing.assert_array_equal(stable.features, reversal.features)
    np.testing.assert_array_equal(stable.probabilities, reversal.probabilities)
    assert roc_auc_score(stable.labels, stable.probabilities) > 0.8
    assert roc_auc_score(reversal.labels, reversal.probabilities) < 0.2


def test_serving_skew_preserves_ranking_but_changes_decisions(windows):
    stable = windows["Stable"]
    skew = windows["Serving skew"]
    np.testing.assert_array_equal(stable.labels, skew.labels)
    np.testing.assert_allclose(skew.features[:, 0] - stable.features[:, 0], 1.5)
    np.testing.assert_array_equal(skew.features[:, 1], stable.features[:, 1])
    offsets = logit(skew.probabilities) - logit(stable.probabilities)
    np.testing.assert_allclose(offsets, offsets[0], atol=1e-8)

    scores = stable.probabilities
    shifted_scores = skew.probabilities
    labels = stable.labels
    assert roc_auc_score(labels, shifted_scores) == roc_auc_score(labels, scores)
    assert brier_score_loss(labels, shifted_scores) > brier_score_loss(labels, scores)
    assert accuracy_score(labels, shifted_scores >= 0.5) < accuracy_score(labels, scores >= 0.5)


def test_covariate_shift_and_serving_skew_match_unlabeled_signals(windows):
    shifted = windows["Covariate shift"]
    skew = windows["Serving skew"]
    np.testing.assert_array_equal(shifted.features, skew.features)
    np.testing.assert_array_equal(shifted.probabilities, skew.probabilities)
    assert np.any(shifted.labels != skew.labels)
