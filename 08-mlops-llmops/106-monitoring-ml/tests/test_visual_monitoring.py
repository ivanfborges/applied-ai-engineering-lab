
"""Scientific invariants and one bounded export check for Day 106."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from from_scratch import population_stability_index
from visual_data import BETA, Condition, class_pools, draws, drift, label_shift, quality, simulate
from visual_experiments import build_lab, dashboard, domain_auc, monitor_as_of, performance_grid, trajectory
from visualizations import main


@pytest.fixture(scope="module")
def lab():
    return build_lab(seed=42, size=640, frames=6, quick=True)


def test_histogram_metrics_match_reference_policy_and_explicit_log_base():
    reference = np.arange(100, dtype=float)
    current = reference + 16
    values = drift(reference, current)
    assert values.psi == pytest.approx(population_stability_index(reference, current))
    assert values.psi == pytest.approx(values.psi_terms.sum())
    assert 0 <= values.ks <= 1
    assert 0 <= values.p_value <= 1
    assert 0 <= values.js <= 1
    assert values.wasserstein == pytest.approx(16)
    identical = drift(reference, reference)
    assert (identical.psi, identical.kl, identical.js, identical.ks) == pytest.approx((0, 0, 0, 0))

    disjoint = drift([-3, -2], [2, 3], cuts=[0])
    assert disjoint.js == pytest.approx(1.0)
    assert np.isfinite(disjoint.kl)
    assert np.isfinite(disjoint.psi)


def test_constant_reference_reports_unavailable_histogram_divergences():
    current = drift([0, 0, 0], [1, 1, 1])
    assert current.psi is current.kl is current.js is None
    assert current.ks == current.wasserstein == 1


@pytest.mark.parametrize("invalid", [[], [1], [0, np.nan], [0, np.inf], [[1, 2]]])
def test_drift_rejects_invalid_comparison_samples(invalid):
    with pytest.raises(ValueError, match="finite one-dimensional samples"):
        drift([0, 1], invalid)


def test_invalid_conditions_and_samples_raise_explicit_errors():
    with pytest.raises(ValueError, match="at least two"):
        draws(np.random.default_rng(1), 1)
    with pytest.raises(ValueError, match="positive standard deviation"):
        Condition(std=0)
    with pytest.raises(ValueError, match="must be finite"):
        Condition(intercept=np.nan)
    with pytest.raises(ValueError, match="aligned"):
        quality([0, 1], [0.2, 1.2])


def test_single_class_metrics_keep_defined_losses():
    result = quality([0, 0, 0], [0.1, 0.2, 0.3])
    assert result["auc"] is result["average_precision"] is result["precision"] is result["recall"] is None
    assert result["accuracy"] == 1
    assert result["brier"] == pytest.approx((0.01 + 0.04 + 0.09) / 3.0)
    assert np.isfinite(quality([0, 1], [1.0, 0.0])["log_loss"])


def test_concept_reversal_changes_outcomes_with_frozen_inputs_and_model(lab):
    weights = lab.model.coef_.copy()
    start, *middle, end = trajectory(lab, "concept_drift")
    zero, = [frame for frame in middle if frame.condition.concept == 0]
    np.testing.assert_array_equal(start.window.scores, zero.window.scores)
    np.testing.assert_array_equal(start.window.raw, end.window.raw)
    np.testing.assert_array_equal(start.window.scores, end.window.scores)
    np.testing.assert_array_equal(lab.model.coef_, weights)
    assert end.quality["auc"] < start.quality["auc"]
    assert end.quality["brier"] > start.quality["brier"]
    np.testing.assert_array_equal(start.signal.p, end.signal.p)
    np.testing.assert_array_equal(start.signal.q, end.signal.q)


def test_latent_target_uses_true_signal_and_intercept(lab):
    sample = draws(lab.rng(40), lab.size)
    condition = Condition(mean=1.5, std=1.3, concept=-0.6, intercept=0.7, serving_offset=2.0)
    window = simulate(lab.model, sample, condition)
    x = condition.mean + condition.std * sample.normal[:, 0]
    np.testing.assert_allclose(window.served[:, 0], x+condition.serving_offset)
    np.testing.assert_array_equal(
        window.labels, sample.uniform < expit(BETA * condition.concept * x + condition.intercept)
    )
    assert np.all((0 <= window.scores) & (window.scores <= 1))


def test_irrelevant_drift_and_serving_skew_preserve_underlying_outcomes(lab):
    for name in ("irrelevant_drift", "serving_skew"):
        start, *_, end = trajectory(lab, name)
        np.testing.assert_array_equal(start.window.labels, end.window.labels)
        np.testing.assert_array_equal(start.window.raw[:, 0], end.window.raw[:, 0])
        if name == "serving_skew":
            difference = logit(end.window.scores)-logit(start.window.scores)
            assert difference == pytest.approx(np.full(lab.size, difference[0]), abs=1e-8)
            assert end.quality["auc"] == pytest.approx(start.quality["auc"], abs=1e-10)
            assert end.quality["brier"] > start.quality["brier"]


def test_observationally_identical_score_drift_can_have_different_label_quality(lab):
    sample = draws(lab.rng(43), lab.size)
    covariate = simulate(lab.model, sample, Condition(mean=1.5))
    skew = simulate(lab.model, sample, Condition(serving_offset=1.5))
    np.testing.assert_array_equal(covariate.scores, skew.scores)
    assert np.any(covariate.labels != skew.labels)


def test_performance_grid_is_invariant_to_concept_for_label_free_distances(lab):
    means, concepts, metrics = performance_grid(lab)
    no_shift = np.flatnonzero(means == 0)[0]
    assert metrics["auc"].shape == (len(concepts), len(means))
    assert metrics["auc"][0, no_shift] < metrics["auc"][-1, no_shift]
    np.testing.assert_allclose(metrics["score_wasserstein"][:, no_shift], metrics["score_wasserstein"][0, no_shift])


def test_held_out_interaction_detector_picks_up_joint_shift(lab):
    ref = simulate(lab.model, draws(lab.rng(41), 3000), Condition(correlation=.8))
    cur = simulate(lab.model, draws(lab.rng(42), 3000), Condition(correlation=-.8))
    assert max(drift(ref.raw[:, k], cur.raw[:, k]).ks for k in range(2)) < .07
    assert domain_auc(ref.raw, cur.raw) > .8


def test_prior_intervention_reuses_class_conditionals(lab):
    rng = lab.rng(44)
    pools = class_pools(rng, lab.size)
    uniforms = rng.random(lab.size)
    low = label_shift(lab.model, pools, uniforms, .15)
    high = label_shift(lab.model, pools, uniforms, .85)
    assert low.labels.mean() < high.labels.mean()
    for window in (low, high):
        np.testing.assert_array_equal(window.raw[window.labels], pools[1][window.labels])
        np.testing.assert_array_equal(window.raw[~window.labels], pools[0][~window.labels])


def test_delayed_labels_are_released_at_original_cohort_and_future_changes_are_hidden(lab):
    rows, reference_brier = dashboard(lab, windows=24, delay=5)
    assert rows[0]["rolling_alert"] is None
    assert rows[1]["rolling_alert"] is not None
    early = monitor_as_of(rows, 4, reference_brier)
    assert len(early) == 5 and all(row["auc"] is None for row in early)
    after = monitor_as_of(rows, 5, reference_brier)
    assert after[0]["window"] == 0
    assert after[0]["brier"] == rows[0]["latent_brier"]
    assert after[1]["brier"] is after[1]["confirmed"] is None
    assert all("latent_brier" not in row for row in after)
    altered = [dict(row, latent_brier=.99) if row["label_available_at"] > 5 else row for row in rows]
    assert monitor_as_of(altered, 5, reference_brier) == after


@pytest.mark.rendering
def test_cli_exports_readable_gif_png_and_standalone_html(tmp_path):
    result = main(["--experiment", "serving_skew", "--experiment", "playground",
                   "--output-dir", str(tmp_path), "--quick", "--sample-size", "160", "--frames", "6"])
    assert result == 0
    run, = tmp_path.iterdir()
    with Image.open(run/"05_training_serving_skew.gif") as gif:
        assert gif.n_frames == 6
        gif.seek(5)
        gif.load()
    with Image.open(run/"05_calibration_vs_discrimination.png") as png:
        png.verify()
    html = (run/"12_interactive_monitoring_playground.html").read_text(encoding="utf-8")
    assert "Plotly.react" in html
    assert 'id="offset"' in html and "<script src=" not in html
    meta = json.loads((run/"experiment_metadata.json").read_text(encoding="utf-8"))
    for record in meta["experiments"]:
        for export in record["exports"]:
            assert export["sha256"] == sha256((run/export["file"]).read_bytes()).hexdigest()
    with (run/"scenario_metrics.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 6
