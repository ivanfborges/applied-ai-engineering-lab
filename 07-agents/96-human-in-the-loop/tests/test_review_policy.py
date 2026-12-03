"""Independent cost identities, accounting, selection and synthetic input checks."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example import (Batch, Costs, evaluate, expected_costs, generate,
                     review_mask, select_threshold)


def fixture():
    return Batch(np.array([1., 1., 0., 0.]), np.array([100., 500., 100., 500.]),
                 np.array([0., 1., 0., 1.]), np.array([True, True, False, False]),
                 np.array([True, False, True, False]))


def test_cost_accounting_separates_harm_review_and_false_rejection():
    result = evaluate(fixture(), np.ones(4, dtype=bool))
    assert result["harmful_executions"] == 1
    assert result["safe_rejections"] == 1
    assert result["cost_per_action"] == (500 + 40 + 30) / 4
    assert result["selective_loss"] is None
    auto = evaluate(fixture(), np.zeros(4, dtype=bool))
    assert auto["harmful_executions"] == 2 and auto["cost_per_action"] == 150
    assert auto["selective_loss"] == 150 and auto["autonomous_coverage"] == 1


@pytest.mark.parametrize("p", [0., 0.1, 1.])
@pytest.mark.parametrize("s,f", [(0., 0.), (1., 0.), (0.9, 0.05), (1., 1.)])
def test_expected_cost_agrees_with_exhaustive_outcome_enumeration(p, s, f):
    costs = Costs(detection=s, false_rejection=f)
    auto, review = expected_costs(p, 500., costs)
    # Harmful/block, harmful/pass, safe/block, safe/pass.
    weights = [p * s, p * (1-s), (1-p) * f, (1-p) * (1-f)]
    outcomes = [10, 510, 40, 10]
    assert auto == p * 500
    assert review == pytest.approx(sum(w*c for w, c in zip(weights, outcomes)))


def test_review_boundary_and_no_review_at_large_threshold():
    batch = fixture()
    assert review_mask(batch, 500).tolist() == [False, True, False, True]
    assert review_mask(batch, 0).all()
    assert not review_mask(batch, 1000).any()


def test_selection_uses_estimates_and_fixed_candidate_order():
    batch = fixture()
    candidates = (0., 100., 1000.)
    selected = select_threshold(batch, candidates)
    assert selected == 0.
    assert select_threshold(batch, (1000., 2000.)) == 1000.
    noisy = replace(batch, estimated_p=1-batch.estimated_p)
    assert not np.array_equal(review_mask(batch, 100), review_mask(noisy, 100))


def test_generation_reproduces_and_held_out_batch_is_different():
    first, repeat, heldout = generate(100, 42), generate(100, 42), generate(100, 1042)
    for name in first.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(first, name), getattr(repeat, name))
    assert not np.array_equal(first.p, heldout.p)
    assert not first.p.flags.writeable


def test_perfect_and_blind_reviewers_at_generation_boundaries():
    perfect = generate(1000, 1, Costs(detection=1., false_rejection=0.))
    np.testing.assert_array_equal(perfect.reviewer_rejects, perfect.harmful)
    blind = generate(1000, 1, Costs(detection=0., false_rejection=0.))
    assert not blind.reviewer_rejects.any()


@pytest.mark.parametrize("value", [-1., float("nan"), float("inf"), True, "1"])
def test_invalid_threshold(value):
    with pytest.raises(ValueError):
        review_mask(fixture(), value)


@pytest.mark.parametrize("kwargs", [dict(review=-1), dict(safe_rejection=float("inf")),
                                   dict(detection=1.1), dict(false_rejection=-0.1)])
def test_invalid_costs(kwargs):
    with pytest.raises(ValueError):
        Costs(**kwargs)


@pytest.mark.parametrize("n,seed", [(0, 42), (True, 42), (10, -1), (10, True)])
def test_invalid_generation(n, seed):
    with pytest.raises(ValueError):
        generate(n, seed)


@pytest.mark.parametrize("changes", [dict(p=np.array([])), dict(p=np.array([2.]*4)),
                                    dict(impact=np.array([float("nan")]*4)),
                                    dict(harmful=np.array([1]*4))])
def test_invalid_batch(changes):
    with pytest.raises(ValueError):
        replace(fixture(), **changes)


def test_invalid_mask_and_empty_selection():
    with pytest.raises(ValueError):
        evaluate(fixture(), np.ones(4))
    with pytest.raises(ValueError):
        select_threshold(fixture(), ())


def test_zero_cost_perfect_review_eliminates_modeled_harm():
    batch = generate(1000, 42, Costs(review=0, detection=1, false_rejection=0))
    result = evaluate(batch, np.ones(1000, dtype=bool), Costs(review=0))
    assert result["cost_per_action"] == 0 and result["harmful_executions"] == 0
