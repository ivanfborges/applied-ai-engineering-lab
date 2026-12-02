"""Independent probability, utility and finite-MDP checks for the visual lab."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab_models as m


def test_bayesian_normalization_and_independent_hand_calculation():
    posterior = m.bayes([.4, .4, .2], [.1, .7, .4])
    np.testing.assert_allclose(posterior, [.1, .7, .2])
    for rec in m.belief_sequence():
        assert np.all(np.array(rec["belief"]) >= 0)
        assert sum(rec["belief"]) == pytest.approx(1)
    assert m.belief_sequence()[-1]["belief"][2] > .9
    assert m.belief_sequence()[3]["belief"][2] == pytest.approx(8 / 9)
    assert m.belief_sequence()[3]["action"] == 'request another observation'
    assert m.belief_sequence()[-1]["action"] == 'finish'


@pytest.mark.parametrize("prior,likelihood", [([.5, .6], [.2, .3]), ([1, 0], [0, 1]),
                                                    ([1, 0], [float('nan'), .3]), ([1], [.1, .2])])
def test_invalid_beliefs(prior, likelihood):
    with pytest.raises(ValueError):
        m.bayes(prior, likelihood)


def test_reliability_formula_and_seeded_simulation():
    assert m.reliability(.95, 10) == pytest.approx(.5987369392383787)
    np.testing.assert_allclose(m.reliability([0, 1, .5], [5, 50, 0]), [0, 1, 1])
    first = m.reliability_experiment(20_000)
    assert first == m.reliability_experiment(20_000)
    # Distributional tolerance protects formula/experiment consistency without exact RNG coupling.
    assert all(abs(row["frequency"] - row["theoretical"]) < 6 * row["standard_error"] + .001
               for row in first)


@pytest.mark.parametrize("p,n", [(-.1, 2), (1.1, 2), (.9, -1), (.9, 1.5), (float('nan'), 1)])
def test_invalid_reliability(p, n):
    with pytest.raises(ValueError):
        m.reliability(p, n)


def test_utility_scores_and_pareto():
    assert m.utility([.9, .5, .4, .2], [.5, .3, .2]) == pytest.approx(.49)
    np.testing.assert_allclose(m.scores([2, 4], [.9, .6]), [.45, .15])
    np.testing.assert_array_equal(m.pareto_mask([[.8, .2, .2, .1], [.7, .3, .3, .2]]), [True, False])
    assert np.argmax(m.utility(m.ASSUMPTIONS, [0, 0, 0])) != np.argmax(m.utility(m.ASSUMPTIONS, [1, 1, 1]))
    with pytest.raises(ValueError):
        m.scores([0], [.8])
    with pytest.raises(ValueError):
        m.utility([.8, .2, .2, .1], [-1, 0, 0])


def test_mdp_probabilities_rewards_and_exact_values():
    for actions in m.MDP.values():
        for outcomes in actions.values():
            assert sum(row[0] for row in outcomes) == pytest.approx(1)
            assert all(0 <= p <= 1 and cost >= 0 for p, _, _, cost in outcomes)
    greedy, future = m.solve_mdp(greedy=True), m.solve_mdp()
    assert greedy["policy"]["Start"] == "primary"
    assert future["policy"]["Start"] == "alternative"
    # Expected values include the separate successful finish reward discounted one more step.
    assert greedy["values"]["Start"] == pytest.approx(1 + .9 * (.4 * (6 + .9) + .6 * -4))
    assert future["values"]["Start"] == pytest.approx(-2 + .9 * (.95 * (10 + .9) + .05 * -4))
    for greedy_mode in (True, False):
        episode = m.mdp_episode(greedy_mode)
        assert episode["discounted_return"] == pytest.approx(sum(.9 ** i * e["reward"] for i, e in enumerate(episode["trace"])))
        for e in episode["trace"]:
            assert e["next_state"] in {o[1] for o in m.MDP[e["state"]][e["action"]]}
