from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))

from example import Outcome, Policy, Task, comparison_policies, evaluate, make_workload, simulate
from from_scratch import Rates, expected_cascade_cost

EASY = Task(False, False, True, 0.1, 0.5, 0.9)


def test_bill_separates_cached_input_uncached_input_and_output():
    rates = Rates(500, 50, 2_000)
    assert rates.charge(10, 2) == 9_000
    assert rates.charge(10, 2, 4) == 7_200
    assert rates.charge(10, 2, 10) == 4_500


@pytest.mark.parametrize("usage", [(-1, 0, 0), (1, -1, 0), (1, 0, -1), (1, 0, 2), (True, 0, 0), (1, 1.5, 0)])
def test_bill_rejects_invalid_usage(usage):
    with pytest.raises(ValueError):
        Rates(500, 50, 2_000).charge(*usage)


@pytest.mark.parametrize("prices", [(-1, 0, 1), (1, 2, 3), (1, 0, float("inf"))])
def test_rates_reject_invalid_prices(prices):
    with pytest.raises(ValueError):
        Rates(*prices)


def test_fixed_cost_cascade_at_both_endpoints_and_break_even():
    assert expected_cascade_cost(4, 1, 20, 0) == 5
    assert expected_cascade_cost(4, 1, 20, 0.75) == 20
    assert expected_cascade_cost(4, 1, 20, 1) == 25


@pytest.mark.parametrize("args", [(-1, 0, 1, 0), (1, float("inf"), 1, 0), (1, 0, 1, -0.1), (1, 0, 1, float("nan"))])
def test_fixed_cost_cascade_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        expected_cascade_cost(*args)


def test_prefix_hit_changes_only_cost_and_needs_an_eligible_prefix():
    plain = Policy("direct")
    cached = replace(plain, cache=True)
    assert simulate(EASY, cached) == Outcome(7_560_000, True, 1)
    miss = replace(EASY, prefix_draw=0.60)
    assert simulate(miss, cached) == simulate(miss, plain) == Outcome(11_880_000, True, 1)


def test_batch_price_is_offline_only_and_does_not_stack_with_cache():
    batch = Policy("batch", batch=True)
    both = replace(batch, cache=True)
    offline = replace(EASY, offline=True)
    assert simulate(offline, both) == simulate(offline, batch) == Outcome(5_940_000, True, 1)
    assert simulate(EASY, batch) == simulate(EASY, Policy("direct"))


def test_token_budget_can_remove_evidence_and_preserves_prefix_coverage():
    task = replace(EASY, quality_draw=0.9)
    full = Policy("full", cache=True)
    trimmed = replace(full, trim=True)
    assert simulate(task, full).correct is True
    assert simulate(task, trimmed) == Outcome(3_960_000, False, 1)
    assert simulate(replace(task, evidence_dependent=False), trimmed).correct is True


def test_router_sends_hard_tasks_directly_to_premium():
    hard = replace(EASY, hard=True)
    assert simulate(hard, Policy("cascade", route=True, cascade=True)) == Outcome(13_320_000, True, 1)


def test_fallback_includes_all_charges_and_uses_uncached_premium_input():
    task = replace(EASY, quality_draw=0.95, validator_draw=0.1)
    routed = Policy("small", route=True, cache=True)
    assert simulate(task, routed) == Outcome(1_260_000, False, 1)
    assert simulate(task, replace(routed, cascade=True)) == Outcome(13_340_000, True, 2, fallback=True)


def test_validator_can_accept_wrong_answers_and_reject_correct_ones():
    policy = Policy("cascade", route=True, cascade=True)
    false_accept = replace(EASY, quality_draw=0.95, validator_draw=0.9)
    false_reject = replace(EASY, validator_draw=0.01)
    assert simulate(false_accept, policy) == Outcome(2_180_000, False, 1)
    assert simulate(false_reject, policy) == Outcome(14_060_000, True, 2, fallback=True)


def test_reservation_blocks_calls_and_counts_costs_already_incurred():
    task = replace(EASY, quality_draw=0.95, validator_draw=0.1)
    policy = Policy("cascade", route=True, cascade=True, cap=2_724_000)
    assert simulate(task, policy) == Outcome(2_180_000, None, 1)
    assert simulate(task, replace(policy, cap=2_723_999, cache=True)) == Outcome(0, None, 0)
    assert simulate(task, replace(policy, cap=17_324_000)) == Outcome(14_060_000, True, 2, fallback=True)
    assert simulate(task, replace(policy, cap=17_323_999)) == Outcome(2_180_000, None, 1)


def test_cost_per_success_uses_all_spend_and_is_undefined_without_successes():
    wrong = replace(EASY, quality_draw=0.999)
    policy = Policy("direct")
    assert evaluate([wrong], policy).cost_per_success is None
    summary = evaluate([wrong, EASY], policy)
    assert summary.cost_per_success == pytest.approx(0.02376)
    assert summary.tasks == summary.successes + summary.wrong + summary.blocked


def test_paired_workload_is_reproducible_and_never_exceeds_each_task_cap():
    workload = make_workload(100, 42)
    assert workload == make_workload(100, 42)
    assert workload != make_workload(100, 43)
    for policy in comparison_policies():
        assert all(simulate(task, policy).cost <= policy.cap for task in workload)
        summary = evaluate(workload, policy)
        assert summary.tasks == summary.successes + summary.wrong + summary.blocked


def test_empty_workload_and_inconsistent_policy_fail_explicitly():
    with pytest.raises(ValueError, match="positive"):
        make_workload(0, 42)
    with pytest.raises(ValueError, match="seed"):
        make_workload(1, -1)
    with pytest.raises(ValueError, match="at least one"):
        evaluate([], Policy("direct"))
    with pytest.raises(ValueError, match="routing"):
        Policy("cascade", cascade=True)
    with pytest.raises(ValueError, match="cap"):
        Policy("invalid", cap=-1)


def test_example_cli_can_run_from_another_directory(tmp_path):
    command = [sys.executable, str(TOPIC / "example.py"), "--tasks", "12", "--seed", "9"]
    completed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "tasks=12 seed=9" in completed.stdout
    assert "Combined, tight cap" in completed.stdout
    assert not list(tmp_path.iterdir())
