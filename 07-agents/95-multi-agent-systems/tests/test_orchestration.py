"""Acceptance, delegation contracts and bounded synthetic failure paths."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example import (Candidate, RATE_BPS, SOURCE, Task, WorkerUnavailable,
                     calculation_worker, critique, penalty_cents,
                     research_worker, route, supervise)


TASK = Task("task-1", "Calculate charge", "calculation", 100_000)


def test_research_only_does_not_dispatch_calculation():
    def forbidden(*args):
        pytest.fail("research requests must not dispatch a calculation")
    result = supervise(Task("q", "Research policy", "research"), calculation=forbidden)
    assert result.status == "accepted" and result.calls == 1
    assert result.output.role == "research"


def test_rejection_then_repair_passes_only_approved_policy():
    seen = []
    def worker(task, evidence, feedback):
        assert critique(task, "research", evidence, None).accepted
        seen.append(feedback)
        return calculation_worker(task, evidence, feedback)
    result = supervise(TASK, calculation=worker)
    assert result.status == "accepted" and result.calls == 3
    assert [event.verdict.accepted for event in result.history] == [True, False, True]
    assert seen[0] == () and seen[1]
    assert result.output.penalty_cents == 10_000
    assert result.history[1].candidate.penalty_cents == 15_000


@pytest.mark.parametrize("query,kind,status", [
    ("Compute charge", "calculation", "unroutable"),
    ("Research policy", "calculation", "route_mismatch"),
    ("Calculate charge", "research", "route_mismatch"),
])
def test_failed_routing_makes_zero_worker_calls(query, kind, status):
    def forbidden(*args):
        pytest.fail("invalid route must not dispatch")
    result = supervise(Task("q", query, kind), research=forbidden, calculation=forbidden)
    assert (result.status, result.calls, result.history, result.output) == (status, 0, (), None)


@pytest.mark.parametrize("query,expected", [
    ("CALCULATE a policy charge", "calculation"),
    ("Research policy", "research"), ("recalculate charge", None),
])
def test_router_word_boundaries_and_precedence(query, expected):
    assert route(replace(TASK, query=query)) == expected


@pytest.mark.parametrize("calls,status,used", [
    (0, "call_budget_exhausted", 0), (1, "call_budget_exhausted", 1),
    (2, "call_budget_exhausted", 2), (3, "accepted", 3),
])
def test_global_call_budget_includes_failed_candidates(calls, status, used):
    result = supervise(TASK, max_calls=calls)
    assert (result.status, result.calls) == (status, used)
    assert (result.output is not None) == (status == "accepted")


def test_attempt_budget_does_not_leak_partial_research_as_final_output():
    result = supervise(TASK, max_attempts=1)
    assert result.status == "attempt_budget_exhausted" and result.calls == 2
    assert result.output is None and result.history[0].verdict.accepted


def test_repeated_wrong_candidate_stops_early():
    def stuck(task, evidence, feedback):
        return calculation_worker(task, evidence, ())
    result = supervise(TASK, calculation=stuck, max_calls=20, max_attempts=10)
    assert result.status == "repeated_candidate" and result.calls == 3
    assert result.output is None


def test_rejected_research_never_reaches_calculation():
    def wrong(task, evidence, feedback):
        return Candidate(task.task_id, "research", "untrusted-source", RATE_BPS)
    def forbidden(*args):
        pytest.fail("unapproved policy must not reach calculation")
    result = supervise(TASK, research=wrong, calculation=forbidden)
    assert result.status == "repeated_candidate"
    assert all(event.role == "research" for event in result.history)


def test_expected_worker_failure_is_counted_and_bounded():
    def unavailable(*args):
        raise WorkerUnavailable("injected outage")
    result = supervise(TASK, research=unavailable)
    assert result.status == "attempt_budget_exhausted" and result.calls == 2
    assert all(event.candidate is None for event in result.history)
    assert result.output is None


def test_transient_failure_can_recover_with_remaining_budget():
    def transient(task, evidence, feedback):
        if not feedback:
            raise WorkerUnavailable()
        return research_worker(task, evidence, feedback)
    result = supervise(TASK, research=transient)
    assert result.status == "accepted" and result.calls == 4


def test_programming_error_is_not_mislabeled_as_dependency_failure():
    def broken(*args):
        raise RuntimeError("programming defect")
    with pytest.raises(RuntimeError, match="programming defect"):
        supervise(TASK, research=broken)


@pytest.mark.parametrize("change", [
    {"task_id": "other"}, {"role": "research"}, {"source_id": "other"},
    {"rate_bps": 1500}, {"amount_cents": 99}, {"penalty_cents": 15_000},
])
def test_critic_rejects_unbound_or_wrong_results(change):
    evidence = research_worker(TASK, None, ())
    correct = Candidate(TASK.task_id, "calculation", SOURCE, RATE_BPS, 100_000, 10_000)
    assert not critique(TASK, "calculation", replace(correct, **change), evidence).accepted


def test_calculation_requires_evidence_even_with_correct_arithmetic():
    candidate = Candidate(TASK.task_id, "calculation", SOURCE, RATE_BPS, 100_000, 10_000)
    assert not critique(TASK, "calculation", candidate, None).accepted
    assert not critique(TASK, "calculation", candidate,
                        Candidate("other", "research", SOURCE, RATE_BPS)).accepted


@pytest.mark.parametrize("amount,rate,expected", [(0, 1000, 0), (5, 1000, 1),
                                                (4, 1000, 0), (101, 10_000, 101)])
def test_integer_rounding(amount, rate, expected):
    assert penalty_cents(amount, rate) == expected


@pytest.mark.parametrize("settings", [{"max_calls": -1}, {"max_calls": True},
                                     {"max_attempts": 0}, {"max_attempts": 1.5}])
def test_invalid_budgets(settings):
    with pytest.raises(ValueError):
        supervise(TASK, **settings)


@pytest.mark.parametrize("change", [{"task_id": ""}, {"query": " "},
                                   {"kind": "other"}, {"amount_cents": True},
                                   {"amount_cents": -1}, {"amount_cents": 1.5}])
def test_invalid_task(change):
    with pytest.raises(ValueError):
        replace(TASK, **change)


def test_invalid_worker_envelope_fails_explicitly():
    with pytest.raises(ValueError, match="Candidate"):
        supervise(TASK, research=lambda *args: {"accepted": True})
    with pytest.raises(ValueError):
        Candidate("q", "research", SOURCE, True)
    with pytest.raises(ValueError):
        Candidate([], "research", SOURCE, RATE_BPS)
    with pytest.raises(ValueError):
        penalty_cents(100, 10_001)


def test_run_state_is_immutable_and_isolated():
    first = supervise(TASK)
    assert first == supervise(TASK)
    with pytest.raises(FrozenInstanceError):
        first.history[0].candidate.rate_bps = 1500
