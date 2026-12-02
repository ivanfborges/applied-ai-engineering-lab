"""Important runtime/evaluation boundaries and independent arithmetic oracles."""
from dataclasses import replace
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import simulation as sim
import lab_evaluation as ev


@pytest.fixture
def backend():
    return sim.Backend(sim.corpus())


def test_shared_backend_and_extract_builder(backend):
    calls = []
    search = backend.search
    def spy(question, k):
        calls.append(id(backend))
        return search(question, k)
    backend.search = spy
    for architecture in sim.ARCHITECTURES:
        result = sim.run(ev.CASES[2]["question"], backend, sim.Config(architecture))
        assert result["response"] == sim.build_response(result["status"], result["evidence_ids"], backend)
    assert calls and set(calls) == {id(backend)}


def test_labels_not_runtime_inputs(backend, monkeypatch):
    assert tuple(inspect.signature(sim.run).parameters) == ("question", "backend", "config")
    source = inspect.getsource(sim)
    assert "import lab_evaluation" not in source and "from lab_evaluation" not in source
    result = sim.run("What is the vacation allowance?", backend, sim.Config())
    monkeypatch.setattr(ev, "SUPPORT", {})
    monkeypatch.setattr(ev, "CASES", ())
    rerun = sim.run("What is the vacation allowance?", backend, sim.Config())
    assert ev.deterministic_digest([result]) == ev.deterministic_digest([rerun])


@pytest.mark.parametrize("architecture", sim.ARCHITECTURES)
@pytest.mark.parametrize("budget", [0, 1, 2, 4])
def test_budgets_and_finite_trajectories(backend, architecture, budget):
    result = sim.run(ev.CASES[7]["question"], backend,
                     sim.Config(architecture, max_calls=budget, max_documents=3))
    assert result["retrieval_calls"] <= budget
    assert result["returned_documents"] <= 3
    assert len(result["trace"]) < 300
    for event in result["trace"]:
        assert event["state"]["remaining_calls"] >= 0
        assert event["state"]["remaining_documents"] >= 0
        assert 0 <= event["state"]["remaining_steps"] <= result["config"]["max_steps"]
        assert event["local_event_ms"] >= 0
    assert result["trace"][-1]["termination_reason"]


def test_greeting_route_and_initial_policy_overhead(backend):
    for architecture in sim.ARCHITECTURES:
        result = sim.run("Hello!", backend, sim.Config(architecture))
        assert result["retrieval_calls"] == (1 if architecture == "Fixed" else 0)
        assert result["status"] == "greeting"
        if architecture == "Adaptive":
            assert result["controller_decisions"] == 1
            assert result["modeled_ms"] == 600
    assert sim.latency_model(0, 0)["total"] == 1400
    assert sim.latency_model(0, 0, router=True)["total"] == 800


def test_multihop_observations_drive_reference_following(backend):
    case = next(c for c in ev.CASES if c["id"] == "multihop")
    result = sim.run(case["question"], backend, sim.Config())
    assert result["evidence_ids"] == ["R11", "R12", "R13"]
    assert result["status"] == "answer" and ev.score(result, case, backend, False)["fact_coverage"] == 1
    refs = [event for event in result["trace"] if event["action"] == "follow_reference"]
    assert [event["query"] for event in refs] == ["R12", "R13"]
    assert all(event["scores"] == [None] for event in refs)


def test_wider_fixed_path_is_not_handicapped(backend):
    case = next(c for c in ev.CASES if c["id"] == "multi")
    fixed = sim.run(case["question"], backend, sim.Config("Fixed", top_k=4))
    adaptive = sim.run(case["question"], backend, sim.Config())
    assert ev.score(fixed, case, backend, False)["fact_coverage"] == 1
    assert ev.score(adaptive, case, backend, False)["fact_coverage"] == 1
    assert fixed["retrieval_calls"] == 1 < adaptive["retrieval_calls"]


def test_unsupported_abstains_in_all_paths(backend):
    for architecture in sim.ARCHITECTURES:
        result = sim.run("What is the salary policy?", backend, sim.Config(architecture))
        assert result["status"] == "abstain"


def test_repeated_queries_and_cycles_are_bounded(backend):
    result = sim.run(ev.CASES[7]["question"], backend,
                     sim.Config(reliability=0, error_mode="repeat", max_calls=100))
    assert result["termination_reason"] == "repeated_query"
    assert result["retrieval_calls"] == 1
    result = sim.run(ev.CASES[7]["question"], backend,
                     sim.Config(reliability=0, error_mode="wrong_tool", max_steps=3))
    assert result["termination_reason"] == "step_budget"
    assert result["controller_errors"] == 3


def test_conflicts_not_resolved_and_history_excluded():
    backend = sim.Backend(sim.corpus(conflicts=True))
    state = sim.inspect_evidence(["H00", "H01"], backend, ("vacation_days",))
    assert state["claims"]["vacation_days"] == ["30"] and not state["conflicts"]
    question = next(c["question"] for c in ev.CASES if c["id"] == "conflict")
    for architecture in sim.ARCHITECTURES:
        result = sim.run(question, backend, sim.Config(architecture, top_k=4))
        assert result["status"] == "abstain" and result["termination_reason"] == "conflict"
    unsafe = sim.run(question, backend, sim.Config(top_k=4, reliability=0,
                      error_mode="topic_only", recovery=False))
    assert unsafe["status"] == "answer" and unsafe["inspection"]["conflicts"] == ["vacation_days"]


@pytest.mark.parametrize("case_id", ["simple", "multi", "conflict"])
def test_unseen_conflict_is_not_scored_as_resolved(case_id):
    backend = sim.Backend(sim.corpus(conflicts=True))
    case = next(c for c in ev.CASES if c["id"] == case_id)
    # Independent evaluation knows the current corpus has incompatible values,
    # even when a narrow retriever/controller only observes the approved one.
    result = sim.run(case["question"], backend, sim.Config("Fixed", top_k=4))
    hidden_conflict = {**result, "status": "answer", "evidence_ids": ["H01", "H02"]}
    metric = ev.score(hidden_conflict, case, backend, True)
    assert metric["fact_coverage"] == 1
    assert metric["abstention_expected"] == 1
    assert metric["task_success"] == 0
    assert ev.score({**hidden_conflict, "status": "abstain"}, case, backend, True)["task_success"] == 1


def test_conflict_does_not_change_independent_remote_work_labels():
    backend = sim.Backend(sim.corpus(conflicts=True))
    case = next(c for c in ev.CASES if c["id"] == "remote")
    result = sim.run(case["question"], backend, sim.Config("Fixed", top_k=4))
    metric = ev.score(result, case, backend, True)
    assert metric["abstention_expected"] == 0 and metric["task_success"] == 1


def test_manual_fact_precision_recall_and_empty_oracles():
    metrics = ev.fact_metrics(["H01", "H01", "I01"], {"vacation_days": "30", "rollover_days": "5"})
    assert metrics["fact_coverage"] == metrics["evidence_recall"] == .5
    assert metrics["evidence_precision"] == .5
    assert ev.fact_metrics([], {}) == {"fact_coverage": None, "evidence_recall": None,
                                      "evidence_precision": None, "supported_facts": [], "missing_facts": []}
    assert ev.fact_metrics(["N02"], {"vacation_days": "30"})["evidence_recall"] == 1
    assert ev.fact_metrics(["H00", "C01"], {"vacation_days": "30"})["fact_coverage"] == 0


def test_latency_units_parallelism_and_utility_oracles():
    sequential = sim.latency_model(3, 4, 100, 500, 1000)
    parallel = sim.latency_model(3, 4, 100, 500, 1000, parallel=True)
    assert sequential["total"] == 3300 and parallel["total"] == 3100
    assert sim.latency_model(3, 4, max_steps=1)["budget_exhausted"]
    assert sim.utility(1, .1, 2, .2, (2, .1, .5)) == pytest.approx(.5)
    assert sim.pareto_mask([1, 2, 2, 1], [1, 2, .5, 1], [.8, .7, 1, .8]).tolist() == [True, False, True, True]
    with pytest.raises(ValueError):
        sim.latency_model(retrieval_ms=-1)


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"max_calls": -1}, {"max_steps": 0},
                                    {"reliability": np.nan}, {"reliability": 1.1}, {"architecture": "LLM"}])
def test_invalid_configs(kwargs):
    with pytest.raises(ValueError):
        sim.Config(**kwargs)


def test_seed_reproduces_fault_trajectories():
    a, at = ev.failure_experiment(42, 2)
    b, bt = ev.failure_experiment(42, 2)
    assert ev.deterministic_digest(at) == ev.deterministic_digest(bt)
    assert a.drop(columns="local_ms").equals(b.drop(columns="local_ms"))
    assert len(a) == 20
    json.dumps(at, allow_nan=False)
