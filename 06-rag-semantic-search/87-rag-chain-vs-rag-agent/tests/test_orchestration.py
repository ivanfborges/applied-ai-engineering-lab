"""Shared retrieval, independent coverage oracles, termination and CLI contracts."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import example as app


@pytest.fixture
def retriever():
    return app.Retriever()


def test_shared_retrieval_and_wider_fixed_baseline(retriever):
    request = app.REQUESTS[2]
    narrow = app.run_chain(request, retriever, k=1)
    wide = app.run_chain(request, retriever, k=2)
    adaptive = app.run_adaptive(request, retriever)
    assert narrow["topic_coverage"] == 0.5
    assert narrow["status"] == "abstain"
    assert wide["topic_coverage"] == adaptive["topic_coverage"] == 1
    assert wide["retrieval_calls"] == 1
    assert adaptive["retrieval_calls"] == 2
    assert {doc["id"] for doc in wide["evidence"]} == {"D1", "D2"}
    assert {doc["id"] for doc in adaptive["evidence"]} == {"D1", "D2"}
    assert "[D1]" in wide["response"] and "[D2]" in wide["response"]


def test_observation_changes_next_action(retriever):
    request = app.REQUESTS[2]
    first = app.decide(request, app.State())
    assert first == app.Action("search", request.question)
    second = app.decide(request, app.State((app.DOCUMENTS[0],), ("previous search",)))
    assert second == app.Action("search", "rollover")
    alternate = app.decide(request, app.State((app.DOCUMENTS[1],), ("previous search",)))
    assert alternate == app.Action("search", "vacation allowance")


def test_greeting_skip_is_also_a_fixed_route(retriever):
    request = app.REQUESTS[0]
    chain = app.run_chain(request, retriever)
    routed = app.run_chain(request, retriever, route_greeting=True)
    adaptive = app.run_adaptive(request, retriever, max_calls=0)
    assert chain["retrieval_calls"] == 1
    assert routed["retrieval_calls"] == adaptive["retrieval_calls"] == 0
    assert chain["response"] == routed["response"] == adaptive["response"]
    assert adaptive["topic_coverage"] is None


@pytest.mark.parametrize("index", [1, 3, 4])
def test_single_unsupported_and_mixed_requirements(index, retriever):
    result = app.run_adaptive(app.REQUESTS[index], retriever)
    if index == 1:
        assert result["status"] == "covered" and result["retrieval_calls"] == 1
    else:
        assert result["status"] == "abstain" and "salary" in result["missing_topics"]
        assert result["response"].startswith("Abstain:")
        assert result["topic_coverage"] == (0 if index == 3 else 0.5)


@pytest.mark.parametrize("budget", range(6))
def test_all_requests_respect_budget_and_unique_evidence(budget, retriever):
    for request in app.REQUESTS:
        result = app.run_adaptive(request, retriever, max_calls=budget)
        assert result["retrieval_calls"] <= budget
        searches = [event for event in result["trace"] if event["action"] == "search"]
        assert len(searches) == result["retrieval_calls"]
        ids = [doc["id"] for doc in result["evidence"]]
        assert len(ids) == len(set(ids))
        assert result["trace"][-1]["action"] == "finish"
    multi = app.run_adaptive(app.REQUESTS[2], retriever, max_calls=budget)
    assert multi["topic_coverage"] == (0 if budget == 0 else 0.5 if budget == 1 else 1)


def test_repeated_queries_are_stopped_before_execution(retriever):
    request = app.REQUESTS[2]
    count = 0

    def repeat(_request, _state):
        nonlocal count
        count += 1
        return app.Action("search", "  VACATION allowance  " if count == 1 else "vacation ALLOWANCE")

    result = app.run_adaptive(request, retriever, max_calls=20, policy=repeat)
    assert result["reason"] == "repeated_query"
    assert result["retrieval_calls"] == 1 and count == 2


def test_no_new_documents_stops_loop(retriever):
    queries = iter(["vacation allowance", "annual vacation allowance"])
    result = app.run_adaptive(app.REQUESTS[2], retriever, max_calls=10,
                              policy=lambda *_: app.Action("search", next(queries)))
    assert result["reason"] == "no_new_documents"
    assert result["retrieval_calls"] == 2


def test_premature_answer_is_blocked(retriever):
    result = app.run_adaptive(app.REQUESTS[2], retriever,
                              policy=lambda *_: app.Action("answer"))
    assert result["reason"] == "premature_answer_blocked"
    assert result["status"] == "abstain" and result["retrieval_calls"] == 0


def test_explicit_abstention_is_respected_after_retrieval(retriever):
    def decline(request, state):
        return app.Action("abstain") if state.queries else app.Action("search", request.question)

    result = app.run_adaptive(app.REQUESTS[1], retriever, policy=decline)
    assert result["topic_coverage"] == 1
    assert result["status"] == "abstain" and result["reason"] == "policy_abstain"


@pytest.mark.parametrize("action", [app.Action("delete"), app.Action("search", " "),
                                    app.Action("search", None), {"kind": "search"}])
def test_invalid_policy_output_is_rejected(action, retriever):
    with pytest.raises(ValueError):
        app.run_adaptive(app.REQUESTS[2], retriever, policy=lambda *_: action)


@pytest.mark.parametrize("value", [-1, True, 1.5, "2"])
def test_invalid_budgets(value, retriever):
    with pytest.raises(ValueError):
        app.run_adaptive(app.REQUESTS[1], retriever, max_calls=value)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_top_k(value, retriever):
    for runner in (app.run_chain, app.run_adaptive):
        with pytest.raises(ValueError):
            runner(app.REQUESTS[1], retriever, k=value)


def test_zero_similarity_ties_and_large_k(retriever):
    assert retriever.search("quasarxyz", k=99) == ()
    twins = app.Retriever((app.Document("B", "topic", "same text"),
                           app.Document("A", "topic", "same text")))
    assert [doc.id for doc in twins.search("topic", k=99)] == ["A", "B"]
    with pytest.raises(ValueError):
        retriever.search(" ")


def test_invalid_corpus_and_unknown_requirements(retriever):
    for docs in ((), (app.DOCUMENTS[0], app.DOCUMENTS[0]),
                 (replace(app.DOCUMENTS[0], text=" "),)):
        with pytest.raises(ValueError):
            app.Retriever(docs)
    request = app.Request("unknown", "Tell me something", ())
    result = app.run_adaptive(request, retriever)
    assert result["status"] == "abstain" and result["topic_coverage"] is None
    with pytest.raises(ValueError):
        app.Request("bad", "Hello", ("salary",), greeting=True)


def test_topic_coverage_cannot_detect_conflicting_values(retriever):
    conflict = app.Document("D5", "vacation allowance", "Employees receive 20 vacation days annually.")
    changed = app.Retriever(app.DOCUMENTS + (conflict,))
    result = app.run_chain(app.REQUESTS[1], changed, k=5)
    assert result["topic_coverage"] == 1 and result["status"] == "covered"
    assert "30 vacation days" in result["response"] and "20 vacation days" in result["response"]


def test_report_is_deterministic_except_timestamp():
    first, second = app.diagnostic(), app.diagnostic()
    first.pop("created_at_utc")
    second.pop("created_at_utc")
    assert first == second
    assert len(first["rows"]) == 35
    json.dumps(first, allow_nan=False)


def test_cli_from_other_working_directory(tmp_path):
    run = subprocess.run([sys.executable, str(TOPIC / "example.py")], cwd=tmp_path,
                         text=True, capture_output=True, check=True)
    assert "chain_k2" in run.stdout and "adaptive_b2" in run.stdout
    assert "incompatible quotes remain" in run.stdout
    assert not list(tmp_path.iterdir())
