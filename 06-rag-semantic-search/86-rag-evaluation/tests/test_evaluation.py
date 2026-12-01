"""Manual oracles, metric invariants, malformed annotations and actual CLI."""

from copy import deepcopy
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import from_scratch as core

spec = importlib.util.spec_from_file_location("day86_example", TOPIC / "example.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


@pytest.fixture
def inputs():
    return (json.loads((app.DATA / "corpus.json").read_text(encoding="utf-8")),
            app.read_jsonl(app.DATA / "golden_dataset.jsonl"),
            app.read_jsonl(app.DATA / "responses.jsonl"))


def test_manual_rank_oracles():
    assert core.precision_at_k([1, 0, 1, 0, 1]) == 3 / 5
    assert core.context_precision([1, 0, 1, 0, 1]) == pytest.approx(34 / 45)
    assert core.context_precision([0, 0, 0, 1, 1]) == pytest.approx(0.325)
    assert core.context_precision([1, 1, 0, 0, 0]) == 1
    assert core.coverage(["a", "b", "c"], ["a", "b", "c", "d"]) == 0.75


def test_all_small_rankings_and_nested_recall():
    required = ["a", "b", "c"]
    for permutation in itertools.permutations(["a", "b", "c", "x", "y"]):
        recalls = [core.coverage(list(permutation[:k]), required) for k in range(6)]
        assert recalls == sorted(recalls)
        assert recalls[-1] == 1
        labels = [int(doc in required) for doc in permutation]
        # Independent oracle: mean of hit ordinal / hit position.
        positions = [i for i, value in enumerate(labels, 1) if value]
        expected = sum(hit / rank for hit, rank in enumerate(positions, 1)) / 3
        assert core.context_precision(labels) == pytest.approx(expected)
        assert core.precision_at_k(labels) == 0.6


def test_empty_denominators_and_labels():
    assert core.precision_at_k([]) is None
    assert core.context_precision([]) == 0
    assert core.context_precision([0, 0]) == 0
    assert core.coverage([], []) is None
    assert core.coverage([], ["a"]) == 0
    assert core.faithfulness([]) is None
    labels = core.claim_labels(["a", "b", "c"], ["a"], ["b"])
    assert labels == ["supported", "contradicted", "insufficient"]
    assert core.faithfulness(labels) == 1 / 3
    with pytest.raises(ValueError, match="conflicting"):
        core.claim_labels(["a"], ["a"], ["a"])


@pytest.mark.parametrize("bad", [[True], [0.5], [-1], [2], "10", None])
def test_invalid_relevance(bad):
    with pytest.raises(ValueError):
        core.context_precision(bad)
    with pytest.raises(ValueError):
        core.precision_at_k(bad)


@pytest.mark.parametrize("bad", [["a", "a"], [""], [1], "a", None])
def test_invalid_ids(bad):
    with pytest.raises(ValueError):
        core.coverage(bad, ["a"])


def test_controlled_profiles(inputs):
    rows = {row["scenario_id"]: row for row in app.evaluate(*inputs)}
    metrics = {name: row["metrics"] for name, row in rows.items()}
    baseline, reranked = metrics["baseline"], metrics["reranked"]
    assert baseline["context_precision"] == pytest.approx(5 / 6)
    assert reranked["context_precision"] == 1
    for metric in ("precision_at_k", "context_recall_ids", "context_recall_claims", "faithfulness"):
        assert baseline[metric] == reranked[metric]
    assert baseline["context_recall_ids"] == 2 / 3
    assert baseline["context_recall_claims"] == 1
    assert metrics["missing_evidence"]["faithfulness"] == 1
    assert metrics["missing_evidence"]["context_recall_claims"] == 0.5
    assert metrics["incomplete_answer"]["context_recall_claims"] == 1
    assert metrics["incomplete_answer"]["answer_completeness"] == 0.5
    assert metrics["irrelevant_but_supported"]["faithfulness"] == 1
    assert metrics["irrelevant_but_supported"]["answer_completeness"] == 0
    assert metrics["unsupported_addition"]["faithfulness"] == 2 / 3
    assert rows["unsupported_addition"]["claim_labels"][-1] == "insufficient"
    assert metrics["faithful_to_archive"]["faithfulness"] == 1
    assert metrics["faithful_to_archive"]["answer_completeness"] == 0
    assert metrics["equivalent_evidence"]["context_recall_ids"] == 1 / 3
    assert metrics["equivalent_evidence"]["context_recall_claims"] == 1
    assert metrics["relevant_contradiction"]["answer_relevance_tfidf_proxy"] == pytest.approx(1)
    assert rows["relevant_contradiction"]["claim_labels"] == ["contradicted"]
    assert metrics["relevant_contradiction"]["faithfulness"] == 0
    assert metrics["correct_abstention"]["faithfulness"] is None
    assert metrics["correct_abstention"]["context_recall_ids"] is None
    assert metrics["correct_abstention"]["abstention_policy_match"] == 1
    assert metrics["unsupported_bonus"]["abstention_policy_match"] == 0
    assert metrics["false_refusal"]["abstention_policy_match"] == 0
    summary = app.summarize(list(rows.values()))
    assert summary["faithfulness"]["defined"] == 10
    assert summary["context_recall_ids"]["defined"] == 10
    assert summary["faithfulness"]["total"] == 12


def test_proxy_empty_and_oov():
    vectorizer = TfidfVectorizer().fit(["remote work requires approval", "office Brazil"])
    assert app.relevance_proxy("remote work", ["remote work"], vectorizer) == pytest.approx(1)
    assert app.relevance_proxy("remote work", [], vectorizer) is None
    assert app.relevance_proxy("xyzzy", ["remote work"], vectorizer) is None
    assert app.relevance_proxy("remote work", ["xyzzy"], vectorizer) is None


@pytest.mark.parametrize("mutation", ["duplicate", "unknown_doc", "unknown_claim", "version", "abstain", "gold", "missing", "question"])
def test_malformed_fixture(inputs, mutation):
    corpus, golden, responses = deepcopy(inputs)
    if mutation == "duplicate":
        responses[0]["retrieved_ids"] *= 2
    elif mutation == "unknown_doc":
        responses[0]["retrieved_ids"] = ["missing"]
    elif mutation == "unknown_claim":
        responses[0]["claim_ids"] = ["missing"]
    elif mutation == "version":
        golden[0]["corpus_version"] = "v0"
    elif mutation == "abstain":
        responses[0]["abstained"] = True
    elif mutation == "gold":
        golden[0]["relevant_ids"] = ["office"]
    elif mutation == "missing":
        del responses[0]["answer"]
    else:
        responses[0]["question_id"] = "missing"
    with pytest.raises(ValueError):
        app.evaluate(corpus, golden, responses)


def test_jsonl_errors(tmp_path):
    path = tmp_path / "bad.jsonl"
    for text in ("", "[]\n", "{broken}\n"):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            app.read_jsonl(path)


def test_actual_cli_from_other_directory_and_append_only_reports(tmp_path):
    command = [sys.executable, str(TOPIC / "example.py"), "--output-dir", str(tmp_path / "reports")]
    for _ in range(2):
        run = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True, check=True)
        assert "Synthetic diagnostic saved" in run.stdout
    reports = sorted((tmp_path / "reports").glob("*.json"))
    assert len(reports) == 2
    first, second = [json.loads(path.read_text(encoding="utf-8")) for path in reports]
    assert first["results"] == second["results"]
    assert len(first["results"]) == 12
    assert first["synthetic"] is True
    assert len(first["input_sha256"]) == 3
    assert len(first["code_sha256"]) == 2
    assert first["created_utc"] != second["created_utc"]
