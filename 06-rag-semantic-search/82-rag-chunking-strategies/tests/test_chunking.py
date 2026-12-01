"""Coverage invariants, independent metric oracles and offline integration checks."""

from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from sklearn.metrics.pairwise import cosine_similarity


TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import from_scratch as core

spec = importlib.util.spec_from_file_location("day82_example", TOPIC / "example.py")
app = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = app
spec.loader.exec_module(app)


def test_windows_exhaustive_small_lengths_and_exact_count():
    for length in range(60):
        for size in range(1, 12):
            for overlap in range(size):
                windows = core.window_ranges(length, size, overlap)
                expected = max(1, 1 + math.ceil((length - size) / (size - overlap))) if length else 0
                assert len(windows) == expected
                assert {i for a, b in windows for i in range(a, b)} == set(range(length))
                assert all(0 <= a < b <= length and b - a <= size for a, b in windows)
                assert all(b - c == overlap for (_, b), (c, _) in zip(windows, windows[1:]))
                assert not windows or windows[-1][1] == length


@pytest.mark.parametrize("args", [(-1, 4, 0), (1, 0, 0), (1, 3, 3),
                                     (1, 3, -1), (1, 3, 1.5), (True, 3, 0),
                                     (1, True, 0), (1, 3, False)])
def test_invalid_window_arguments(args):
    with pytest.raises(ValueError):
        core.window_ranges(*args)


def test_boundary_distances_agree_with_independent_sklearn_cosine():
    vectors = np.array([[3, 4], [0, 0], [-3, -4], [4, 3], [3, 4]])
    oracle = 1 - np.diag(cosine_similarity(vectors[:-1], vectors[1:]))
    assert_allclose(core.adjacent_distances(vectors), oracle, atol=1e-15)
    assert_allclose(core.adjacent_distances([[1e300, 1e300], [1, 1]]), [0], atol=1e-15)


@pytest.mark.parametrize("vectors", [[], [[np.nan]], [[np.inf]], [1, 2], [[]]])
def test_invalid_vectors(vectors):
    with pytest.raises(ValueError):
        core.adjacent_distances(vectors)


def test_boundaries_strict_threshold_size_cap_and_short_tail():
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0]])
    assert core.boundary_ranges(vectors, 0.5) == [(0, 2), (2, 4), (4, 5)]
    assert core.boundary_ranges(vectors, 1.0, 2, 2) == [(0, 2), (2, 4), (4, 5)]
    assert core.boundary_ranges([[0, 0]]) == [(0, 1)]
    assert core.boundary_ranges([[0, 0], [0, 0]], 1.0) == [(0, 2)]


@pytest.mark.parametrize("kwargs", [dict(threshold=-0.1), dict(threshold=2.1),
    dict(threshold=np.nan), dict(threshold=np.inf), dict(threshold=True),
    dict(min_units=0), dict(min_units=3, max_units=2), dict(max_units=1.5)])
def test_invalid_boundary_arguments(kwargs):
    with pytest.raises(ValueError):
        core.boundary_ranges([[1, 0]], **kwargs)


@pytest.mark.parametrize("name,strategy,size,overlap,threshold", app.CONFIGURATIONS)
def test_all_strategies_preserve_source_coverage_offsets_and_metadata(name, strategy, size, overlap, threshold):
    study = app.Study()
    chunks = study.chunks(strategy, size, overlap, threshold)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for doc in app.DOCUMENTS:
        subset = [c for c in chunks if c.document_id == doc.document_id]
        assert {i for c in subset for i in range(c.start, c.end)} == set(range(len(doc.text.split())))
        for c in subset:
            assert c.text.split() == doc.text.split()[c.start:c.end]
            assert c.end - c.start <= size
            assert (c.source, c.version) == (doc.source, doc.version)
            if c.parent_id:
                parent = study.parents[c.parent_id]
                assert parent.start <= c.start < c.end <= parent.end


def test_parent_expansion_uses_same_children_deduplicates_and_checks_provenance():
    study = app.Study()
    children = study.chunks("structure", 8)
    assert children == study.chunks("parent-child", 8)
    siblings = [c for c in children if c.parent_id == children[0].parent_id]
    assert len(siblings) > 1
    assert study.expand(siblings) == [study.parents[children[0].parent_id]]
    for invalid in (replace(children[0], parent_id="missing"),
                    replace(children[0], version="v2"),
                    replace(children[0], end=10000)):
        with pytest.raises(ValueError):
            study.expand([invalid])


def test_position_metrics_do_not_double_count_overlap_and_keep_source_and_version():
    doc = app.Document("d", "synthetic://d", "v1", "a b c d e f")
    chunks = [app.make_chunk(doc, 0, 4), app.make_chunk(doc, 2, 6)]
    gold = app.position_set([app.make_chunk(doc, 1, 3)])
    result = app.coverage(chunks, gold)
    assert result == dict(evidence_recall=1, context_precision=2/6, unique_words=6,
                          body_words=8, repeated_words=2, complete_evidence=True)
    assert app.coverage([replace(chunks[0], version="v2")], gold)["evidence_recall"] == 0
    assert app.coverage([replace(chunks[0], document_id="other")], gold)["evidence_recall"] == 0
    assert app.coverage([], gold)["evidence_recall"] == 0
    assert app.coverage([], gold)["context_precision"] is None
    assert app.coverage(chunks, set())["evidence_recall"] is None


def test_packing_counts_repeated_words_skips_oversized_and_keeps_later_hits():
    doc = app.Document("d", "synthetic://d", "v1", "a b c d e f g h")
    big, small, tail = [app.make_chunk(doc, a, b) for a, b in [(0, 8), (1, 4), (3, 6)]]
    selected, skipped = app.pack_context([big, small, small, tail], 6)
    assert selected == [small, tail]
    assert skipped == [big.chunk_id]
    assert app.coverage(selected, set())["body_words"] == 6
    assert app.coverage(selected, set())["unique_words"] == 5
    assert app.pack_context([small], 3)[0] == [small]


def test_frozen_vocabulary_idf_and_numerical_ranking():
    study = app.Study()
    idf = study.vectorizer.idf_.copy()
    vocabulary = study.vectorizer.vocabulary_.copy()
    for strategy in ("fixed", "structure", "parent-child", "lexical"):
        chunks = study.chunks(strategy)
        hits, scores = study.search(chunks, "penalty reduction repeat", 3)
        matrix = study.vectorizer.transform([c.text for c in chunks])
        expected = cosine_similarity(matrix, study.vectorizer.transform(["penalty reduction repeat"])).ravel()
        order = sorted(range(len(chunks)), key=lambda i: (-expected[i], chunks[i].chunk_id))
        order = [i for i in order if expected[i] > 0][:3]
        assert hits == [chunks[i] for i in order]
        assert_allclose(scores, expected[order], atol=1e-15)
    assert_allclose(study.vectorizer.idf_, idf, rtol=0, atol=0)
    assert study.vectorizer.vocabulary_ == vocabulary
    chunks = study.chunks("fixed")
    assert study.search(chunks, "quasar zebras", 3) == ([], [])
    hit = chunks[0]
    assert study.search([hit, hit], hit.text, 2)[0] == [hit, hit]


def test_quotes_are_exact_unique_and_independent_of_chunks():
    doc = app.Document("d", "synthetic://d", "v1", "a b a b c")
    assert app.evidence_positions(doc, ("b c",)) == {("d", "v1", 3), ("d", "v1", 4)}
    for quotes in (("a b",), ("missing",), ("",)):
        with pytest.raises(ValueError):
            app.evidence_positions(doc, quotes)


@pytest.mark.parametrize("field", ["document_id", "source", "version", "text"])
def test_invalid_document_fields(field):
    values = dict(document_id="d", source="s", version="v", text="some words")
    values[field] = " "
    with pytest.raises(ValueError):
        app.Document(**values)


def test_invalid_application_arguments():
    with pytest.raises(ValueError):
        app.Study(())
    with pytest.raises(ValueError):
        app.Study((app.DOCUMENTS[0], app.DOCUMENTS[0]))
    study = app.Study()
    for action in (lambda: study.chunks("unknown"),
                   lambda: study.search([], "query", 3),
                   lambda: study.search(study.chunks("fixed"), " ", 3),
                   lambda: study.search(study.chunks("fixed"), "query", 0),
                   lambda: app.pack_context([], 0),
                   lambda: app.make_chunk(app.DOCUMENTS[0], 0, 10000)):
        with pytest.raises(ValueError):
            action()


def test_integrated_report_fixed_budget_unsupported_case_and_matched_child_control():
    report = app.run_study()
    assert len(report["results"]) == 10
    by_name = {r["name"]: r for r in report["results"]}
    for result in report["results"]:
        assert len(result["cases"]) == 6
        for case in result["cases"]:
            assert case["context"]["body_words"] <= 40
        unsupported = result["cases"][-1]
        assert unsupported["answerable"] is False
        assert unsupported["context"]["evidence_recall"] is None
        assert unsupported["hits"]  # Lexical matches are not an abstention policy.
    for child, expanded in zip(by_name["children-8-0"]["cases"], by_name["parent-child-8-0"]["cases"]):
        assert child["hits"] == expanded["hits"]
        assert child["retrieval"] == expanded["retrieval"]
    json.dumps(report, allow_nan=False)


def test_cli_offline_record_exclusive_write_and_invalid_parameters(tmp_path):
    destination = tmp_path / "run.json"
    command = [sys.executable, str(TOPIC / "example.py"), "--output", str(destination)]
    result = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(destination.read_text(encoding="utf-8"))
    assert report["versions"]["python"]
    before = destination.read_bytes()
    rerun = subprocess.run(command, cwd=tmp_path, text=True, capture_output=True)
    assert rerun.returncode == 2
    assert destination.read_bytes() == before
    invalid = subprocess.run([sys.executable, str(TOPIC / "example.py"), "--top-k", "0"],
                             text=True, capture_output=True)
    assert invalid.returncode == 2
    assert "top_k" in invalid.stderr
