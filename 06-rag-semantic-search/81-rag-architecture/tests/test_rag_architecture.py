"""Chunk coverage, independent numerical oracles and offline pipeline contracts."""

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
spec = importlib.util.spec_from_file_location("day81_example", TOPIC / "example.py")
app = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = app
spec.loader.exec_module(app)
import from_scratch as core


@pytest.mark.parametrize("length,size,overlap", [(1, 8, 0), (8, 8, 4), (9, 8, 4),
                                               (28, 18, 4), (29, 18, 4), (31, 8, 7)])
def test_chunk_coverage_offsets_and_count(length, size, overlap):
    words = [f"word{i}" for i in range(length)]
    doc = app.Document("test", "fixture.txt", "v1", " ".join(words))
    chunks = app.chunk_documents([doc], size, overlap)
    assert len(chunks) == max(1, 1 + math.ceil((length - size) / (size - overlap)))
    covered = set()
    for chunk in chunks:
        covered.update(range(chunk.start_word, chunk.end_word))
        assert chunk.text.split() == words[chunk.start_word:chunk.end_word]
        assert (chunk.document_id, chunk.source, chunk.version) == ("test", "fixture.txt", "v1")
    assert covered == set(range(length))
    assert chunks[-1].end_word == length


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (4, 4), (4, -1),
                                        (4, 1.5), (True, 0), (4, False)])
def test_invalid_chunk_parameters(size, overlap):
    with pytest.raises(ValueError):
        app.chunk_documents(app.DOCUMENTS, size, overlap)


def test_document_validation_snapshot_and_content_ids():
    for field in ("document_id", "source", "version", "text"):
        values = dict(document_id="id", source="file", version="v1", text="some words")
        values[field] = " "
        with pytest.raises(ValueError):
            app.Document(**values)
    with pytest.raises(ValueError, match="at least one"):
        app.chunk_documents([])
    with pytest.raises(ValueError, match="unique"):
        app.chunk_documents([app.DOCUMENTS[0], app.DOCUMENTS[0]])
    first = app.chunk_documents([app.Document("a", "file", "v1", "some words")])[0]
    repeat = app.chunk_documents([app.Document("a", "file", "v1", "some words")])[0]
    changed = app.chunk_documents([app.Document("a", "file", "v1", "other words")])[0]
    assert first.chunk_id == repeat.chunk_id != changed.chunk_id


def test_tfidf_scores_match_independent_library_and_queries_do_not_refit():
    index = app.TfidfIndex(app.DOCUMENTS)
    vocabulary = dict(index.vectorizer.vocabulary_)
    hits = index.search("containerized services", 999)
    scores = cosine_similarity(index.vectorizer.transform(["containerized services"]), index.matrix)[0]
    expected = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    expected = [i for i in expected if scores[i] > 0]
    assert [hit.chunk.chunk_id for hit in hits] == [index.chunks[i].chunk_id for i in expected]
    assert_allclose([hit.score for hit in hits], scores[expected])
    assert index.search("zzzznewword") == ()
    assert index.vectorizer.vocabulary_ == vocabulary


def test_ties_keep_corpus_order_and_zero_scores_are_excluded():
    docs = [app.Document(name, name, "v1", text) for name, text in
            [("b", "shared evidence"), ("a", "shared evidence"), ("c", "different terms")]]
    assert [hit.chunk.document_id for hit in app.TfidfIndex(docs).search("shared")] == ["b", "a"]


@pytest.mark.parametrize("query", ["", " ", None])
def test_blank_query_errors(query):
    with pytest.raises(ValueError, match="query"):
        app.TfidfIndex(app.DOCUMENTS).search(query)


@pytest.mark.parametrize("k", [0, -1, True, 1.2])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="k"):
        app.TfidfIndex(app.DOCUMENTS).search("container", k)
    with pytest.raises(ValueError, match="k"):
        core.retrieve([1], [[1]], k)


def test_unindexable_corpus_has_explicit_error():
    with pytest.raises(ValueError, match="indexable"):
        app.TfidfIndex([app.Document("id", "file", "v1", "the and or")])


def test_context_skips_oversized_chunks_and_deduplicates_only_exact_text():
    docs = [app.Document(name, name, "v1", text) for name, text in
            [("long", "one two three four five"), ("short", "two words"),
             ("copy", "TWO words"), ("last", "third word")]]
    hits = [app.Hit(chunk, 1.0) for chunk in app.chunk_documents(docs)]
    context = app.assemble_context(hits, max_words=4)
    assert [hit.chunk.document_id for hit in context.hits] == ["short", "last"]
    assert context.body_words == 4
    assert app.assemble_context(hits, 1).hits == ()
    with pytest.raises(ValueError):
        app.assemble_context(hits, 0)


def test_prompt_uses_admitted_evidence_and_extractive_quotes_have_real_citations():
    index = app.TfidfIndex(app.DOCUMENTS)
    context = app.assemble_context(index.search("containerized services"), 18)
    prompt = app.build_prompt("containerized services", context)
    payload = json.loads(prompt.split("\n\n", 1)[1])
    assert payload["question"] == "containerized services"
    assert [item["chunk_id"] for item in payload["evidence"]] == [hit.chunk.chunk_id for hit in context.hits]
    response = app.extractive_demo(context)
    assert response["mode"] == "extractive-demo"
    for hit in context.hits:
        assert hit.chunk.text in response["text"]
        assert hit.chunk.chunk_id in response["citations"]
    empty = app.assemble_context([], 18)
    assert app.extractive_demo(empty)["citations"] == []
    assert app.extractive_demo(empty)["text"] == "Insufficient evidence."


def test_diagnostics_expose_source_vs_span_and_lexical_false_positive():
    report = app.evaluate(size=4, overlap=1, k=3, max_words=48)
    rows = {row["query_id"]: row for row in report["rows"]}
    assert rows["containers"]["source_retrieved"]
    assert not rows["containers"]["span_retrieved"]
    assert rows["unseen"]["context_ids"] == []
    assert rows["lexical_trap"]["relevant_document"] is None
    assert rows["lexical_trap"]["context_ids"]
    assert all(row["context_words"] <= 48 for row in report["rows"])
    assert report["answerable_queries"] == 4
    assert all(value <= 4 for value in report["summary"].values())


def test_manual_cosine_matches_sklearn_including_negative_and_zero_vectors():
    rng = np.random.default_rng(81)
    vectors = np.vstack([rng.normal(size=(30, 5)), np.zeros((1, 5))])
    query = rng.normal(size=5)
    assert_allclose(core.cosine_scores(query, vectors), cosine_similarity([query], vectors)[0], atol=1e-14)
    assert_allclose(core.cosine_scores(np.zeros(5), vectors), 0)
    assert core.retrieve([1, 0], [[1, 0], [1, 0], [-1, 0]], 99) == [(0, 1.0), (1, 1.0), (2, -1.0)]
    assert_allclose(core.cosine_scores([1e300, 0], [[1e300, 0], [0, 1e-300]]), [1, 0])


@pytest.mark.parametrize("query,vectors", [([], [[1]]), ([1, 2], [[1]]),
                                          ([1], []), ([np.nan], [[1]]),
                                          ([1], [[np.inf]]), ([[1]], [[1]])])
def test_invalid_vectors(query, vectors):
    with pytest.raises(ValueError):
        core.cosine_scores(query, vectors)


def test_cli_from_arbitrary_working_directory_and_exclusive_run_record(tmp_path):
    command = [sys.executable, str(TOPIC / "example.py")]
    run = subprocess.run(command + ["--extractive-demo"], cwd=tmp_path,
                         capture_output=True, text=True, check=True)
    assert '"mode": "extractive-demo"' in run.stdout
    output = tmp_path / "record.json"
    subprocess.run(command + ["--evaluate", "--output", str(output)], cwd=tmp_path,
                   capture_output=True, text=True, check=True)
    assert json.loads(output.read_text(encoding="utf-8"))["answerable_queries"] == 4
    before = output.read_bytes()
    second = subprocess.run(command + ["--evaluate", "--output", str(output)], cwd=tmp_path,
                            capture_output=True, text=True)
    assert second.returncode == 2
    assert output.read_bytes() == before
    invalid = subprocess.run(command + ["--overlap", "18"], cwd=tmp_path,
                             capture_output=True, text=True)
    assert invalid.returncode == 2 and "overlap" in invalid.stderr
