"""Independent oracles for shared-corpus relevance, retrieval and word budgets."""

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn.metrics.pairwise import cosine_similarity

import rag_visual_core as core
from visual_corpus import CORPUS, QUESTIONS, Document


@pytest.mark.parametrize("strategy", core.STRATEGIES)
@pytest.mark.parametrize("size,overlap", [(6, 0), (12, 3), (24, 23), (80, 0)])
def test_every_original_word_is_preserved_by_position(strategy, size, overlap):
    chunks = core.chunks_for(CORPUS, size, overlap, strategy)
    for doc in CORPUS:
        selected = [c for c in chunks if c.document_id == doc.document_id]
        observed = core.observed_positions(selected)
        assert {i for ident, ver, i in observed} == set(range(len(doc.text.split())))
        for chunk in selected:
            assert chunk.words == tuple(doc.text.split()[chunk.start:chunk.end])
            assert 0 < len(chunk.words) <= size
            assert chunk.source == doc.source
    stats = core.chunk_statistics(chunks)
    assert stats["redundant_words"] >= 0
    if strategy != "sliding" or overlap == 0:
        assert stats["redundant_words"] == 0


@pytest.mark.parametrize("kwargs", [{"size": 0}, {"size": 4, "overlap": 4}, {"overlap": -1},
                                     {"k": True}, {"threshold": float("nan")}, {"threshold": 1.1},
                                     {"strategy": "unknown"}, {"reserve": -1}])
def test_configuration_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        core.Config(**kwargs)


def test_empty_and_duplicate_documents_rejected():
    for docs in ([], [CORPUS[0], CORPUS[0]], [Document("x", "title", "Cloud", " ")]):
        with pytest.raises(ValueError):
            core.chunks_for(docs)


def test_preprocessing_preserves_uncertain_ocr_identifiers_and_table_units():
    stages, meta = core.preprocess()
    cleaned = stages[-2][1]
    assert "ART-I7" in cleaned and "ART-17" in cleaned
    assert "Amount USD" in cleaned and "R-81" in cleaned
    assert "Page 1" not in cleaned
    assert cleaned.count("Code ART-17") == 1
    assert meta["synthetic"]
    with pytest.raises(ValueError):
        core.preprocess("")


def test_original_space_cosine_and_stable_ranking():
    index = core.Index()
    q = QUESTIONS[2].text
    manual = index.vectors @ index.query_vector(q)
    assert_allclose(index.scores(q), manual, atol=1e-14)
    ranked = index.rank(q)
    expected = sorted(range(len(manual)), key=lambda i: (-manual[i], i))
    assert [i for i, _ in ranked] == [i for i in expected if manual[i] > 0]
    assert_allclose(index.scores(q), cosine_similarity([index.query_vector(q)], index.vectors)[0])
    before = index.scores(q).copy()
    points, qp, variance = index.projection(q)
    assert points.shape == (len(index.chunks), 3) and qp.shape == (3,)
    assert 0 <= variance <= 1
    assert_allclose(index.scores(q), before)
    assert index.retrieve("zebras migrate across savannahs") == []
    with pytest.raises(ValueError):
        index.retrieve(" ")
    docs = [Document(name, name, "Cloud", "shared evidence terms") for name in ("b", "a")]
    tie = core.Index(core.Config(size=10, overlap=0), docs)
    assert [tie.chunks[i].document_id for i, _ in tie.rank("shared")] == ["b", "a"]


@pytest.mark.parametrize("size", [6, 12, 24, 80])
def test_labels_derive_from_canonical_spans_not_old_chunk_ids(size):
    chunks = core.chunks_for(size=size, overlap=min(3, size - 1))
    for q in QUESTIONS:
        if not q.evidence:
            assert core.coverage(q, chunks) is None
            assert core.metrics(q, chunks, [0], 1)["precision"] is None
            continue
        assert core.coverage(q, chunks) == 1
        relevant = core.relevant_indices(q, chunks)
        assert relevant
        assert {chunks[i].document_id for i in relevant} == {doc_id for doc_id, _ in q.evidence}


def test_metric_denominators_and_unlabeled_behavior():
    q = QUESTIONS[2]
    chunks = core.chunks_for(size=80, overlap=0)
    relevant = core.relevant_indices(q, chunks)
    positive = next(iter(relevant))
    negative = next(i for i in range(len(chunks)) if i not in relevant)
    scores = core.metrics(q, chunks, [negative, positive], 4)
    assert scores == {"precision": .25, "recall": 1.0, "rr": .5, "hit": 1.0}
    assert all(v is None for v in core.metrics(None, chunks, [positive], 1).values())


@pytest.mark.parametrize("strategy", core.CONTEXT_STRATEGIES)
def test_complete_serialized_budget_and_provenance(strategy):
    config = core.Config(size=12, overlap=6, budget=110, reserve=30, max_chunk=10, context_strategy=strategy)
    index = core.Index(config)
    q = QUESTIONS[2]
    chunks = [index.chunks[i] for i, _ in index.retrieve(q.text)]
    result = core.context_assemble(chunks, q.text, config)
    assert len(result["prompt"].split()) + config.reserve <= config.budget
    assert result["budget_feasible"]
    assert result["used_words"] == result["base_words"] + result["metadata_words"] + result["evidence_words"]
    for p in result["passages"]:
        assert len(p.positions) == len(p.words) <= config.max_chunk
        assert p.chunk.source in result["prompt"]
    with pytest.raises(ValueError):
        core.context_assemble(chunks, q.text, replace(config, budget=5))


def test_overlap_dedup_preserves_exact_source_positions():
    chunks = core.chunks_for([CORPUS[2]], 16, 10)
    config = core.Config(budget=600, context_strategy="deduplicate overlap")
    result = core.context_assemble(chunks, QUESTIONS[2].text, config)
    seen = [(p.chunk.document_id, p.chunk.version, pos) for p in result["passages"] for pos in p.positions]
    assert len(seen) == len(set(seen))
    assert core.coverage(QUESTIONS[2], result["passages"]) == 1


def test_simulator_abstention_conflict_unsupported_and_oracle():
    q = QUESTIONS[2]
    assert core.simulate(q, [])["claims"] == []
    assert core.simulate(q, core.oracle_context(q))["complete"]
    for scenario in core.FAILURES:
        result = core.failure_run(scenario)
        assert result["response"]["mode"].endswith("not an LLM")
        if scenario == "unsupported claim":
            assert any(not claim["supported"] for claim in result["oracle"]["claims"])
        else:
            assert result["oracle"]["complete"]
    assert core.failure_run("conflicting versions")["response"]["conflict"]
    conflict = core.failure_run("conflicting versions")
    assert any(c.version == "2026-01" for c in conflict["index"].chunks)
    assert conflict["index"].vectors.shape[0] == len(conflict["index"].chunks)
    assert not core.failure_run("missing document")["response"]["complete"]


def test_nondominated_objectives():
    assert core.pareto_mask([.5, .8, .8, .9], [20, 30, 40, 50]).tolist() == [True, True, False, True]
