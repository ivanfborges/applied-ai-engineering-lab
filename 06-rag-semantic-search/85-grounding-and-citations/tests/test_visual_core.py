"""Numerical and policy contracts independent of the rendering implementation."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import synthetic_data as fixture
import visual_core as core
from from_scratch import Judgment, evaluate_grounding


def test_visual_baseline_exact_counts_and_distinct_from_analytical_fixture():
    snapshot = core.metric_scenarios()[0]
    assert snapshot["report"]["metrics"] == {
        "faithfulness": .75, "citation_completeness": .5, "citation_precision": .4,
        "citation_validity": .8, "risk_weighted_faithfulness": .6,
    }
    assert fixture.BASE_CLAIMS[3].citations == ("S3", "S2", "S9")
    assert "S9" not in {s.source_id for s in fixture.ALL_SOURCES}
    assert len(fixture.BASE_SOURCES) == 3 and len(fixture.BASE_CLAIMS) == 4
    assert snapshot["report"]["counts"]["citation_links"] == 5


def test_expanded_ids_and_labels_are_consistent():
    sources = {s.source_id for s in fixture.ALL_SOURCES}
    claims = {c.claim_id for c in fixture.ALL_CLAIMS}
    assert len(sources) == len(fixture.ALL_SOURCES) == 7
    assert len(claims) == len(fixture.ALL_CLAIMS) == 14
    assert set(fixture.ALL_JUDGMENTS) == set(fixture.ASSOCIATED_SOURCE) == claims
    assert set(fixture.ASSOCIATED_SOURCE.values()) <= sources
    for j in fixture.ALL_JUDGMENTS.values():
        assert j.supporting | j.contradicting <= sources
        assert not j.supporting & j.contradicting


def test_intervention_counts_denominators_missing_and_unknown_citations():
    states = {s["name"]: s for s in core.metric_scenarios()}
    assert states["Add correct citation"]["report"]["metrics"]["citation_completeness"] == .75
    assert states["Add correct citation"]["report"]["metrics"]["citation_precision"] == .5
    assert states["Add irrelevant citation"]["report"]["metrics"]["citation_precision"] == 2 / 6
    assert states["Add fabricated citation"]["report"]["metrics"]["citation_validity"] == 4 / 6
    removal = states["Remove evidence S2"]["report"]
    assert removal["metrics"]["faithfulness"] == .5
    assert removal["metrics"]["citation_validity"] == 3 / 5
    assert removal["claims"][3]["unavailable_citations"] == ["S2", "S9"]
    assert states["Introduce contradiction"]["report"]["counts"]["claims"] == 5
    assert states["Introduce contradiction"]["answer_coverage"] == 1
    withheld = states["Withhold C2"]
    assert withheld["report"]["counts"]["claims"] == 3
    assert withheld["report"]["metrics"]["faithfulness"] == 1
    assert withheld["answer_coverage"] == .75
    assert states["Correct C2"]["report"]["metrics"]["faithfulness"] == 1
    assert all(v is None for v in states["Empty answer"]["report"]["metrics"].values())
    assert states["No citations"]["report"]["metrics"]["citation_precision"] is None


def test_duplicate_markers_and_label_changes_are_computed():
    repeated = tuple(replace(c, citations=c.citations * 3) for c in fixture.BASE_CLAIMS)
    base = core.metric_scenarios()[0]["report"]
    actual = evaluate_grounding(repeated, fixture.BASE_SOURCES, fixture.BASE_JUDGMENTS)
    assert actual["counts"] == base["counts"]
    labels = {**fixture.BASE_JUDGMENTS, "C1": Judgment()}
    assert evaluate_grounding(fixture.BASE_CLAIMS, fixture.BASE_SOURCES, labels)["metrics"]["faithfulness"] == .5


@pytest.mark.parametrize("flags,weights,expected", [
    ([True, False], [1, 3], .25), ([True, False], [3, 1], .75),
    ([False, True], [0, 0], None), (np.array([], dtype=bool), [], None),
    ([True] * 4 + [False], [1, 3, 8, 5, 10], 17 / 27),
    ([False] + [True] * 4, [1, 3, 8, 5, 10], 26 / 27),
])
def test_weighted_faithfulness_independent_oracle(flags, weights, expected):
    assert core.weighted_faithfulness(flags, weights) == expected


@pytest.mark.parametrize("flags,weights", [([True], [-1]), ([True], [float("nan")]),
                                          ([True], [float("inf")]), ([1], [1]), ([True], [1, 2])])
def test_invalid_risk_weights_raise(flags, weights):
    with pytest.raises(ValueError):
        core.weighted_faithfulness(flags, weights)


def test_real_projection_and_original_space_cosine_independent_of_labels(monkeypatch):
    data = core.representation_data()
    vectorizer = TfidfVectorizer()
    sources = vectorizer.fit_transform([s.text for s in fixture.ALL_SOURCES])
    claims = vectorizer.transform([c.text for c in fixture.ALL_CLAIMS])
    np.testing.assert_allclose(data["cosine"], cosine_similarity(claims, sources), atol=1e-14)
    assert np.asarray(data["projection"]).shape == (21, 3)
    assert data["labels"][1][0] == "contradiction"
    assert data["associated_scores"][1] > .9
    assert data["associated_scores"][4] < data["associated_scores"][1]  # Supported paraphrase vs contradiction.
    changed = {**core.ALL_JUDGMENTS, "C2": Judgment(frozenset({"S1"}))}
    monkeypatch.setattr(core, "ALL_JUDGMENTS", changed)
    after = core.representation_data()
    np.testing.assert_allclose(data["projection"], after["projection"])
    assert after["labels"][1][0] == "entailment"


def test_dense_projection_uses_actual_vectors_and_rejects_invalid_inputs():
    rng = np.random.default_rng(85)
    vectors = rng.normal(size=(21, 6))
    data = core.representation_data(vectors)
    assert "PCA" in data["method"]
    np.testing.assert_allclose(data["cosine"], cosine_similarity(vectors[7:], vectors[:7]))
    for bad in (np.zeros((21, 6)), np.ones((20, 6)), np.ones((21, 2)), np.full((21, 6), np.nan)):
        with pytest.raises(ValueError):
            core.representation_data(bad)


def test_threshold_boundary_counts_and_distinct_false_acceptance_rate():
    scores, truth = [0, .5, .75, .8, 1], [False, True, False, True, True]
    report = core.threshold_metrics(scores, truth, .75)
    assert (report["tp"], report["fp"], report["tn"], report["fn"]) == (2, 1, 1, 1)
    assert report["coverage"] == .6
    assert report["selective_risk"] == 1 / 3
    assert report["false_acceptance_rate"] == 1 / 2
    assert core.threshold_metrics(scores, truth, 0)["accepted"] == 5
    assert core.threshold_metrics(scores, truth, 1)["accepted"] == 1
    empty = core.threshold_metrics([], np.array([], dtype=bool), .5)
    assert empty["coverage"] is empty["selective_risk"] is None
    none = core.threshold_metrics([.1, .9], [True, False], 1)
    assert none["coverage"] == 0 and none["selective_risk"] is None


@pytest.mark.parametrize("scores,labels,threshold", [([.5], [True], -1), ([.5], [True], 1.1),
    ([float("nan")], [True], .5), ([2], [True], .5), ([.5], [1], .5), ([.5], [], .5)])
def test_invalid_threshold_inputs(scores, labels, threshold):
    with pytest.raises(ValueError):
        core.threshold_metrics(scores, labels, threshold)


def test_simulation_is_seeded_split_and_non_monotone_risk_is_possible():
    f = core.verifier_fixture()
    assert f == core.verifier_fixture()
    assert f != core.verifier_fixture(86)
    assert set(f["split"]) == {"validation", "test"}
    for split in ("validation", "test"):
        labels = [v for i, v in enumerate(f["supported"]) if f["split"][i] == split]
        assert any(labels) and not all(labels)
    assert core.threshold_metrics([.8, .9], [True, False], .85)["selective_risk"] > core.threshold_metrics([.8, .9], [True, False], .7)["selective_risk"]


def test_three_class_decision_boundaries_and_invalid_normalization():
    assert core.three_class_decisions([[.75, .2, .05], [.1, .75, .15], [.4, .4, .2]]) == ["accept", "reject", "abstain"]
    for probabilities in ([[.8, .8, .1]], [[-.1, .8, .3]], [[1, 0]], [[float("nan"), 0, 1]]):
        with pytest.raises(ValueError):
            core.three_class_decisions(probabilities)
    with pytest.raises(ValueError):
        core.three_class_decisions([[.6, .2, .2]], .5, .75)


def test_temporal_half_open_boundaries_authority_scope_and_unresolved_conflict():
    assert core.temporal_resolution("2023-12-31")["days"] is None
    assert core.temporal_resolution("2024-01-01")["selected"] == ["S1-old"]
    assert core.temporal_resolution("2025-12-31")["days"] == 15
    current = core.temporal_resolution("2026-01-01")
    assert "S1-old" not in current["eligible"]
    assert current["days"] == 5 and current["selected"] == ["S1-new"]
    assert "S-advice" in current["eligible"]
    conflict = core.temporal_resolution("2026-01-01", "branch-A")
    assert conflict["days"] is None and "tie" in conflict["decision"]
    assert set(conflict["selected"]) == {"S1-new", "S-local"}
    assert core.temporal_similarity()[0]["source_id"] == "S1-old"
    with pytest.raises(ValueError):
        core.temporal_resolution("invalid-date")


def test_attribution_repair_withholding_and_exact_provenance():
    states = core.attribution_states()
    assert len(states) == 10
    final = states[-1]
    assert final["report"]["counts"]["claims"] == 3
    assert set(final["report"]["metrics"].values()) == {1.0}
    assert final["answer_coverage"] == .75
    for ref in final["references"]:
        source = next(s for s in fixture.BASE_SOURCES if s.source_id == ref["source_id"])
        assert source.text[ref["start"]:ref["end"]] == ref["quote"]
        assert ref["snapshot_sha256"] == source.snapshot_sha256


def test_context_removal_preserves_authoritative_kb_and_updates_answer_denominator():
    states = core.removal_scenarios()
    always, strict, retry = states[-3:]
    assert always["retrieval_recall"] == strict["retrieval_recall"] == retry["retrieval_recall"] == 0
    assert always["unsupported_claims"] == 4
    assert always["report"]["metrics"]["citation_validity"] == 0
    assert always["corpus_citation_validity"] == .8
    assert always["answer_coverage"] == 1
    assert strict["answer_coverage"] == 0
    assert strict["report"]["metrics"]["faithfulness"] is None
    assert retry["final_retrieval_recall"] == 1
    assert retry["answer_coverage"] == .75
    assert retry["report"]["metrics"]["faithfulness"] == 1
    assert len(fixture.BASE_SOURCES) == 3


def test_scripted_pipeline_all_scenarios_have_consistent_final_outputs():
    cases = core.pipeline_scenarios()
    assert len(cases) == 7
    for case in cases:
        assert len(case["stages"]) == 12
        if case["decision"] in ("reject", "abstain"):
            assert case["final_claims"] == [] and case["references"] == []
    assert cases[2]["final_claims"][0]["citations"] == ("S3",)
    assert cases[2]["references"][0]["source_id"] == "S3"
