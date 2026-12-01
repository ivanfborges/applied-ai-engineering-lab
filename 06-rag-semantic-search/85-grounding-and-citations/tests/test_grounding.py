"""Independent count oracles, edge cases and real offline retrieval/CLI checks."""

from dataclasses import replace
import importlib.util
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


TOPIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOPIC))
import from_scratch as core

spec = importlib.util.spec_from_file_location("day85_example", TOPIC / "example.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def test_baseline_manual_count_oracle_and_audit():
    report = core.evaluate_grounding(app.CLAIMS, app.SOURCES, app.JUDGMENTS)
    assert report["counts"] == {
        "claims": 4, "supported_claims": 3, "sufficiently_cited_claims": 2,
        "citation_links": 5, "supporting_links": 2, "valid_links": 4,
    }
    assert report["metrics"] == {
        "faithfulness": 3 / 4, "citation_completeness": 2 / 4,
        "citation_precision": 2 / 5, "citation_validity": 4 / 5,
    }
    c1, c2, c3, c4 = report["claims"]
    assert c1["supporting_citations"] == ["S1"]
    assert not c2["supported_by_context"]
    assert c2["contradicting_citations"] == ["S1"]
    assert c3["supported_by_context"] and not c3["supported_by_citations"]
    assert c4["unavailable_citations"] == ["S404"]


def test_citation_duplication_does_not_inflate_link_metrics():
    repeated = tuple(replace(c, citations=c.citations * 3) for c in app.CLAIMS)
    assert core.evaluate_grounding(repeated, app.SOURCES, app.JUDGMENTS) == (
        core.evaluate_grounding(app.CLAIMS, app.SOURCES, app.JUDGMENTS)
    )


def test_context_and_citation_subsets_against_independent_boolean_oracle():
    # Exhaust all subsets of two available sources and three citation IDs.
    ids = ("S1", "S2", "missing")
    for source_mask in itertools.product((False, True), repeat=2):
        sources = tuple(s for s, keep in zip(app.SOURCES[:2], source_mask) if keep)
        for citation_mask in itertools.product((False, True), repeat=3):
            citations = tuple(s for s, keep in zip(ids, citation_mask) if keep)
            claim = core.Claim("X", "fixed claim", citations)
            metrics = core.evaluate_grounding(
                (claim,), sources, {"X": core.Judgment(frozenset({"S1"}))},
            )["metrics"]
            present = {source.source_id for source in sources}
            supports = "S1" in present
            useful = int(supports and "S1" in citations)
            assert metrics["faithfulness"] == int(supports)
            assert metrics["citation_completeness"] == useful
            assert metrics["citation_precision"] == (useful / len(citations) if citations else None)
            valid = sum(citation in present for citation in citations)
            assert metrics["citation_validity"] == (valid / len(citations) if citations else None)


def test_empty_claims_and_no_citations_are_not_perfect_attribution():
    assert all(value is None for value in core.evaluate_grounding((), (), {})["metrics"].values())
    claims = tuple(replace(claim, citations=()) for claim in app.CLAIMS)
    assert core.evaluate_grounding(claims, app.SOURCES, app.JUDGMENTS)["metrics"] == {
        "faithfulness": 0.75, "citation_completeness": 0.0,
        "citation_precision": None, "citation_validity": None,
    }


def test_empty_context_keeps_failed_citations_in_denominators():
    report = core.evaluate_grounding(app.CLAIMS, (), app.JUDGMENTS)
    assert set(report["metrics"].values()) == {0.0}
    assert report["counts"]["citation_links"] == 5


@pytest.mark.parametrize("claims,sources,judgments", [
    ((app.CLAIMS[0],) * 2, app.SOURCES, {"C1": app.JUDGMENTS["C1"]}),
    (app.CLAIMS, app.SOURCES * 2, app.JUDGMENTS),
    (app.CLAIMS, app.SOURCES, {}),
    ((), (), {"extra": core.Judgment()}),
])
def test_duplicate_ids_and_incomplete_annotations_raise(claims, sources, judgments):
    with pytest.raises(ValueError):
        core.evaluate_grounding(claims, sources, judgments)


@pytest.mark.parametrize("factory", [
    lambda: core.Claim("", "claim"),
    lambda: core.Claim("C", " "),
    lambda: core.Claim("C", "claim", "S1"),
    lambda: core.Claim("C", "claim", ("",)),
    lambda: core.Judgment({"S1"}),
    lambda: core.Judgment(frozenset({"S1"}), frozenset({"S1"})),
    lambda: replace(app.SOURCES[0], version=""),
])
def test_invalid_domain_inputs_raise(factory):
    with pytest.raises(ValueError):
        factory()


def test_conflicting_sources_remain_visible_without_resolving_authority():
    claim = core.Claim("X", "claim", ("S1", "S2"))
    result = core.evaluate_grounding(
        (claim,), app.SOURCES,
        {"X": core.Judgment(frozenset({"S1"}), frozenset({"S2"}))},
    )
    assert result["metrics"]["faithfulness"] == 1
    assert result["claims"][0]["contradicting_context_ids"] == ["S2"]
    assert result["metrics"]["citation_precision"] == 0.5


def test_reference_exactness_unicode_and_snapshot_identity():
    source = core.Source("S", "fictional", "v1", "intro", "Café: five days.")
    ref = core.make_reference(source, 6, 15)
    assert ref.quote == "five days"
    assert core.audit_reference(ref, (source,)) == []
    assert source.snapshot_sha256 == replace(source).snapshot_sha256
    assert core.audit_reference(replace(ref, quote="fifteen days"), (source,)) == ["quote_mismatch"]
    assert core.audit_reference(ref, ()) == ["unknown_source"]
    for change in ({"version": "v2"}, {"section": "changed"}, {"text": source.text + "!"}):
        assert "snapshot_mismatch" in core.audit_reference(ref, (replace(source, **change),))
    assert "invalid_span" in core.audit_reference(replace(ref, end=999), (source,))


@pytest.mark.parametrize("start,end", [(-1, 1), (0, 999), (1, 1), (2, 1), (0.0, 2), (False, 2)])
def test_invalid_reference_spans_raise(start, end):
    with pytest.raises(ValueError):
        core.make_reference(app.SOURCES[0], start, end)


def test_actual_sparse_retrieval_matches_dense_dot_product_oracle():
    vectorizer = app.TfidfVectorizer()
    docs = vectorizer.fit_transform([source.text for source in app.SOURCES]).toarray()
    queries = vectorizer.transform([claim.text for claim in app.CLAIMS]).toarray()
    oracle = queries @ docs.T  # sklearn's default TF-IDF rows are L2 normalized.
    rows = app.rank_evidence(app.CLAIMS, app.SOURCES)
    for i, row in enumerate(rows):
        by_id = {entry["source_id"]: entry["cosine"] for entry in row["ranking"]}
        np.testing.assert_allclose([by_id[s.source_id] for s in app.SOURCES], oracle[i], atol=1e-14)
    assert rows[1]["ranking"][0]["source_id"] == "S1"
    assert rows[1]["ranking"][0]["cosine"] > 0.9
    assert not core.evaluate_grounding(app.CLAIMS, app.SOURCES, app.JUDGMENTS)["claims"][1]["supported_by_context"]


def test_out_of_vocabulary_ties_preserve_source_order():
    rows = app.rank_evidence((core.Claim("X", "zzzzunknown"),), app.SOURCES)
    assert [item["source_id"] for item in rows[0]["ranking"]] == ["S1", "S2", "S3"]
    assert all(item["cosine"] == 0 for item in rows[0]["ranking"])
    assert app.rank_evidence((), app.SOURCES) == []
    with pytest.raises(ValueError):
        app.rank_evidence(app.CLAIMS, ())
    with pytest.raises(ValueError):
        app.rank_evidence(app.CLAIMS, app.SOURCES * 2)


def test_diagnostics_are_deterministic_and_controls_have_expected_counts():
    report = app.run_diagnostics()
    assert report == app.run_diagnostics()
    baseline, inflated, removal = report["scenarios"]
    assert inflated["result"]["metrics"] == {
        "faithfulness": 0.75, "citation_completeness": 0.5,
        "citation_precision": 2 / 8, "citation_validity": 6 / 8,
    }
    assert removal["result"]["metrics"] == {
        "faithfulness": 0.5, "citation_completeness": 0.5,
        "citation_precision": 0.4, "citation_validity": 0.8,
    }
    # C3 has no citation, so removing S2 changes context support only.
    assert baseline["result"]["counts"]["sufficiently_cited_claims"] == 2
    assert report["provenance_diagnostic"]["result"] == {
        "original_issues": [[], [], []], "tampered_issues": ["quote_mismatch"],
    }


@pytest.mark.integration
def test_cli_records_inputs_and_provenance_without_overwriting(tmp_path):
    command = [sys.executable, str(TOPIC / "example.py"), "--output-dir", str(tmp_path)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "author review required" in result.stdout
    paths = list(tmp_path.glob("grounding-*.json"))
    assert len(paths) == 1
    original_bytes = paths[0].read_bytes()
    record = json.loads(original_bytes)
    assert record["fixture"]["judgments"]["C2"]["contradicting"] == ["S1"]
    assert record["versions"]["python"]
    assert record["executed_at_utc"].endswith("+00:00")
    assert len(record["fixture_sha256"]) == 64
    assert record["interpretation_status"] == "author review required"
    second = app.write_record(record, tmp_path)
    assert second != paths[0]
    assert paths[0].read_bytes() == original_bytes
