"""Verify the temporal, publication, and experiment contracts independently of plots."""

from dataclasses import replace
from pathlib import Path
import sys

import networkx as nx
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visual_lab.experiments import (availability, coverage_metrics, dependency_graph, freshness_grid, freshness_metrics,
                                    freshness_replay, parity_fixture, parity_metrics, parity_pairs)
from visual_lab.model_eval import evaluate, prepare_evaluation
from visual_lab.simulation import DAY, FEATURES, HOUR, START, Config, FeatureHistory, compute_history, generate, with_arrival_clocks


@pytest.fixture(scope="module")
def sample():
    return generate(Config(customers=24, days=28))


def row(entity, event_hours, available_hours, count, *, version="v1", failed=False):
    return {**dict.fromkeys(FEATURES, 0), "entity_id": entity, "version": version, "count_7d": count,
            "event_time": START + event_hours * HOUR, "available_at": START + available_hours * HOUR,
            "source_failed": failed}


@pytest.fixture
def history():
    return FeatureHistory(pd.DataFrame([
        row("A", 12, 30, 9), row("B", 12, 12, 75), row("A", 0, 0, 1), row("A", 12, 14, 4),
        row("A", 25, 25, 7), row("A", 12, 14, 4), row("A", 12, 14, 3, version="v2"),
        row("A", 35, 36, 11, failed=True), row("D", 6, 7, 3, failed=True),
    ]))


@pytest.mark.parametrize("entity,hour,ttl,version,respect,expected", [
    ("A", 13, 24, "v1", True, 1), ("A", 13, 24, "v1", False, 9),
    ("A", 14, 24, "v1", True, 4), ("A", 14, 24, "v2", True, 3),
    ("A", 30, 24, "v1", True, 7), ("A", 49, 24, "v1", True, 7),
    ("A", 50, 24, "v1", True, None), ("B", 12, 0, "v1", True, 75),
    ("unknown", 30, 24, "v1", True, None),
])
def test_history_boundaries_revisions_and_entity_scope(history, entity, hour, ttl, version, respect, expected):
    selected = history.inspect(entity, START + hour * HOUR, ttl * HOUR, version=version, respect_availability=respect)
    assert (None if selected.record is None else selected.record["count_7d"]) == expected


def test_same_effective_time_newer_revision_wins_when_published():
    history = FeatureHistory(pd.DataFrame([row("A", 2, 5, 3), row("A", 2, 3, 1)]))
    assert history.inspect("A", START + 4 * HOUR, DAY).record["count_7d"] == 1
    assert history.inspect("A", START + 5 * HOUR, DAY).record["count_7d"] == 3
    assert history.inspect("A", START + 5 * HOUR, DAY).counts == {"entity": 2, "event_time": 2, "availability": 2, "ttl": 2}


def test_duplicates_conflict_and_bad_time_are_rejected():
    with pytest.raises(ValueError, match="Conflicting revisions"):
        FeatureHistory(pd.DataFrame([row("A", 0, 1, 4), row("A", 0, 1, 9)]))
    with pytest.raises(ValueError, match="Invalid availability"):
        FeatureHistory(pd.DataFrame([row("A", 1, 0, 4)]))
    with pytest.raises(ValueError, match="timezone-aware"):
        FeatureHistory(pd.DataFrame([row("A", 0, 1, 4)]).assign(event_time=START.tz_localize(None)))


def test_bulk_selection_agrees_with_single_row_and_preserves_duplicates(history):
    requests = pd.DataFrame({"entity_id": ["B", "A", "unknown", "A"],
                             "prediction_time": [START + 12 * HOUR, START + 14 * HOUR, START, START + 14 * HOUR]})
    rows = history.batch(requests, DAY)
    for i, (entity, time) in enumerate(requests.itertuples(index=False, name=None)):
        expected = history.inspect(entity, time, DAY).record
        if expected is None:
            assert pd.isna(rows.loc[i, "event_time"])
        else:
            assert rows.loc[i, "event_time"] == expected["event_time"]
            assert rows.loc[i, "count_7d"] == expected["count_7d"]


def test_online_publication_and_aligned_cutoff(history):
    cutoff = START + 14 * HOUR
    planned = history.materialize(cutoff, cutoff + HOUR, DAY)
    with pytest.raises(ValueError, match="not published"):
        planned.lookup("A", cutoff, DAY)
    assert planned.lookup("A", cutoff + HOUR, DAY)["count_7d"] == 4
    assert planned.lookup("A", START + 36 * HOUR, DAY)["count_7d"] == 4
    assert planned.lookup("A", START + 36 * HOUR + pd.Timedelta(nanoseconds=1), DAY) is None
    with pytest.raises(ValueError, match="ordered publication"):
        history.materialize(cutoff, cutoff - HOUR, DAY)
    newer = history.materialize(START + 30 * HOUR, START + 30 * HOUR, DAY)
    assert newer.lookup("A", START + 30 * HOUR, DAY).equals(history.inspect("A", START + 30 * HOUR, DAY).record)
    assert newer.lookup("unknown", START + 30 * HOUR, DAY) is None


def test_source_states_use_exclusive_denominators(history):
    ages = pd.DatetimeIndex([START - HOUR, START + 6 * HOUR, START + 8 * HOUR, START + 69 * HOUR])
    rows = availability(history, ["A", "D"], ages, 6, 3)
    assert rows.loc[rows["entity_id"] == "D", "status"].tolist() == ["No record", "Pending", "Source failure", "No record"]
    rates = coverage_metrics(rows)
    assert sum(rates["status_share"].values()) == pytest.approx(1)
    assert rates["availability_rate"] + rates["expiration_rate"] + rates["missing_rate"] == pytest.approx(1)


def test_event_and_availability_filters_apply_before_aggregation():
    accounts = pd.DataFrame({"entity_id": ["A"], "created_at": [START - 80 * DAY]})
    events = pd.DataFrame({"entity_id": "A", "event_time": [START - DAY, START - HOUR, START, START - HOUR],
                           "available_at": [START, START + HOUR, START, START - HOUR], "amount": [10., 20., 30., 5.],
                           "failed": [True, False, True, False], "observed": [True, True, True, False]})
    config = Config(customers=2, days=10, snapshot_failure=0)
    snapshots = compute_history(accounts, events, config)
    first = snapshots[(snapshots["event_time"] == START) & (snapshots["version"] == "v1")].iloc[0]
    assert first["count_24h"] == first["failed_24h"] == 1
    assert first["mean_amount_30d"] == first["amount_7d"] == 10
    assert first["available_at"] == START + HOUR / 2


def test_seed_reproduces_history_and_delays_preserve_ground_truth(sample):
    config = Config(customers=24, days=28)
    rerun = generate(config)
    pd.testing.assert_frame_equal(rerun.events, sample.events)
    pd.testing.assert_frame_equal(rerun.history, sample.history)
    pd.testing.assert_frame_equal(rerun.requests, sample.requests)
    faster = with_arrival_clocks(sample.events, config, 0).set_index("event_id").sort_index()
    base = sample.events.set_index("event_id").sort_index()
    pd.testing.assert_series_equal(base["event_time"], faster["event_time"])
    assert (faster["available_at"] <= base["available_at"]).all()
    assert not sample.events["event_time"].is_monotonic_increasing
    assert sample.events["ingestion_time"].is_monotonic_increasing


def test_freshness_uses_publication_and_separates_three_clocks():
    reads, jobs = freshness_replay(10, 5, period=30, source_interval=5, publish_delay=3)
    assert reads.loc[:12, "age"].isna().all()
    assert reads.loc[13, ["age", "publication_age", "materialization_lag"]].tolist() == [8, 0, 3]
    result = freshness_metrics(reads, jobs, 8)
    assert result["present_reads"] == 17 and result["published_jobs"] == 2
    assert result["stale_rate"] == pytest.approx(15 / 17)


def test_half_interval_limit_grid_and_failed_jobs():
    ideal, jobs = freshness_replay(60, 0, period=600, source_interval=1)
    assert freshness_metrics(ideal, jobs, 59)["mean_age"] == 29.5
    assert freshness_metrics(ideal, jobs, 59)["stale_rate"] == 0
    failed, jobs = freshness_replay(60, 0, period=600, failure_rate=1)
    assert failed["age"].isna().all()
    assert freshness_metrics(failed, jobs, 90)["failed_jobs"] == 10
    grid = freshness_grid([30, 60], [0, 45], [60, 120], seed=42)
    assert np.all(np.asarray(grid["rates"][120]) <= np.asarray(grid["rates"][60]))


def test_parity_denominators_version_and_missing_stress(sample):
    fixture = parity_fixture(sample, FeatureHistory(sample.history), 48)
    alignment = parity_metrics(parity_pairs(fixture, "Aligned"), .25)
    assert alignment["exact_match"] == 1 and alignment["missing_mismatch"] == 0
    version = parity_metrics(parity_pairs(fixture, "Version"), .25)
    assert version["version_mismatch"] == 1
    assert version["mae"] > 0
    missing = parity_metrics(parity_pairs(fixture, "Missing default"), .25)
    assert 0 < missing["missing_mismatch"] < 1
    assert missing["mae"] == 0


def test_dependency_migration_leaves_v1_consumers():
    broken, affected = dependency_graph("Breaking edit")
    assert len([node for node in affected if broken.out_degree(node) == 0]) == 4
    safe, migrated = dependency_graph("Versioned migration")
    assert nx.is_directed_acyclic_graph(safe)
    assert "Recommendations" in migrated - nx.descendants(safe, "Activity v1")
    assert "Fraud detection" not in migrated and "Document routing" not in migrated


def test_model_temporal_gap_and_actual_holdout_scores(sample):
    data = prepare_evaluation(sample, FeatureHistory(sample.history), 48)
    available = data.correct["available_at"].notna()
    assert (data.correct.loc[available, "available_at"] <= data.requests.loc[available, "prediction_time"]).all()
    assert (data.correct.loc[available, "event_time"] <= data.requests.loc[available, "prediction_time"]).all()
    assert data.requests.loc[data.train, "label_end"].max() < data.requests.loc[data.test, "prediction_time"].min()
    assert not (data.train & data.test).any()
    leaky = data.leaky["event_time"].notna()
    assert (data.leaky.loc[leaky, "event_time"] > data.requests.loc[leaky, "prediction_time"]).any()
    metrics, predictions, context = evaluate(data)
    assert len(metrics) == 4 and context["future_test_rows"] > 0
    assert metrics[["tn", "fp", "fn", "tp"]].sum(axis=1).eq(len(predictions)).all()
    assert metrics["roc_auc"].between(0, 1).all()


def test_config_rejects_invalid_probability():
    with pytest.raises(ValueError, match="Probabilities"):
        replace(Config(), missing_probability=1.1)
