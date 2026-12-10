"""Historical eligibility, revision ordering and serving snapshot behavior."""

from datetime import timedelta, timezone
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from example import MAX_AGE, january, synthetic_history
from from_scratch import FeatureRecord, FeatureStore


@pytest.fixture
def store():
    return FeatureStore(synthetic_history(), max_age=MAX_AGE)


@pytest.mark.parametrize(
    "entity_id,day,count",
    [("A", 2, 2), ("A", 5, 5), ("A", 7, 9), ("B", 1, None), ("B", 5, 3), ("unknown", 5, None)],
)
def test_point_in_time_lookup(store, entity_id, day, count):
    result = store.historical_lookup(entity_id, january(day))
    if count is None:
        assert result is None
    else:
        assert result.count == count


def test_availability_includes_the_exact_publication_instant(store):
    publication = january(7)
    before = store.historical_lookup("A", publication - timedelta(microseconds=1))
    at = store.historical_lookup("A", publication)
    assert before.count == 5
    assert at.count == 9


def test_event_age_boundary_is_inclusive_offline_and_online():
    record = FeatureRecord("A", january(1), january(4), 0)
    store = FeatureStore([record], max_age=MAX_AGE)
    snapshot = store.materialize(january(4))
    boundary = january(5)
    after = boundary + timedelta(microseconds=1)
    assert store.historical_lookup("A", boundary) == snapshot.lookup("A", boundary) == record
    assert store.historical_lookup("A", after) is None
    assert snapshot.lookup("A", after) is None
    assert store.materialize(after).lookup("A", after) is None


def test_zero_max_age_only_accepts_event_available_at_exact_cutoff():
    record = FeatureRecord("A", january(1), january(1), 2)
    store = FeatureStore([record], max_age=timedelta(0))
    assert store.historical_lookup("A", january(1)) == record
    assert store.historical_lookup("A", january(1) + timedelta(microseconds=1)) is None


@pytest.mark.parametrize("reverse", [False, True])
def test_revision_order_uses_event_time_first_then_availability(reverse):
    original = FeatureRecord("A", january(3), january(3), 2)
    revision = FeatureRecord("A", january(3), january(5), 4)
    old_backfill = FeatureRecord("A", january(2), january(6), 7)
    history = [revision, old_backfill, original, revision]
    store = FeatureStore(reversed(history) if reverse else history, max_age=MAX_AGE)
    assert store.historical_lookup("A", january(4)) == original
    assert store.historical_lookup("A", january(5)) == revision
    assert store.historical_lookup("A", january(6)) == revision


def test_equal_instants_with_conflicting_counts_are_rejected():
    utc = january(1)
    local = utc.astimezone(timezone(timedelta(hours=-3)))
    original = FeatureRecord("A", utc, utc, 2)
    conflict = FeatureRecord("A", local, local, 3)
    with pytest.raises(ValueError, match="conflicting records"):
        FeatureStore([original, conflict], max_age=MAX_AGE)


def test_non_utc_aware_values_and_queries_use_the_same_instant():
    utc = january(1)
    local = utc.astimezone(timezone(timedelta(hours=-3)))
    record = FeatureRecord("A", local, local, 2)
    assert record.event_time.tzinfo is timezone.utc
    store = FeatureStore([record], max_age=MAX_AGE)
    assert store.historical_lookup("A", local) == store.materialize(utc).lookup("A", local) == record


@pytest.mark.parametrize("day", [1, 5, 7, 8])
def test_snapshots_agree_with_history_at_aligned_cutoffs(store, day):
    cutoff = january(day)
    snapshot = store.materialize(cutoff)
    for entity_id in ("A", "B", "unknown"):
        assert snapshot.lookup(entity_id, cutoff) == store.historical_lookup(entity_id, cutoff)


def test_online_snapshot_stays_unchanged_after_refresh(store):
    old_snapshot = store.materialize(january(5))
    refreshed = store.materialize(january(7))
    assert old_snapshot.lookup("A", january(7)).count == 5
    assert refreshed.lookup("A", january(7)).count == 9
    assert old_snapshot.lookup("B", january(7)) is None
    with pytest.raises(ValueError, match="materialization cutoff"):
        refreshed.lookup("A", january(5))


def test_empty_store_has_no_records():
    store = FeatureStore([], max_age=MAX_AGE)
    assert store.historical_lookup("A", january(5)) is None
    assert store.materialize(january(5)).lookup("A", january(5)) is None


@pytest.mark.parametrize(
    "entity_id,event_time,available_at,count,message",
    [
        (" ", january(1), january(2), 1, "entity_id"),
        ("A", january(1).replace(tzinfo=None), january(2), 1, "event_time"),
        ("A", january(1), january(2).replace(tzinfo=None), 1, "available_at"),
        ("A", january(2), january(1), 1, "available_at"),
        ("A", january(1), january(2), -1, "count"),
        ("A", january(1), january(2), True, "count"),
    ],
)
def test_invalid_feature_records_raise(entity_id, event_time, available_at, count, message):
    with pytest.raises(ValueError, match=message):
        FeatureRecord(entity_id, event_time, available_at, count)


@pytest.mark.parametrize("max_age", [timedelta(microseconds=-1), 4])
def test_invalid_max_age_raises(max_age):
    with pytest.raises(ValueError, match="max_age"):
        FeatureStore([], max_age=max_age)


def test_invalid_history_and_lookup_inputs_raise(store):
    naive = january(5).replace(tzinfo=None)
    with pytest.raises(ValueError, match="FeatureRecord"):
        FeatureStore([None], max_age=MAX_AGE)
    with pytest.raises(ValueError, match="prediction_time"):
        store.historical_lookup("A", naive)
    with pytest.raises(ValueError, match="cutoff"):
        store.materialize(naive)
    with pytest.raises(ValueError, match="request_time"):
        store.materialize(january(5)).lookup("A", naive)
    with pytest.raises(ValueError, match="entity_id"):
        store.materialize(january(5)).lookup("", january(5))
