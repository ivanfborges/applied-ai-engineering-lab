"""Compare temporal retrieval rules on fixed synthetic feature records."""

from datetime import datetime, timedelta, timezone
import platform

from from_scratch import FeatureRecord, FeatureStore


MAX_AGE = timedelta(days=4)


def january(day: int) -> datetime:
    return datetime(2026, 1, day, tzinfo=timezone.utc)


def synthetic_history() -> tuple[FeatureRecord, ...]:
    return (
        FeatureRecord("A", january(1), january(1), 2),
        FeatureRecord("A", january(3), january(3), 5),
        FeatureRecord("A", january(4), january(7), 9),
        FeatureRecord("A", january(8), january(8), 12),
        FeatureRecord("B", january(2), january(2), 3),
        FeatureRecord("B", january(8), january(8), 8),
    )


def describe(record: FeatureRecord | None) -> str:
    return "missing" if record is None else str(record.count)


def main() -> None:
    history = synthetic_history()
    store = FeatureStore(history, max_age=MAX_AGE)
    requests = [("A", 2), ("A", 5), ("B", 1), ("B", 5)]

    print(f"Synthetic transaction-count snapshots | Python {platform.python_version()}")
    print(f"{'Entity':<8}{'UTC date':<12}{'Point-in-time':>14}{'Event time only':>17}{'Latest overall':>17}")
    for entity_id, day in requests:
        cutoff = january(day)
        entity_history = [record for record in history if record.entity_id == entity_id]
        latest = max(entity_history, key=lambda record: (record.event_time, record.available_at))
        event_time_only = max(
            (record for record in entity_history if timedelta(0) <= cutoff - record.event_time <= MAX_AGE),
            key=lambda record: (record.event_time, record.available_at),
            default=None,
        )
        historical = store.historical_lookup(entity_id, cutoff)
        print(
            f"{entity_id:<8}{cutoff.date().isoformat():<12}{describe(historical):>14}"
            f"{describe(event_time_only):>17}{describe(latest):>17}"
        )

    jan5_snapshot = store.materialize(january(5))
    jan7_snapshot = store.materialize(january(7))
    print("\nHistorical lookup vs. online materialization (UTC):")
    for entity_id, day in [("A", 5), ("B", 5), ("A", 7), ("B", 7)]:
        cutoff = january(day)
        historical = store.historical_lookup(entity_id, cutoff)
        served = jan5_snapshot.lookup(entity_id, cutoff)
        refreshed = "n/a" if day == 5 else describe(jan7_snapshot.lookup(entity_id, cutoff))
        print(
            f"{entity_id} Jan {day}: historical={describe(historical)}, "
            f"Jan 5 snapshot={describe(served)}, Jan 7 snapshot={refreshed}"
        )


if __name__ == "__main__":
    main()
