"""In-memory history and serving snapshots for one transaction-count feature."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import MappingProxyType


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _validate_entity(entity_id: str) -> None:
    if not isinstance(entity_id, str) or not entity_id.strip():
        raise ValueError("entity_id must be a non-empty string")


@dataclass(frozen=True)
class FeatureRecord:
    entity_id: str
    event_time: datetime
    available_at: datetime
    count: int

    def __post_init__(self) -> None:
        _validate_entity(self.entity_id)
        event_time = _utc(self.event_time, "event_time")
        available_at = _utc(self.available_at, "available_at")
        if available_at < event_time:
            raise ValueError("available_at must be on or after event_time")
        if type(self.count) is not int or self.count < 0:
            raise ValueError("count must be a non-negative integer")
        object.__setattr__(self, "event_time", event_time)
        object.__setattr__(self, "available_at", available_at)


@dataclass(frozen=True)
class OnlineSnapshot:
    """One read-only materialization produced by FeatureStore.materialize."""

    cutoff: datetime
    max_age: timedelta
    _records: Mapping[str, FeatureRecord]

    def lookup(self, entity_id: str, request_time: datetime) -> FeatureRecord | None:
        _validate_entity(entity_id)
        request_time = _utc(request_time, "request_time")
        if request_time < self.cutoff:
            raise ValueError("request_time must be on or after the materialization cutoff")
        record = self._records.get(entity_id)
        if record is None or request_time - record.event_time > self.max_age:
            return None
        return record


class FeatureStore:
    """One fixed feature definition with an inclusive event-age limit."""

    def __init__(self, records: Iterable[FeatureRecord], *, max_age: timedelta) -> None:
        if not isinstance(max_age, timedelta) or max_age < timedelta(0):
            raise ValueError("max_age must be a non-negative timedelta")
        self._max_age = max_age
        self._history: dict[str, dict[tuple[datetime, datetime], FeatureRecord]] = {}
        for record in records:
            if not isinstance(record, FeatureRecord):
                raise ValueError("history must contain FeatureRecord instances")
            history = self._history.setdefault(record.entity_id, {})
            key = record.event_time, record.available_at
            if history.setdefault(key, record) != record:
                raise ValueError(f"conflicting records at {key} for {record.entity_id}")

    def _latest_eligible(self, entity_id: str, cutoff: datetime) -> FeatureRecord | None:
        eligible = (
            record
            for record in self._history.get(entity_id, {}).values()
            if record.available_at <= cutoff
            and cutoff - record.event_time <= self._max_age
        )
        # Availability is validated to be at or after the event, so the first
        # condition excludes future events as well as late publications.
        return max(
            eligible,
            key=lambda record: (record.event_time, record.available_at),
            default=None,
        )

    def historical_lookup(self, entity_id: str, prediction_time: datetime) -> FeatureRecord | None:
        _validate_entity(entity_id)
        return self._latest_eligible(entity_id, _utc(prediction_time, "prediction_time"))

    def materialize(self, cutoff: datetime) -> OnlineSnapshot:
        cutoff = _utc(cutoff, "cutoff")
        records = {}
        for entity_id in self._history:
            record = self._latest_eligible(entity_id, cutoff)
            if record is not None:
                records[entity_id] = record
        return OnlineSnapshot(cutoff, self._max_age, MappingProxyType(records))
