"""Synthetic transactions, versioned feature history and online snapshots."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd


START = pd.Timestamp("2026-01-01T00:00:00Z")
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
HORIZON = DAY


@dataclass(frozen=True)
class Definition:
    unit: str
    description: str
    discrete: bool = False


FEATURES = {
    "count_24h": Definition("transactions", "Observed transactions in the preceding 24 hours", True),
    "count_7d": Definition("transactions", "Observed transactions in the preceding seven days", True),
    "mean_amount_30d": Definition("currency units", "Mean amount in the preceding 30 days"),
    "amount_7d": Definition("currency units", "Total amount in the preceding seven days"),
    "hours_since_last": Definition("hours", "Hours since the last observed transaction"),
    "failed_24h": Definition("transactions", "Failed transactions in the preceding 24 hours", True),
    "account_age_days": Definition("days", "Days since account creation"),
}
REGISTRY = {
    "v1": FEATURES,
    "v2": {**FEATURES, "count_7d": Definition("transactions", "Transactions of at least 100 currency units in seven days", True)},
}
KEYS = ["entity_id", "version", "event_time", "available_at"]


@dataclass(frozen=True)
class Config:
    seed: int = 42
    customers: int = 72
    days: int = 56
    transactions_per_day: float = 2.0
    median_amount: float = 65.0
    ingestion_hours: float = 1.25
    late_probability: float = 0.15
    late_hours: float = 15.0
    missing_probability: float = 0.04
    processing_hours: float = 0.5
    snapshot_failure: float = 0.07
    snapshot_hours: int = 12
    materialization_hours: int = 2
    ttl_hours: int = 48
    freshness_hours: int = 24

    def __post_init__(self) -> None:
        if not 2 <= self.customers <= 300 or not 10 <= self.days <= 100:
            raise ValueError("Use 2–300 customers and a duration of 10–100 days")
        if not 0 < self.transactions_per_day <= 20 or not 0 < self.median_amount < 100_000:
            raise ValueError("Transaction frequency and amount must be positive and bounded")
        for value in (self.late_probability, self.missing_probability, self.snapshot_failure):
            if not 0 <= value <= 1:
                raise ValueError("Probabilities must be between zero and one")
        for value in (self.ingestion_hours, self.late_hours, self.processing_hours):
            if not np.isfinite(value) or not 0 <= value <= 168:
                raise ValueError("Delays must be finite and between zero and 168 hours")
        if not 1 <= self.snapshot_hours <= 48 or not 1 <= self.materialization_hours <= 24:
            raise ValueError("Use 1–48 hour feature intervals and 1–24 hour refresh intervals")
        if not 0 <= self.freshness_hours <= self.ttl_hours:
            raise ValueError("Freshness must be non-negative and at most TTL")


@dataclass(frozen=True)
class Dataset:
    accounts: pd.DataFrame
    events: pd.DataFrame
    history: pd.DataFrame
    requests: pd.DataFrame


def utc(value: object) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware")
    return stamp.tz_convert("UTC")


def generate_events(config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.seed)
    entity_ids = [f"C{i:03d}" for i in range(config.customers)]
    rates = config.transactions_per_day * rng.uniform(0.45, 1.55, config.customers)
    failure_profiles = rng.uniform(0.015, 0.19, config.customers)
    created = START - pd.to_timedelta(rng.integers(45, 850, config.customers), unit="D")
    parts = []
    for entity, rate, probability in zip(entity_ids, rates, failure_profiles):
        size = rng.poisson(rate * (config.days + 30))
        event_time = START + pd.to_timedelta(rng.uniform(-720, config.days * 24, size), unit="h")
        base_delay = rng.exponential(1, size)
        late = rng.random(size) < config.late_probability
        amount = rng.lognormal(np.log(config.median_amount), 0.75, size).round(2)
        failed = rng.random(size) < np.minimum(0.8, probability * np.sqrt(amount / config.median_amount))
        parts.append(pd.DataFrame({
            "event_id": [f"{entity}-{i:04d}" for i in range(size)], "entity_id": entity,
            "event_time": event_time, "base_delay": base_delay, "late": late,
            "amount": amount, "failed": failed,
            "observed": rng.random(size) >= config.missing_probability,
        }))
    accounts = pd.DataFrame({"entity_id": entity_ids, "created_at": created, "rate": rates})
    return accounts, with_arrival_clocks(pd.concat(parts, ignore_index=True), config)


def with_arrival_clocks(events: pd.DataFrame, config: Config, multiplier: float = 1) -> pd.DataFrame:
    """Change delays while keeping event identities and standardized draws fixed."""
    if not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("Delay multiplier must be finite and non-negative")
    delays = (events["base_delay"] * config.ingestion_hours + events["late"] * config.late_hours) * multiplier
    result = events.assign(ingestion_time=events["event_time"] + pd.to_timedelta(delays, unit="h"))
    result["available_at"] = result["ingestion_time"] + config.processing_hours * HOUR
    return result.sort_values(["ingestion_time", "event_id"], ignore_index=True)


def _aggregate(group: pd.DataFrame, cutoffs: pd.DatetimeIndex, created_at: pd.Timestamp) -> pd.DataFrame:
    visible = group[group["observed"]]
    # NumPy comparisons keep the transaction and availability filters separate.
    times = visible["event_time"].to_numpy(dtype="datetime64[ns]")
    ready = visible["available_at"].to_numpy(dtype="datetime64[ns]")
    amount = visible["amount"].to_numpy()
    failed = visible["failed"].to_numpy(dtype=bool)
    rows = []
    for cutoff in cutoffs:
        at = cutoff.to_datetime64()
        known = (times < at) & (ready <= at)
        prev_day = known & (times >= at - np.timedelta64(1, "D"))
        prev_week = known & (times >= at - np.timedelta64(7, "D"))
        prev_month = known & (times >= at - np.timedelta64(30, "D"))
        elapsed = (at - times[known].max()) / np.timedelta64(1, "h") if known.any() else np.nan
        rows.append({
            "count_24h": int(prev_day.sum()), "count_7d": int(prev_week.sum()),
            "mean_amount_30d": float(amount[prev_month].mean()) if prev_month.any() else np.nan,
            "amount_7d": float(amount[prev_week].sum()), "hours_since_last": float(elapsed),
            "failed_24h": int((prev_day & failed).sum()),
            "account_age_days": (cutoff - created_at) / DAY,
            "count_3d": int((known & (times >= at - np.timedelta64(3, "D"))).sum()),
            "high_count_7d": int((prev_week & (amount >= 100)).sum()),
        })
    return pd.DataFrame(rows)


def compute_history(accounts: pd.DataFrame, events: pd.DataFrame, config: Config) -> pd.DataFrame:
    rng = np.random.default_rng(np.random.SeedSequence([config.seed, 1]))
    cutoffs = pd.date_range(START, START + config.days * DAY, freq=config.snapshot_hours * HOUR)
    groups = dict(tuple(events.groupby("entity_id")))
    parts = []
    for account in accounts.itertuples(index=False):
        data = _aggregate(groups.get(account.entity_id, events.iloc[:0]), cutoffs, account.created_at)
        data = data.assign(entity_id=account.entity_id, event_time=cutoffs,
                           available_at=cutoffs + config.processing_hours * HOUR,
                           source_failed=rng.random(len(cutoffs)) < config.snapshot_failure,
                           version="v1")
        parts.extend([data, data.assign(version="v2", count_7d=data["high_count_7d"])])
    return pd.concat(parts, ignore_index=True)


def prediction_requests(accounts: pd.DataFrame, events: pd.DataFrame, config: Config) -> pd.DataFrame:
    cutoffs = pd.date_range(START + 5 * DAY, START + (config.days - 2) * DAY, freq=DAY)
    groups = dict(tuple(events.loc[events["failed"]].groupby("entity_id")))
    rows = []
    for account in accounts.itertuples(index=False):
        failures = groups.get(account.entity_id, events.iloc[:0])["event_time"]
        for cutoff in cutoffs:
            target = int(((failures >= cutoff) & (failures < cutoff + HORIZON)).any())
            rows.append((account.entity_id, cutoff, cutoff + HORIZON, target))
    return pd.DataFrame(rows, columns=["entity_id", "prediction_time", "label_end", "target"])


def generate(config: Config) -> Dataset:
    accounts, events = generate_events(config)
    return Dataset(accounts, events, compute_history(accounts, events, config), prediction_requests(accounts, events, config))


@dataclass(frozen=True)
class Selection:
    record: pd.Series | None
    counts: dict[str, int]
    status: str


@dataclass(frozen=True)
class OnlineSnapshot:
    cutoff: pd.Timestamp
    publication_time: pd.Timestamp
    records: Mapping[str, pd.Series]

    def lookup(self, entity_id: str, request_time: object, ttl: pd.Timedelta) -> pd.Series | None:
        time = utc(request_time)
        if time < self.publication_time:
            raise ValueError("Snapshot is not published at the request time")
        if pd.isna(ttl) or ttl < pd.Timedelta(0):
            raise ValueError("TTL must be non-negative")
        row = self.records.get(entity_id)
        if row is None or time - row["event_time"] > ttl:
            return None
        return row.copy()


class FeatureHistory:
    """Historical frame indexed by entity and version, with in-memory materialization."""

    def __init__(self, rows: pd.DataFrame):
        required = {*KEYS, "source_failed", *FEATURES}
        if not required.issubset(rows):
            raise ValueError(f"Missing columns: {sorted(required - set(rows))}")
        data = rows.copy()
        for column in ("event_time", "available_at"):
            if not isinstance(data[column].dtype, pd.DatetimeTZDtype) or data[column].isna().any():
                raise ValueError(f"{column} must be timezone-aware and complete")
            data[column] = data[column].dt.tz_convert("UTC")
        if (data["available_at"] < data["event_time"]).any() or not data["version"].isin(REGISTRY).all():
            raise ValueError("Invalid availability or feature version")
        data = data.drop_duplicates()
        if data.duplicated(KEYS).any():
            raise ValueError("Conflicting revisions with the same entity, version and timestamps")
        self.rows = data.sort_values(["event_time", "available_at"], ignore_index=True)
        self._groups = dict(tuple(self.rows.groupby(["entity_id", "version"], sort=False)))

    def records(self, entity_id: str, version: str) -> pd.DataFrame:
        if version not in REGISTRY:
            raise ValueError(f"Unknown feature version: {version}")
        return self._groups.get((entity_id, version), self.rows.iloc[:0])

    def inspect(self, entity_id: str, cutoff: object, ttl: pd.Timedelta, *,
                version: str = "v1", respect_availability: bool = True,
                freshness: pd.Timedelta | None = None) -> Selection:
        at = utc(cutoff)
        if pd.isna(ttl) or ttl < pd.Timedelta(0) or (freshness is not None and not pd.Timedelta(0) <= freshness <= ttl):
            raise ValueError("Use a non-negative TTL and a freshness threshold at most TTL")
        data = self.records(entity_id, version)
        effective = data[data["event_time"] <= at]
        ready = effective[effective["available_at"] <= at] if respect_availability else effective
        published = ready[~ready["source_failed"]]
        valid = published[at - published["event_time"] <= ttl]
        counts = dict(entity=len(data), event_time=len(effective), availability=len(published), ttl=len(valid))
        if not valid.empty:
            record = valid.iloc[-1].copy()
            stale = freshness is not None and at - record["event_time"] > freshness
            return Selection(record, counts, "Stale" if stale else "Valid")
        current = ready[at - ready["event_time"] <= ttl]
        if current["source_failed"].any():
            status = "Source failure"
        elif (effective["available_at"] > at).any():
            status = "Pending"
        elif not published.empty:
            status = "Expired"
        else:
            status = "No record"
        return Selection(None, counts, status)

    def batch(self, requests: pd.DataFrame, ttl: pd.Timedelta, *, version: str = "v1",
              query_time: str = "prediction_time") -> pd.DataFrame:
        """Candidate join for small frames. Preserve request order and missing rows."""
        if version not in REGISTRY or pd.isna(ttl) or ttl < pd.Timedelta(0):
            raise ValueError("Use a registered version and a non-negative TTL")
        keys = requests[["entity_id", query_time]].reset_index(drop=True)
        keys[query_time] = pd.Series([utc(value) for value in keys[query_time]], index=keys.index,
                                     dtype="datetime64[ns, UTC]")
        candidates = keys.rename_axis("request_id").reset_index().merge(
            self.rows[(self.rows["version"] == version) & ~self.rows["source_failed"]], on="entity_id",
        )
        eligible = ((candidates["available_at"] <= candidates[query_time]) &
                    (candidates[query_time] - candidates["event_time"] <= ttl))
        selected = candidates.loc[eligible].sort_values(["event_time", "available_at"])
        selected = selected.drop_duplicates("request_id", keep="last").set_index("request_id")
        return selected.drop(columns=["entity_id", query_time]).reindex(keys.index)

    def materialize(self, cutoff: object, publication_time: object, ttl: pd.Timedelta, *,
                    version: str = "v1") -> OnlineSnapshot:
        at, published = utc(cutoff), utc(publication_time)
        if published < at or version not in REGISTRY or pd.isna(ttl) or ttl < pd.Timedelta(0):
            raise ValueError("Use ordered publication times, a registered version and non-negative TTL")
        selected = self.rows[(self.rows["version"] == version) & ~self.rows["source_failed"] &
                             (self.rows["available_at"] <= at) & (at - self.rows["event_time"] <= ttl)]
        selected = selected.drop_duplicates("entity_id", keep="last").set_index("entity_id", drop=False)
        return OnlineSnapshot(at, published, MappingProxyType({key: row for key, row in selected.iterrows()}))
