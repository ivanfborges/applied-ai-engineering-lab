"""Freshness, parity, availability and dependency experiments."""

import networkx as nx
import numpy as np
import pandas as pd

from .simulation import DAY, HOUR, START, Config, Dataset, FeatureHistory, compute_history, with_arrival_clocks


PARITY_CASES = ("Aligned", "Window", "Inclusion", "Normalization", "Missing default", "Version", "Stale snapshot")
STATUS_ORDER = ("Valid", "Stale", "Expired", "No record", "Pending", "Source failure")


def arrival_window(data: Dataset) -> pd.DataFrame:
    window = data.events[data.events["event_time"].between(START + 2 * DAY, START + 5 * DAY)]
    return window.iloc[::2]


def arrival_history(data: Dataset, config: Config, multiplier: float) -> tuple[str, FeatureHistory]:
    account = data.accounts.head(1)
    entity = account.iloc[0]["entity_id"]
    events = data.events.loc[data.events["entity_id"] == entity]
    clocked = with_arrival_clocks(events, config, multiplier)
    return entity, FeatureHistory(compute_history(account, clocked, config))


def retrieval_trace(data: Dataset, history: FeatureHistory, entity: str, cutoff: pd.Timestamp, ttl: pd.Timedelta) -> dict:
    selection = history.inspect(entity, cutoff, ttl)
    snapshot = history.materialize(cutoff, cutoff + HOUR, ttl)
    online = snapshot.lookup(entity, cutoff + HOUR, ttl)
    raw = data.events[data.events["entity_id"] == entity]
    window = raw[(raw["event_time"] >= cutoff - 7 * DAY) & (raw["event_time"] < cutoff) &
                 (raw["available_at"] <= cutoff) & raw["observed"]]
    return {"counts": {**selection.counts, "selected": int(selection.record is not None), "snapshot_probes": 1,
                       "raw_scanned": len(raw), "raw_eligible": len(window)},
            "historical_count_7d": None if selection.record is None else selection.record["count_7d"],
            "online_count_7d": None if online is None else online["count_7d"], "raw_count_7d": len(window),
            "raw_rows_checked_for_entity": len(data.events), "cutoff": cutoff, "publication": cutoff + HOUR}


def freshness_replay(interval: int, delay: int, *, period: int = 2880,
                     source_interval: int = 30, publish_delay: int = 0,
                     failure_rate: float = 0, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one virtual minute at a time. Jobs use source state at their cutoff."""
    if min(interval, source_interval, period) < 1 or min(delay, publish_delay) < 0 or not 0 <= failure_rate <= 1:
        raise ValueError("Intervals must be positive, delays non-negative and failures in [0, 1]")
    minutes = np.arange(period)
    # Aligned job times reuse the same random draw across refresh strategies.
    draws = np.random.default_rng(seed).random(period)
    jobs = []
    for cutoff in range(0, period, interval):
        effective = (cutoff - delay) // source_interval * source_interval
        outcome = "Failed" if draws[cutoff] < failure_rate else "Published" if effective >= 0 else "No source"
        jobs.append((cutoff, cutoff + publish_delay, effective, outcome))
    schedule = pd.DataFrame(jobs, columns=["cutoff", "publication", "effective", "outcome"])
    completed = schedule[(schedule["outcome"] == "Published") & (schedule["publication"] < period)]
    reads = pd.merge_asof(pd.DataFrame({"minute": minutes}), completed, left_on="minute", right_on="publication")
    reads["age"] = reads["minute"] - reads["effective"]
    reads["publication_age"] = reads["minute"] - reads["publication"]
    reads["materialization_lag"] = reads["publication"] - (reads["effective"] + delay)
    return reads, schedule


def freshness_metrics(reads: pd.DataFrame, jobs: pd.DataFrame, max_age: int) -> dict:
    if max_age < 0:
        raise ValueError("Maximum feature age must be non-negative")
    ages = reads["age"].dropna()
    return {
        "reads": len(reads), "present_reads": len(ages),
        "mean_age": ages.mean(), "median_age": ages.median(), "p95_age": ages.quantile(.95),
        "max_age": ages.max(), "stale_rate": float((ages > max_age).mean()),
        "missing_rate": float(reads["age"].isna().mean()),
        "mean_publication_age": reads["publication_age"].mean(),
        "mean_materialization_lag": reads["materialization_lag"].mean(),
        "attempted_jobs": len(jobs), "failed_jobs": int(jobs["outcome"].eq("Failed").sum()),
        "published_jobs": int(((jobs["outcome"] == "Published") & (jobs["publication"] < len(reads))).sum()),
    }


def freshness_strategies(interval: int, delay: int, failure: float, seed: int, *, period: int = 1440) -> dict:
    variants = {
        "Streaming-like": (30, 0, 0), "Frequent batch": (interval, 0, 0),
        "Infrequent batch": (interval * 3, 0, 0), "Delayed publish": (interval, max(1, interval // 2), 0),
        "Failed jobs": (interval, 0, failure),
    }
    return {name: freshness_replay(refresh, delay, period=period, publish_delay=publish,
                                  failure_rate=failed, seed=seed)
            for name, (refresh, publish, failed) in variants.items()}


def freshness_grid(intervals: list[int], delays: list[int], thresholds: list[int], *,
                   seed: int, failure: float = 0, period: int = 1440) -> dict:
    """Axes are delay rows and refresh-interval columns. Replay each pair once."""
    if not intervals or not delays or not thresholds or min(thresholds) < 0:
        raise ValueError("Supply a non-empty grid and non-negative thresholds")
    rates = {threshold: [] for threshold in thresholds}
    mean_age, missing = [], []
    for delay in delays:
        rows = {threshold: [] for threshold in thresholds}
        means, gaps = [], []
        for interval in intervals:
            reads, _ = freshness_replay(interval, delay, period=period, seed=seed, failure_rate=failure)
            ages = reads["age"].dropna()
            means.append(float(ages.mean()))
            gaps.append(float(reads["age"].isna().mean()))
            for threshold in thresholds:
                rows[threshold].append(float((ages > threshold).mean()))
        for threshold in thresholds:
            rates[threshold].append(rows[threshold])
        mean_age.append(means)
        missing.append(gaps)
    return {"intervals": intervals, "delays": delays, "rates": rates, "mean_age": mean_age, "missing": missing}


def availability(history: FeatureHistory, entities: list[str], cutoffs: pd.DatetimeIndex,
                 ttl_hours: int, freshness_hours: int) -> pd.DataFrame:
    result = []
    for entity in entities:
        for cutoff in cutoffs:
            selected = history.inspect(entity, cutoff, ttl_hours * HOUR, freshness=min(freshness_hours, ttl_hours) * HOUR)
            age = (cutoff - selected.record["event_time"]) / HOUR if selected.record is not None else np.nan
            result.append((entity, cutoff, selected.status, age))
    return pd.DataFrame(result, columns=["entity_id", "prediction_time", "status", "age_hours"])


def coverage_metrics(rows: pd.DataFrame) -> dict:
    shares = rows["status"].value_counts(normalize=True).reindex(STATUS_ORDER, fill_value=0)
    present = shares["Valid"] + shares["Stale"]
    return {"requests": len(rows), "availability_rate": present, "valid_coverage": shares["Valid"],
            "stale_rate": shares["Stale"], "expiration_rate": shares["Expired"],
            "missing_rate": shares[["No record", "Pending", "Source failure"]].sum(),
            "mean_age_hours": rows["age_hours"].mean(), "status_share": shares.to_dict()}


def parity_metrics(pairs: pd.DataFrame, tolerance: float) -> dict:
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and non-negative")
    comparable = pairs["offline"].notna() & pairs["online"].notna()
    delta = (pairs.loc[comparable, "online"] - pairs.loc[comparable, "offline"]).abs()
    return {"pairs": len(pairs), "both_present": len(delta), "exact_match": float(delta.eq(0).mean()),
            "tolerance_match": float(delta.le(tolerance).mean()), "mae": float(delta.mean()),
            "rmse": float(np.sqrt(delta.pow(2).mean())),
            "missing_mismatch": float((pairs["offline"].isna() ^ pairs["online"].isna()).mean()),
            "version_mismatch": float(pairs["offline_version"].ne(pairs["online_version"]).mean())}


def parity_fixture(data: Dataset, history: FeatureHistory, ttl_hours: int) -> pd.DataFrame:
    observed = data.requests.iloc[::3].reset_index(drop=True)
    reference = history.batch(observed, ttl_hours * HOUR)
    old = history.batch(observed.assign(prediction_time=observed["prediction_time"] - 24 * HOUR), ttl_hours * HOUR)
    older = old["count_7d"].where(observed["prediction_time"] - old["event_time"] <= ttl_hours * HOUR)
    versioned = history.batch(observed, ttl_hours * HOUR, version="v2")
    field_outage = np.random.default_rng(302).random(len(reference)) < .13
    return observed.assign(count=reference["count_7d"], short=reference["count_3d"],
                           high=reference["high_count_7d"], versioned=versioned["count_7d"],
                           stale=older, mean_amount=reference["mean_amount_30d"].mask(field_outage))


def parity_pairs(fixture: pd.DataFrame, case: str, severity: float = 1) -> pd.DataFrame:
    if case not in PARITY_CASES or not 0 <= severity <= 1:
        raise ValueError("Choose a parity case and severity in [0, 1]")
    pairs = fixture[["entity_id", "prediction_time"]].copy()
    pairs["offline"] = fixture["count"]
    alternate = {
        "Aligned": fixture["count"], "Window": fixture["short"], "Inclusion": fixture["high"],
        "Normalization": fixture["count"] / 4, "Missing default": fixture["mean_amount"].fillna(0),
        "Version": fixture["versioned"], "Stale snapshot": fixture["stale"],
    }[case]
    if case == "Normalization":
        pairs["offline"] = fixture["count"] / 7
    if case == "Missing default":
        pairs["offline"] = fixture["mean_amount"]
    impacted = np.random.default_rng(501).random(len(pairs)) < severity
    pairs["online"] = pairs["offline"].where(~impacted, alternate)
    pairs["offline_version"] = "v1"
    pairs["online_version"] = np.where(impacted & (case == "Version"), "v2", "v1")
    return pairs


def drift_cohorts(data: Dataset, fixture: pd.DataFrame) -> dict[str, pd.Series]:
    sorted_ids = data.accounts.sort_values("rate")["entity_id"].tolist()
    n = max(1, len(sorted_ids) // 3)
    return {"Low-activity cohort": fixture.loc[fixture["entity_id"].isin(sorted_ids[:n]), "count"].dropna(),
            "High-activity cohort": fixture.loc[fixture["entity_id"].isin(sorted_ids[-n:]), "count"].dropna()}


def dependency_graph(stage: str) -> tuple[nx.DiGraph, set[str]]:
    """An unversioned edit reaches all descendants of the shared definition."""
    if stage not in ("Baseline", "Breaking edit", "Versioned migration"):
        raise ValueError("Unknown migration stage")
    graph = nx.DiGraph()
    graph.add_edges_from([
        ("Transactions", "Rolling windows"), ("Account data", "Rolling windows"),
        ("Documents", "Document pipeline"), ("Rolling windows", "Activity v1"),
        ("Rolling windows", "Account age v1"), ("Document pipeline", "Document signals v1"),
        ("Activity v1", "Risk group"), ("Activity v1", "Engagement group"),
        ("Account age v1", "Risk group"), ("Document signals v1", "Routing group"),
        ("Risk group", "Fraud detection"), ("Risk group", "Credit risk"),
        ("Engagement group", "Customer churn"), ("Engagement group", "Recommendations"),
        ("Routing group", "Document routing"),
    ])
    if stage == "Versioned migration":
        graph.remove_edge("Engagement group", "Recommendations")
        graph.add_edges_from([("Rolling windows", "Activity v2"), ("Activity v2", "Engagement v2"),
                              ("Engagement v2", "Recommendations")])
        affected = {"Activity v2", *nx.descendants(graph, "Activity v2")}
    elif stage == "Breaking edit":
        affected = {"Activity v1", *nx.descendants(graph, "Activity v1")}
    else:
        affected = set()
    return graph, affected
