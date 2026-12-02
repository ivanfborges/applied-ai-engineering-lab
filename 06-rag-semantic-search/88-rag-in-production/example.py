"""Paired synthetic RAG serving simulation, not a production performance benchmark."""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
from statistics import mean

from from_scratch import Answer, ResponseCache, Scope, demo, nonnegative


TOPIC = Path(__file__).resolve().parent
DOCUMENTS = {
    "kb-v1": {"refund": "Refunds within 30 days.", "shipping": "Shipping takes 5 days.",
              "payment": "Cards accepted.", "support": "Support on weekdays."},
    "kb-v2": {"refund": "Refunds within 14 days.", "shipping": "Shipping takes 3 days.",
              "payment": "Cards accepted.", "support": "Support on weekdays."},
}
# Arbitrary monetary units, not provider prices. Failed/timed-out attempts pay
# the full configured charge: intentionally conservative, not a billing model.
CHARGES = {"request": 0.0001, "cache_read": 0.00001, "retrieval": 0.0002,
           "primary": 0.002, "fallback": 0.0008, "validation": 0.00005,
           "cache_write": 0.00002}


@dataclass(frozen=True)
class Request:
    request_id: int
    arrival_ms: float
    query: str
    scope: Scope
    retrieval_ms: float
    primary_ms: float
    fallback_ms: float
    retrieval_failure: bool = False
    primary_failure: bool = False
    fallback_failure: bool = False
    primary_wrong: bool = False
    fallback_wrong: bool = False

    def __post_init__(self):
        if type(self.request_id) is not int or self.request_id < 0:
            raise ValueError("request_id must be a nonnegative integer")
        if not isinstance(self.scope, Scope) or not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("request needs a query and Scope")
        if self.scope.kb_version not in DOCUMENTS:
            raise ValueError("unknown knowledge snapshot")
        for name in ("arrival_ms", "retrieval_ms", "primary_ms", "fallback_ms"):
            nonnegative(getattr(self, name), name)
        for name in ("retrieval_failure", "primary_failure", "fallback_failure",
                     "primary_wrong", "fallback_wrong"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")


@dataclass(frozen=True)
class Config:
    name: str = "versioned-cache-fallback"
    cache: bool = True
    fallback: bool = True
    version_key: bool = True
    ttl_ms: float = 30_000
    deadline_ms: float = 1200
    primary_cap_ms: float = 650
    validation_ms: float = 20

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("configuration needs a name")
        for name in ("cache", "fallback", "version_key"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("ttl_ms", "deadline_ms", "primary_cap_ms", "validation_ms"):
            if nonnegative(getattr(self, name), name) == 0:
                raise ValueError(f"{name} must be positive")


def workload(n: int = 500, seed: int = 88) -> tuple[Request, ...]:
    if type(n) is not int or n < 2 or type(seed) is not int:
        raise ValueError("n must be an integer >= 2 and seed an integer")
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        version = "kb-v1" if i < n // 2 else "kb-v2"
        scope = Scope("shop-a" if i % 5 else "shop-b",
                      "readers-v1" if i % 7 else "readers-v2", version)
        query = rng.choices(["refund", "shipping", "payment", "support", "unknown"],
                            [0.50, 0.23, 0.12, 0.10, 0.05])[0]
        rows.append(Request(i, i * 2000, query, scope, rng.uniform(80, 180),
                            rng.lognormvariate(6.1, 0.55), rng.uniform(180, 400),
                            rng.random() < 0.05, rng.random() < 0.12,
                            rng.random() < 0.08, rng.random() < 0.07,
                            rng.random() < 0.12))
    return tuple(rows)


def simulate(requests: tuple[Request, ...], config: Config) -> list[dict]:
    """No random draws during serving: all potential outcomes belong to requests."""
    if not isinstance(config, Config) or not requests:
        raise ValueError("provide a Config and a nonempty workload")
    cache = ResponseCache(config.ttl_ms)
    rows, previous_finish, seen = [], -math.inf, set()
    for request in requests:
        if not isinstance(request, Request):
            raise ValueError("workload must contain Requests")
        if request.request_id in seen or request.arrival_ms < previous_finish:
            raise ValueError("requests must have unique IDs and non-overlapping ordered arrivals")
        seen.add(request.request_id)
        elapsed, cost, stages = 0.0, 0.0, []

        def spend(stage, duration, charge, cap=None):
            nonlocal elapsed, cost
            remaining = max(0.0, config.deadline_ms - elapsed)
            budget = remaining if cap is None else min(remaining, max(0.0, cap))
            if budget <= 0:
                return False
            used = min(duration, budget)
            elapsed += used
            cost += charge
            complete = duration <= budget
            stages.append({"stage": stage, "duration_ms": used,
                           "charge": charge, "completed": complete})
            return complete

        spend("request", 5, CHARGES["request"])
        scope = request.scope if config.version_key else replace(request.scope, kb_version="unversioned-control")
        answer, hit, fallback_used, status = None, False, False, "deadline"
        can_continue = True
        if config.cache:
            can_continue = spend("cache_read", 2, CHARGES["cache_read"])
            entry = cache.exact(request.query, scope, request.arrival_ms + elapsed) if can_continue else None
            if entry:
                answer, hit, status = entry.answer, True, "answered"
        if answer is None and can_continue:
            retrieved = spend("retrieval", request.retrieval_ms, CHARGES["retrieval"])
            reference = DOCUMENTS[request.scope.kb_version].get(request.query)
            if not retrieved:
                status = "deadline"
            elif request.retrieval_failure:
                status = "retrieval_error"
            elif reference is None:
                status = "no_evidence"
            else:
                remaining = config.deadline_ms - elapsed - config.validation_ms
                primary_budget = min(config.primary_cap_ms, max(0.0, remaining))
                attempted = primary_budget > 0
                primary_ok = spend("primary", request.primary_ms, CHARGES["primary"], primary_budget) if attempted else False
                generated, wrong = primary_ok and not request.primary_failure, request.primary_wrong
                if not generated and config.fallback and config.deadline_ms - elapsed > config.validation_ms:
                    fallback_used = True
                    generated = spend("fallback", request.fallback_ms, CHARGES["fallback"],
                                      config.deadline_ms - elapsed - config.validation_ms)
                    generated = generated and not request.fallback_failure
                    wrong = request.fallback_wrong
                if generated and spend("validation", config.validation_ms, CHARGES["validation"]):
                    # A provenance/shape gate cannot detect the planted semantic error.
                    answer = Answer("Incorrect fictional answer." if wrong else reference,
                                    request.query, request.scope.kb_version)
                    status = "answered"
                    if config.cache and spend("cache_write", 1, CHARGES["cache_write"]):
                        cache.put(request.query, scope, answer, request.arrival_ms + elapsed)
                else:
                    status = "generation_failed" if elapsed < config.deadline_ms else "deadline"
        reference = DOCUMENTS[request.scope.kb_version].get(request.query)
        correct = answer is not None and answer.text == reference
        stale = answer is not None and answer.source_version != request.scope.kb_version
        rows.append({"request_id": request.request_id, "tenant": request.scope.tenant,
                     "authorization_revision": request.scope.authorization_revision,
                     "kb_version": request.scope.kb_version, "status": status,
                     "latency_ms": elapsed, "cost_units": cost, "cache_hit": hit,
                     "fallback_attempted": fallback_used, "answer": asdict(answer) if answer else None,
                     "correct": correct, "stale": stale, "stages": stages})
        previous_finish = request.arrival_ms + elapsed
    return rows


def percentile(values, probability: float) -> float:
    values = list(values)
    if not values or isinstance(probability, bool) or not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("percentile needs values and a probability in [0, 1]")
    ordered = sorted(nonnegative(v, "latency") for v in values)
    index = probability * (len(ordered) - 1)
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (index - low) * (ordered[high] - ordered[low])


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("cannot summarize an empty workload")
    n = len(rows)
    answered = sum(row["answer"] is not None for row in rows)
    correct = sum(row["correct"] for row in rows)
    cost = math.fsum(row["cost_units"] for row in rows)
    hits = [row for row in rows if row["cache_hit"]]
    return {
        "requests": n, "answered": answered, "correct": correct,
        "answer_rate": answered / n, "correct_per_request": correct / n,
        "correct_per_answer": correct / answered if answered else None,
        "abstention_rate": (n - answered) / n,
        "cache_hit_rate": len(hits) / n,
        "correct_cache_hit_rate": sum(row["correct"] for row in hits) / len(hits) if hits else None,
        "stale_answer_rate": sum(row["stale"] for row in rows) / n,
        "fallback_rate": sum(row["fallback_attempted"] for row in rows) / n,
        "mean_latency_ms": mean(row["latency_ms"] for row in rows),
        "p95_latency_ms": percentile([row["latency_ms"] for row in rows], 0.95),
        "p99_latency_ms": percentile([row["latency_ms"] for row in rows], 0.99),
        "total_cost_units": cost,
        "cost_per_correct_answer": cost / correct if correct else None,
    }


def paired_quality(baseline: list[dict], candidate: list[dict]) -> dict:
    if not baseline or [r["request_id"] for r in baseline] != [r["request_id"] for r in candidate]:
        raise ValueError("paired evaluation requires identical nonempty ordered request IDs")
    return {
        "gained_correct": sum(not a["correct"] and b["correct"] for a, b in zip(baseline, candidate)),
        "lost_correct": sum(a["correct"] and not b["correct"] for a, b in zip(baseline, candidate)),
        "both_correct": sum(a["correct"] and b["correct"] for a, b in zip(baseline, candidate)),
        "both_incorrect_or_abstained": sum(not a["correct"] and not b["correct"] for a, b in zip(baseline, candidate)),
    }


def run_comparison(n=500, seed=88) -> dict:
    requests = workload(n, seed)
    configurations = [Config("no-cache-no-fallback", cache=False, fallback=False),
                      Config("no-cache-fallback", cache=False),
                      Config(), Config("unversioned-cache-control", version_key=False)]
    comparisons = []
    for config in configurations:
        rows = simulate(requests, config)
        comparisons.append({"configuration": asdict(config), "metrics": summarize(rows),
                            "by_snapshot": {version: summarize([r for r in rows if r["kb_version"] == version])
                                            for version in DOCUMENTS}, "rows": rows})
    baseline = comparisons[1]["rows"]
    for comparison in comparisons:
        comparison["paired_vs_no_cache_fallback"] = paired_quality(baseline, comparison["rows"])
    source_hashes = {name: hashlib.sha256((TOPIC / name).read_bytes()).hexdigest()
                     for name in ("example.py", "from_scratch.py")}
    return {"recorded_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "platform": platform.platform(),
            "source_sha256": source_hashes, "seed": seed, "synthetic": True,
            "hypothesis": "Cache reuse reduces modeled work; fallback changes coverage; omitting KB version permits stale reuse.",
            "limitations": "Serial synthetic fixtures; no LLM, queueing, service timing, real billing or human validation.",
            "interpretation_status": "author review required", "charges": CHARGES,
            "documents": DOCUMENTS, "workload": [asdict(r) for r in requests],
            "comparisons": comparisons, "semantic_control": demo()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--seed", type=int, default=88)
    parser.add_argument("--save", action="store_true", help="Save a new ignored dated JSON record")
    args = parser.parse_args()
    try:
        report = run_comparison(args.requests, args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    print("SYNTHETIC modeled milliseconds and hypothetical cost units; author review required")
    for result in report["comparisons"]:
        print(result["configuration"]["name"], json.dumps(result["metrics"], sort_keys=True, allow_nan=False))
    print("semantic_control", json.dumps(report["semantic_control"], allow_nan=False))
    if args.save:
        target = TOPIC / "outputs" / (datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ") + ".json")
        target.parent.mkdir(exist_ok=True)
        with target.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
        print(f"Saved ignored record: {target}")


if __name__ == "__main__":
    main()
