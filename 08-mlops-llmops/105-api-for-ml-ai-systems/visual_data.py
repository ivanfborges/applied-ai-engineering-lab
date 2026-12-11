"""Evidence and bounded experiments for the Day 105 visual lab."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from time import perf_counter, sleep

import numpy as np
from fastapi.testclient import TestClient
from pydantic import ValidationError

from example import MODEL_VERSION, PredictRequest, app, create_app, synthetic_score


VALID = {"monthly_income": 8000, "debt_ratio": 0.35, "credit_score": 720}
FEATURES = {
    "monthly_income": "number, 0 < x ≤ 1,000,000 BRL/month",
    "debt_ratio": "number, 0 ≤ x ≤ 1",
    "credit_score": "integer, 300 ≤ x ≤ 850",
}
STAGES = ("Network", "Queue", "Validation", "Preprocessing", "Inference", "Postprocessing", "Serialization")
WORKLOADS = ("Normal", "Slower inference", "Queue saturation", "Cold starts", "Slow upstream")
EXECUTION_MODES = ("Blocking in async", "Nonblocking async", "Bounded thread pool", "Bounded async")
RETRY_POLICIES = ("Immediate", "Exponential", "Full jitter")


def contract_cases():
    """Collect actual responses and replay safe, authored payloads."""
    cases = (
        ("Valid input", VALID, 200),
        ("Missing field", {key: value for key, value in VALID.items() if key != "credit_score"}, 422),
        ("Incorrect type", {**VALID, "credit_score": "720"}, 422),
        ("Out of range", {**VALID, "debt_ratio": 1.5}, 422),
        ("Unexpected field", {**VALID, "unknown_feature": 1}, 422),
        ("Numeric strings", {key: str(value) for key, value in VALID.items()}, 422),
    )
    calls = []

    def score(request):
        calls.append(request)
        return synthetic_score(request)

    rows = []
    with TestClient(create_app(score)) as client:
        for name, payload, expected in cases:
            calls.clear()
            response = client.post("/v1/predict", json=payload)
            body = response.json()
            try:
                PredictRequest.model_validate(payload, strict=False)
                permissive = True
            except ValidationError:
                permissive = False

            fields = {key: "Accepted" for key in FEATURES}
            try:
                PredictRequest.model_validate(payload)
            except ValidationError as exc:
                for error in exc.errors(include_input=False):
                    field = str(error["loc"][0])
                    fields[field] = error["type"]
            rows.append(
                {
                    "scenario": name,
                    "payload": payload,
                    "expected": expected,
                    "observed": response.status_code,
                    "inference_attempted": bool(calls),
                    "response": body,
                    "fields": fields,
                    "permissive_accepted": permissive,
                }
            )
    return rows


def failure_cases():
    """Combine actual local API behavior with two explicitly conceptual edges."""
    calls = []

    def instrumented(request):
        calls.append(request)
        return synthetic_score(request)

    def fail(request):
        calls.append(request)
        raise RuntimeError("Synthetic predictor failure")

    observed = (
        (200, "Response serialization", create_app(instrumented), VALID, "Consume the typed result."),
        (422, "Request schema", create_app(instrumented), {}, "Correct the request before resubmitting."),
        (500, "Model inference", create_app(fail), VALID, "Investigate using the correlation ID."),
        (503, "Model readiness", create_app(None), VALID, "Consider bounded retry if the operation is safe."),
    )
    rows = []
    for expected, origin, api, payload, behavior in observed:
        calls.clear()
        with TestClient(api, raise_server_exceptions=False) as client:
            response = client.post("/v1/predict", json=payload)
        body = response.json()
        error = body.get("error")
        rows.append(
            {
                "status": response.status_code,
                "expected": expected,
                "code": error["code"] if error else "—",
                "origin": origin,
                "inference": "Yes" if calls else "No",
                "retry": ("Conditional" if error["retryable"] else "No") if error else "—",
                "client": behavior,
                "evidence": "Observed ASGI",
            }
        )
    rows.extend(
        (
            {
                "status": 429, "expected": 429, "code": "RATE_LIMITED", "origin": "Gateway quota",
                "inference": "No (this scenario)", "retry": "Conditional",
                "client": "Respect Retry-After when supplied and lower request pressure.",
                "evidence": "Conceptual",
            },
            {
                "status": 504, "expected": 504, "code": "UPSTREAM_TIMEOUT", "origin": "Upstream gateway",
                "inference": "Unknown", "retry": "Conditional",
                "client": "Check operation outcome and remaining deadline before retrying.",
                "evidence": "Conceptual",
            },
        )
    )
    return sorted(rows, key=lambda row: row["status"])


def observe_readiness():
    rows = []
    for label, api in (("Ready", app), ("Model absent", create_app(None))):
        with TestClient(api) as client:
            rows.append(
                {
                    "state": label,
                    "liveness": client.get("/health/live").status_code,
                    "readiness": client.get("/health/ready").status_code,
                    "prediction": client.post("/v1/predict", json=VALID).status_code,
                }
            )
    return rows


def little_law(throughput, response_time):
    rate, time = np.asarray(throughput, dtype=float), np.asarray(response_time, dtype=float)
    if not np.all(np.isfinite(rate) & (rate >= 0)) or not np.all(np.isfinite(time) & (time >= 0)):
        raise ValueError("Throughput and response time must be finite and nonnegative.")
    return rate * time


def mm1(arrival_rate, service_rate):
    """Stationary M/M/1 expectations. Undefined at and above saturation."""
    rates = (arrival_rate, service_rate)
    if not all(map(isfinite, rates)) or not 0 <= arrival_rate < service_rate:
        raise ValueError("Stationary M/M/1 requires finite rates with 0 <= arrival < service.")
    rho = arrival_rate / service_rate
    response = 1 / (service_rate - arrival_rate)
    return {
        "utilization": rho, "mean_response_s": response,
        "mean_wait_s": rho * response, "mean_in_system": float(little_law(arrival_rate, response)),
    }


@dataclass
class QueueTrace:
    arrival: np.ndarray
    start: np.ndarray
    end: np.ndarray


def simulate_queue(arrival_rate, service_rate, count, seed):
    """One initially empty FCFS server, infinite buffer, exponential gaps and service."""
    if not all(map(isfinite, (arrival_rate, service_rate))) or min(arrival_rate, service_rate) <= 0:
        raise ValueError("Simulation rates must be positive and finite.")
    if count < 1:
        raise ValueError("At least one arrival is required.")
    rng = np.random.default_rng(seed)
    arrival = rng.exponential(1 / arrival_rate, count).cumsum()
    service = rng.exponential(1 / service_rate, count)
    start, end = np.empty(count), np.empty(count)
    previous = 0.0
    for index, entered in enumerate(arrival):
        start[index] = max(entered, previous)
        end[index] = start[index] + service[index]
        previous = end[index]
    return QueueTrace(arrival, start, end)


def queue_metrics(trace, warmup, arrival_rate, service_rate, seed):
    if not 0 <= warmup < len(trace.arrival):
        raise ValueError("Warm-up must leave at least one observed arrival.")
    cohort = slice(warmup, None)
    row = {
        "arrival_rate": arrival_rate, "service_rate": service_rate, "seed": seed,
        "warmup_arrivals": warmup, "observed_arrivals": len(trace.arrival) - warmup,
        "first_observed_arrival_s": float(trace.arrival[warmup]),
        "last_observed_arrival_s": float(trace.arrival[-1]),
        "final_departure_s": float(trace.end[-1]), "unfinished_after_drain": 0,
        "simulated_response_s": float((trace.end[cohort] - trace.arrival[cohort]).mean()),
        "simulated_wait_s": float((trace.start[cohort] - trace.arrival[cohort]).mean()),
        "stationary": arrival_rate < service_rate,
    }
    if row["stationary"]:
        row.update(mm1(arrival_rate, service_rate))
    return row


@dataclass(frozen=True)
class Execution:
    mode: str
    request: int
    enqueued_s: float
    start_s: float
    finish_s: float


def execution_trials(count, delay, limit):
    """Measure artificial I/O waits with all requests admitted at a common origin."""
    if count < 1 or not isfinite(delay) or delay <= 0 or limit < 1:
        raise ValueError("Use positive request count, finite delay and worker limit.")

    async def async_trial(mode):
        origin = perf_counter()
        capacity = asyncio.Semaphore(limit if mode == "Bounded async" else count)

        async def one(index):
            async with capacity:
                start = perf_counter() - origin
                if mode == "Blocking in async":
                    sleep(delay)
                else:
                    await asyncio.sleep(delay)
                return Execution(mode, index, 0.0, start, perf_counter() - origin)

        return await asyncio.gather(*(one(index) for index in range(count)))

    def thread_trial():
        mode = "Bounded thread pool"
        with ThreadPoolExecutor(max_workers=limit) as workers:
            origin = perf_counter()

            def one(index):
                start = perf_counter() - origin
                sleep(delay)
                return Execution(mode, index, 0.0, start, perf_counter() - origin)

            return list(workers.map(one, range(count)))

    return {
        mode: thread_trial() if mode == "Bounded thread pool" else asyncio.run(async_trial(mode))
        for mode in EXECUTION_MODES
    }


def execution_snapshot(records, at):
    completed = sum(row.finish_s <= at for row in records)
    active = sum(row.start_s <= at < row.finish_s for row in records)
    waiting = sum(row.enqueued_s <= at < row.start_s for row in records)
    return completed, active, waiting


def summarize_latency(values):
    p50, p90, p95, p99 = np.percentile(values, [50, 90, 95, 99], method="linear")
    return {"mean": float(np.mean(values)), "p50": p50, "p90": p90, "p95": p95, "p99": p99}


def synthetic_latencies(count, seed):
    """Shared baseline draws with scenario-specific changes, all in milliseconds."""
    if count < 1:
        raise ValueError("At least one latency observation is required.")
    rng = np.random.default_rng(seed)
    median = np.array([30, 9, 4, 18, 75, 12, 5])
    baseline = rng.lognormal(np.log(median), [0.24, 0.45, 0.18, 0.25, 0.20, 0.22, 0.20], (count, 7))
    scenarios = {name: baseline.copy() for name in WORKLOADS}
    scenarios["Slower inference"][:, 4] += 25
    scenarios["Queue saturation"][:, 1] += rng.exponential(90, size=count)
    scenarios["Cold starts"][:, 4] += (rng.random(count) < 0.045) * 550
    scenarios["Slow upstream"][:, 0] += (rng.random(count) < 0.09) * rng.lognormal(np.log(210), 0.45, count)
    return scenarios


@dataclass(frozen=True)
class RetryConfig:
    clients: int = 48
    max_retries: int = 6
    initial_delay: float = 0.15
    cap: float = 0.7
    immediate_interval: float = 0.075
    recovery: float = 0.52
    deadline: float = 2.2
    bin_s: float = 0.1


def retry_delay(index, initial, cap):
    if index < 0 or not all(map(isfinite, (initial, cap))) or min(initial, cap) <= 0:
        raise ValueError("Retry index must be nonnegative and delays positive and finite.")
    # Compare exponents before multiplying so very large indices saturate at the cap.
    from math import ldexp, log2

    if log2(initial) + index >= log2(cap):
        return cap
    return min(cap, ldexp(initial, index))


def simulate_retries(policy, config, seed):
    if policy not in RETRY_POLICIES:
        raise ValueError(f"Unknown retry policy: {policy}")
    parameters = (config.recovery, config.deadline, config.bin_s, config.immediate_interval)
    if config.clients < 1 or config.max_retries < 0 or not all(map(isfinite, parameters)) or min(parameters) <= 0:
        raise ValueError("Use positive clients and timings, with a nonnegative retry limit.")
    rng = np.random.default_rng(seed)
    rows = []
    for client in range(config.clients):
        time = 0.0
        for attempt in range(config.max_retries + 1):
            if time > config.deadline:
                break
            succeeded = time >= config.recovery
            rows.append({"policy": policy, "client": client, "attempt": attempt, "time_s": time, "success": succeeded})
            if succeeded or attempt == config.max_retries:
                break
            delay = retry_delay(attempt, config.initial_delay, config.cap)
            if policy == "Immediate":
                delay = config.immediate_interval
            elif policy == "Full jitter":
                delay = rng.uniform(0, delay)
            time += delay
    return rows


def retry_bins(rows, config):
    edges = config.bin_s * np.arange(int(config.deadline / config.bin_s) + 2)
    return np.histogram([row["time_s"] for row in rows if row["attempt"]], edges)


def retry_metrics(rows, config):
    completions = [row["time_s"] for row in rows if row["success"]]
    retries, _ = retry_bins(rows, config)
    return {
        "policy": rows[0]["policy"], "attempts": len(rows), "successes": len(completions),
        "failures": config.clients - len(completions), "peak_retry_bin": int(retries.max()),
        "additional_request_attempts": len(rows) - config.clients,
        "additional_inference_executions": 0,
        "mean_completion_s": float(np.mean(completions)) if completions else None,
    }


def inference_grid(debt, scores, income):
    """Use the actual request schema and pure scorer at every plotted coordinate."""
    ratios = debt.tolist() if isinstance(debt, np.ndarray) else list(debt)
    credits = scores.tolist() if isinstance(scores, np.ndarray) else scores
    return np.array(
        [
            [
                synthetic_score(PredictRequest(monthly_income=income, debt_ratio=ratio, credit_score=credit))
                for ratio in ratios
            ]
            for credit in credits
        ]
    )


def observed_inference():
    with TestClient(app) as client:
        response = client.post("/v1/predict", json=VALID)
        response.raise_for_status()
    result = response.json()
    return {"payload": VALID, "score": result["risk_score"], "model_version": MODEL_VERSION}
