"""Compare a seeded FCFS M/M/1 simulation with stationary queueing formulas."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import ceil, isfinite, log1p
from random import Random
from statistics import fmean


@dataclass(frozen=True)
class QueueSummary:
    mean_wait_s: float
    mean_response_s: float
    p95_response_s: float


def fcfs_times(work: Iterable[tuple[float, float]]) -> Iterator[tuple[float, float]]:
    """Yield queue wait and response time as (interarrival, service) pairs arrive."""
    wait = previous_service = 0.0
    for interarrival, service in work:
        if not all(isfinite(value) and value >= 0 for value in (interarrival, service)):
            raise ValueError("interarrival and service times must be finite and nonnegative")
        wait = max(0.0, wait + previous_service - interarrival)
        yield wait, wait + service
        previous_service = service


def _validate_rates(arrival_rate: float, service_rate: float) -> None:
    if not (isfinite(service_rate) and 0 < arrival_rate < service_rate):
        raise ValueError("stationary M/M/1 requires 0 < arrival_rate < service_rate < infinity")


def theoretical_queue(arrival_rate: float, service_rate: float) -> QueueSummary:
    _validate_rates(arrival_rate, service_rate)
    utilization = arrival_rate / service_rate
    spare_capacity = service_rate - arrival_rate
    return QueueSummary(
        mean_wait_s=utilization / spare_capacity,
        mean_response_s=1 / spare_capacity,
        p95_response_s=-log1p(-0.95) / spare_capacity,
    )


def simulate_queue(
    arrival_rate: float,
    service_rate: float,
    *,
    requests: int = 105_000,
    warmup: int = 5_000,
    seed: int = 42,
) -> QueueSummary:
    _validate_rates(arrival_rate, service_rate)
    if type(requests) is not int or type(warmup) is not int or not 0 <= warmup < requests:
        raise ValueError("request counts must be integers with 0 <= warmup < requests")

    rng = Random(seed)
    work = (
        (rng.expovariate(arrival_rate), rng.expovariate(service_rate))
        for _ in range(requests)
    )
    waits = []
    responses = []
    for index, (wait, response) in enumerate(fcfs_times(work)):
        if index >= warmup:
            waits.append(wait)
            responses.append(response)

    responses.sort()
    return QueueSummary(fmean(waits), fmean(responses), responses[ceil(0.95 * len(responses)) - 1])


def main() -> None:
    print("Synthetic FCFS M/M/1 | service=100 requests/s | 105000 arrivals | warmup=5000 | seed=42")
    print("All durations are model time in ms. Each row restarts the same random stream.")
    print("arrival  utilization  wait sim/theory  mean response sim/theory  p95 response sim/theory")
    for arrival in (50, 80, 95):
        simulated = simulate_queue(arrival, 100)
        theory = theoretical_queue(arrival, 100)
        print(
            f"{arrival:7}  {arrival / 100:11.0%}"
            f"  {simulated.mean_wait_s * 1000:8.2f}/{theory.mean_wait_s * 1000:<8.2f}"
            f"  {simulated.mean_response_s * 1000:11.2f}/{theory.mean_response_s * 1000:<12.2f}"
            f"  {simulated.p95_response_s * 1000:11.2f}/{theory.p95_response_s * 1000:<12.2f}"
        )


if __name__ == "__main__":
    main()
