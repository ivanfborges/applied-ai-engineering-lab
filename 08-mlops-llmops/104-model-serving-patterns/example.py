"""Run four local delivery contracts for one synthetic classifier."""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from io import StringIO
from math import exp
from pathlib import Path
from typing import TextIO


@dataclass(frozen=True)
class Features:
    x1: float
    x2: float

    def __post_init__(self) -> None:
        for name, value in (("x1", self.x1), ("x2", self.x2)):
            if type(value) not in (int, float) or not -10 <= value <= 10:
                raise ValueError(f"{name} must be a number in [-10, 10]")


@dataclass(frozen=True)
class Prediction:
    probability: float
    label: int
    model_version: str = "synthetic-v1"


def predict(features: Features) -> Prediction:
    score = 1.2 * features.x1 - 0.8 * features.x2 + 0.3
    return Prediction(1 / (1 + exp(-score)), int(score >= 0))


def request_batch(items: Sequence[Features]) -> list[Prediction]:
    if not items:
        raise ValueError("request batch must contain at least one item")
    return [predict(item) for item in items]


def stream_predictions(items: Iterable[Features]) -> Iterator[str]:
    for index, item in enumerate(items):
        yield json.dumps({"index": index, **asdict(predict(item))}) + "\n"


def offline_batch(source: TextIO, target: TextIO) -> int:
    count = 0
    for line_number, line in enumerate(source, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            if not isinstance(payload, dict) or payload.keys() != {"x1", "x2"}:
                raise ValueError("expected an object with exactly x1 and x2")
            result = predict(Features(**payload))
        except ValueError as exc:
            raise ValueError(f"invalid input on line {line_number}: {exc}") from exc
        target.write(json.dumps(asdict(result)) + "\n")
        count += 1
    if count == 0:
        raise ValueError("offline batch must contain at least one record")
    return count


@dataclass(frozen=True)
class Job:
    job_id: str
    features: Features
    result: Prediction | None = None

    @property
    def status(self) -> str:
        return "pending" if self.result is None else "completed"


class InMemoryJobs:
    """A single-threaded submission and worker example with process-local state."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._pending: deque[str] = deque()

    def submit(self, job_id: str, features: Features) -> Job:
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job ID must be a non-blank string")
        existing = self._jobs.get(job_id)
        if existing is not None:
            if existing.features != features:
                raise ValueError("job ID already belongs to different features")
            return existing
        job = Job(job_id, features)
        self._jobs[job_id] = job
        self._pending.append(job_id)
        return job

    def status(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError as exc:
            raise KeyError(f"unknown job ID: {job_id}") from exc

    def process_next(self) -> Job | None:
        if not self._pending:
            return None
        job_id = self._pending[0]
        pending_job = self._jobs[job_id]
        completed_job = replace(pending_job, result=predict(pending_job.features))
        self._jobs[job_id] = completed_job
        self._pending.popleft()
        return completed_job


def demo() -> None:
    items = (Features(2, 1), Features(-1, 2), Features(3, -1))
    print("Synthetic logistic classifier")
    print("Online:", json.dumps(asdict(predict(items[0]))))
    print("Request batch:", json.dumps([asdict(row) for row in request_batch(items)]))
    print("Streaming output (one record per iteration):")
    for line in stream_predictions(items):
        print(line, end="", flush=True)

    jobs = InMemoryJobs()
    job = jobs.submit("demo-1", items[0])
    print(f"Async submission: {job.job_id} is {job.status}")
    jobs.process_next()
    job = jobs.status(job.job_id)
    print(f"Async status: {job.job_id} is {job.status}", json.dumps(asdict(job.result)))

    print("Offline batch (JSON Lines):")
    with StringIO("\n".join(json.dumps(asdict(item)) for item in items)) as source:
        offline_batch(source, sys.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="score a JSON Lines file to stdout")
    args = parser.parse_args()
    if args.input is None:
        demo()
        return
    try:
        with args.input.open(encoding="utf-8") as source:
            offline_batch(source, sys.stdout)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Offline batch failed: {exc}\n")


if __name__ == "__main__":
    main()
