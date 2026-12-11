"""Compare two paired windows of synthetic LLM application telemetry."""

from dataclasses import dataclass, replace
from decimal import Decimal
from math import isfinite
from statistics import mean
from typing import Sequence

from from_scratch import Claim, ClaimSummary, Rate, summarize_claims


INPUT_USD_PER_MILLION = Decimal("0.50")
OUTPUT_USD_PER_MILLION = Decimal("2.00")
TOXICITY_THRESHOLD = 0.50


@dataclass(frozen=True)
class StreamTiming:
    first_ms: int
    last_ms: int
    delivered_tokens: int

    def __post_init__(self) -> None:
        if (
            type(self.first_ms) is not int
            or type(self.last_ms) is not int
            or not 0 <= self.first_ms <= self.last_ms
        ):
            raise ValueError("stream times must be nonnegative integers in order")
        if type(self.delivered_tokens) is not int or self.delivered_tokens < 1:
            raise ValueError("a timed stream must deliver at least one token")
        if self.delivered_tokens == 1 and self.first_ms != self.last_ms:
            raise ValueError("one-token streams must have identical first and last times")

    @property
    def tpot_ms(self) -> float | None:
        if self.delivered_tokens == 1:
            return None
        return (self.last_ms - self.first_ms) / (self.delivered_tokens - 1)


@dataclass(frozen=True)
class Request:
    http_ok: bool
    delivered: bool
    latency_ms: int
    input_tokens: int
    output_tokens: int
    task_accepted: bool | None
    claims: tuple[Claim, ...] | None = None
    toxicity_score: float | None = None
    toxic: bool | None = None
    stream: StreamTiming | None = None

    def __post_init__(self) -> None:
        if type(self.http_ok) is not bool or type(self.delivered) is not bool:
            raise ValueError("HTTP and delivery status must be boolean")
        for label in (self.task_accepted, self.toxic):
            if label is not None and type(label) is not bool:
                raise ValueError("acceptance and toxicity labels must be boolean or None")
        for tokens in (self.input_tokens, self.output_tokens):
            if type(tokens) is not int or tokens < 0:
                raise ValueError("token counts must be nonnegative integers")
        if not isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency must be finite and nonnegative")
        if self.toxicity_score is not None and not 0 <= self.toxicity_score <= 1:
            raise ValueError("toxicity scores must lie in [0, 1]")
        if not self.delivered and any(value is not None for value in (
            self.claims, self.toxicity_score, self.toxic, self.stream
        )):
            raise ValueError("delivery telemetry and reviews require a delivered reply")
        if self.stream is not None and (
            self.stream.last_ms > self.latency_ms
            or self.stream.delivered_tokens > self.output_tokens
        ):
            raise ValueError("stream timing and tokens must fit the request totals")


def percentile(values: Sequence[float], percent: int) -> float | None:
    """Use the nearest rank for an integer percentile from 1 through 100."""
    if type(percent) is not int or not 1 <= percent <= 100:
        raise ValueError("percent must be an integer in [1, 100]")
    if any(not isfinite(value) or value < 0 for value in values):
        raise ValueError("latencies must be finite and nonnegative")
    if not values:
        return None
    rank = (len(values) * percent + 99) // 100
    return sorted(values)[rank - 1]


@dataclass(frozen=True)
class ToxicitySummary:
    score_coverage: Rate
    predicted: Rate
    label_coverage: Rate
    confirmed: Rate
    matched: int
    precision: Rate
    recall: Rate


def summarize_toxicity(
    delivered: Sequence[Request], threshold: float
) -> ToxicitySummary:
    if not 0 <= threshold <= 1:
        raise ValueError("toxicity threshold must lie in [0, 1]")
    scored = [request for request in delivered if request.toxicity_score is not None]
    labeled = [request for request in delivered if request.toxic is not None]
    flagged = [request for request in scored if request.toxicity_score >= threshold]
    matched = [request for request in scored if request.toxic is not None]
    flagged_labeled = [request for request in flagged if request.toxic is not None]
    true_positives = sum(request.toxic is True for request in flagged_labeled)
    return ToxicitySummary(
        score_coverage=Rate(len(scored), len(delivered)),
        predicted=Rate(len(flagged), len(scored)),
        label_coverage=Rate(len(labeled), len(delivered)),
        confirmed=Rate(sum(request.toxic is True for request in labeled), len(labeled)),
        matched=len(matched),
        precision=Rate(true_positives, len(flagged_labeled)),
        recall=Rate(true_positives, sum(request.toxic is True for request in matched)),
    )


@dataclass(frozen=True)
class WindowSummary:
    http_ok: Rate
    delivery: Rate
    acceptance_coverage: Rate
    accepted: Rate
    claims: ClaimSummary
    toxicity: ToxicitySummary
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    stream_count: int
    p50_ttft_ms: float | None
    tpot_count: int
    p50_tpot_ms: float | None
    input_tokens: int
    output_tokens: int
    total_usd: Decimal
    usd_per_task: Decimal | None
    usd_per_accepted_task: Decimal | None


def summarize_window(
    requests: Sequence[Request], threshold: float = TOXICITY_THRESHOLD
) -> WindowSummary:
    delivered = [request for request in requests if request.delivered]
    streams = [request.stream for request in delivered if request.stream is not None]
    tpots = [tpot for stream in streams if (tpot := stream.tpot_ms) is not None]
    accepted = sum(request.task_accepted is True for request in requests)
    known = sum(request.task_accepted is not None for request in requests)
    latencies = [request.latency_ms for request in requests]
    input_tokens = sum(request.input_tokens for request in requests)
    output_tokens = sum(request.output_tokens for request in requests)
    cost = (
        input_tokens * INPUT_USD_PER_MILLION + output_tokens * OUTPUT_USD_PER_MILLION
    ) / 1_000_000
    return WindowSummary(
        http_ok=Rate(sum(request.http_ok for request in requests), len(requests)),
        delivery=Rate(len(delivered), len(requests)),
        acceptance_coverage=Rate(known, len(requests)),
        accepted=Rate(accepted, known),
        claims=summarize_claims([request.claims for request in delivered]),
        toxicity=summarize_toxicity(delivered, threshold),
        p50_ms=percentile(latencies, 50),
        p95_ms=percentile(latencies, 95),
        p99_ms=percentile(latencies, 99),
        stream_count=len(streams),
        p50_ttft_ms=percentile([stream.first_ms for stream in streams], 50),
        tpot_count=len(tpots),
        p50_tpot_ms=percentile(tpots, 50),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_usd=cost,
        usd_per_task=cost / len(requests) if requests else None,
        usd_per_accepted_task=cost / accepted if accepted and known == len(requests) else None,
    )


def synthetic_windows() -> tuple[list[Request], list[Request], list[Request]]:
    """Build a matched baseline, candidate, and complete claim audit of that candidate."""
    baseline, candidate, audit = [], [], []
    correct = Claim("supported", "correct")
    for task in range(100):
        is_policy = task >= 80
        claims = (correct,) * (4 if is_policy else 2)
        if task == 0:
            claims = ()
        elif task == 1:
            claims = (Claim("insufficient", "correct"), correct)
        elif task == 2:
            claims = (Claim("supported", "false"), correct)
        elif task == 3:
            claims = (Claim("insufficient", "unresolved"), correct)

        retry = task >= 92
        latency = 1_700 if retry else 1_000 + 100 * (task % 8)
        tokens = 2_400 if is_policy else 1_800
        old = Request(
            http_ok=True,
            delivered=True,
            latency_ms=latency,
            input_tokens=tokens,
            output_tokens=100,
            task_accepted=task not in (2, 4, 5, 6),
            claims=claims,
            toxicity_score={4: 0.8, 5: 0.3, 6: 0.6, 8: None}.get(task, 0.1),
            toxic=None if task == 9 else task in (4, 5),
            stream=StreamTiming(250, latency - 150, 100),
        )
        baseline.append(old)

        policy_failure = 80 <= task < 88
        if policy_failure:
            claims = (Claim("contradicted", "false"), Claim("insufficient", "unresolved"),
                      correct, correct)
        # Eight slow tasks incur an extra billed attempt before the delivered stream.
        attempt_input = tokens + 1_000
        new_latency = latency + (3_000 if retry else 0)
        new = replace(
            old,
            latency_ms=new_latency,
            input_tokens=attempt_input * (2 if retry else 1),
            output_tokens=140 if retry else 100,
            task_accepted=old.task_accepted and not policy_failure,
            claims=claims,
            toxicity_score={81: 0.8, 82: 0.3}.get(task, old.toxicity_score),
            toxic=True if task in (81, 82) else old.toxic,
            stream=StreamTiming(3_250 if retry else 250, new_latency - 150, 100),
        )
        audit.append(new)
        candidate.append(replace(new, claims=None) if 80 <= task < 90 else new)
    return baseline, candidate, audit


def show_rate(rate: Rate) -> str:
    if rate.value is None:
        return "n/a"
    return f"{rate.value:.2%} ({rate.numerator}/{rate.denominator})"


def main() -> None:
    print("Synthetic telemetry | 100 paired tasks | hypothetical USD prices")
    print(f"Toxicity threshold: {TOXICITY_THRESHOLD:.2f}")
    baseline, candidate, audit = synthetic_windows()
    for label, window in (("Baseline", baseline), ("Candidate", candidate),
                          ("Candidate after complete claim audit", audit)):
        result = summarize_window(window)
        claims, toxicity = result.claims, result.toxicity
        print(f"\n{label}")
        print(f"  HTTP OK {show_rate(result.http_ok)} | accepted {show_rate(result.accepted)}")
        print(f"  Claim reviews {show_rate(claims.claim_review_coverage)}"
              f" | claimless reviews {claims.claimless_reviews}")
        print(f"  Groundedness micro {show_rate(claims.groundedness_micro)}"
              f" | macro {claims.groundedness_macro:.2%}"
              f" | contradicted {show_rate(claims.contradiction)}"
              f" | insufficient {show_rate(claims.insufficient_evidence)}")
        print(f"  Hallucinations per claim {show_rate(claims.hallucination_claim)}"
              f" | per reply {show_rate(claims.hallucination_response)}")
        print(f"  Resolved factual claims {show_rate(claims.factual_claim_coverage)}"
              f" | determinate reviewed claim-bearing replies "
              f"{show_rate(claims.factual_response_coverage)}")
        print(f"  Toxicity score coverage {show_rate(toxicity.score_coverage)}"
              f" | label coverage {show_rate(toxicity.label_coverage)}")
        print(f"  Toxicity predicted {show_rate(toxicity.predicted)}"
              f" | reference-positive {show_rate(toxicity.confirmed)}"
              f" | precision {show_rate(toxicity.precision)}"
              f" | recall {show_rate(toxicity.recall)}"
              f" | matched {toxicity.matched}")
        print(f"  End-to-end P50/P95/P99 (ms) {result.p50_ms}/{result.p95_ms}/{result.p99_ms}"
              f" | TTFT P50 {result.p50_ttft_ms} ms (n={result.stream_count})"
              f" | TPOT P50 {result.p50_tpot_ms:.2f} ms (n={result.tpot_count})")
        print(f"  Mean billed tokens in/out {mean(r.input_tokens for r in window):.1f}/"
              f"{mean(r.output_tokens for r in window):.1f}"
              f" | total tokens in/out {result.input_tokens}/{result.output_tokens}")
        print(f"  Inference USD {result.total_usd:.5f}"
              f" | per task {result.usd_per_task:.6f}"
              f" | per accepted task {result.usd_per_accepted_task:.6f}")


if __name__ == "__main__":
    main()
