"""Compare cost and task outcomes with a shared synthetic workload."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
from random import Random

from from_scratch import NANOS_PER_USD, Rates, require_nonnegative_int

PREFIX_TOKENS = 1_600
FULL_INPUT = 3_000
REDUCED_INPUT = 1_800
OUTPUT_LIMIT = 512
VALIDATION_COST = 200_000
DEFAULT_CAP = 18_000_000
TIGHT_CAP = 4_000_000
CACHE_HIT_RATE = 0.60
DETECT_INCORRECT = 0.85
REJECT_CORRECT = 0.05

STANDARD_RATES = {"small": Rates(500, 50, 2_000), "premium": Rates(3_000, 300, 12_000)}
BATCH_RATES = {"small": Rates(250, 250, 1_000), "premium": Rates(1_500, 1_500, 6_000)}


@dataclass(frozen=True)
class Task:
    hard: bool
    offline: bool
    evidence_dependent: bool
    prefix_draw: float
    quality_draw: float
    validator_draw: float


def make_workload(count: int, seed: int) -> list[Task]:
    require_nonnegative_int(count, "count")
    require_nonnegative_int(seed, "seed")
    if count == 0:
        raise ValueError("count must be positive")
    rng = Random(seed)
    tasks = []
    for _ in range(count):
        hard = rng.random() < 0.25
        offline = rng.random() < 0.30
        evidence_dependent = rng.random() < (0.75 if hard else 0.30)
        tasks.append(Task(hard, offline, evidence_dependent, rng.random(), rng.random(), rng.random()))
    return tasks


@dataclass(frozen=True)
class Policy:
    name: str
    trim: bool = False
    cache: bool = False
    route: bool = False
    batch: bool = False
    cascade: bool = False
    cap: int = DEFAULT_CAP

    def __post_init__(self) -> None:
        require_nonnegative_int(self.cap, "cap")
        if self.cascade and not self.route:
            raise ValueError("cascade requires routing to a small model")


@dataclass(frozen=True)
class Outcome:
    cost: int
    correct: bool | None
    calls: int
    fallback: bool = False


def simulate(task: Task, policy: Policy) -> Outcome:
    model = "small" if policy.route and not task.hard else "premium"
    input_tokens = REDUCED_INPUT if policy.trim else FULL_INPUT
    output_tokens = 360 if task.hard else 240
    in_batch = policy.batch and task.offline
    has_prefix_hit = policy.cache and not in_batch and task.prefix_draw < CACHE_HIT_RATE
    tariffs = BATCH_RATES if in_batch else STANDARD_RATES
    validate = policy.cascade and model == "small"
    validation = VALIDATION_COST if validate else 0

    # Reserve uncached input and the maximum output before each call.
    rates = tariffs[model]
    if rates.charge(input_tokens, OUTPUT_LIMIT) + validation > policy.cap:
        return Outcome(0, None, 0)

    cached_tokens = PREFIX_TOKENS if has_prefix_hit else 0
    spent = rates.charge(input_tokens, output_tokens, cached_tokens) + validation
    penalty = 0.18 if policy.trim and task.evidence_dependent else 0.0
    premium_correct = task.quality_draw < (0.92 if task.hard else 0.99) - penalty
    correct = task.quality_draw < 0.94 - penalty if model == "small" else premium_correct

    reject_probability = REJECT_CORRECT if correct else DETECT_INCORRECT
    if not validate or task.validator_draw >= reject_probability:
        return Outcome(spent, correct, 1)

    premium_rates = tariffs["premium"]
    if spent + premium_rates.charge(input_tokens, OUTPUT_LIMIT) > policy.cap:
        return Outcome(spent, None, 1)

    # The fixture assumes cache availability only on the initial route.
    spent += premium_rates.charge(input_tokens, output_tokens)
    return Outcome(spent, premium_correct, 2, fallback=True)


@dataclass(frozen=True)
class Summary:
    tasks: int
    cost: int
    successes: int
    hard_tasks: int
    hard_successes: int
    wrong: int
    blocked: int
    fallbacks: int
    calls: int

    @property
    def cost_per_success(self) -> float | None:
        return self.cost / self.successes / NANOS_PER_USD if self.successes else None


def evaluate(tasks: Sequence[Task], policy: Policy) -> Summary:
    if not tasks:
        raise ValueError("workload must contain at least one task")
    outcomes = [simulate(task, policy) for task in tasks]
    return Summary(
        tasks=len(tasks),
        cost=sum(outcome.cost for outcome in outcomes),
        successes=sum(outcome.correct is True for outcome in outcomes),
        hard_tasks=sum(task.hard for task in tasks),
        hard_successes=sum(task.hard and outcome.correct is True for task, outcome in zip(tasks, outcomes)),
        wrong=sum(outcome.correct is False for outcome in outcomes),
        blocked=sum(outcome.correct is None for outcome in outcomes),
        fallbacks=sum(outcome.fallback for outcome in outcomes),
        calls=sum(outcome.calls for outcome in outcomes),
    )


def comparison_policies() -> tuple[Policy, ...]:
    baseline = Policy("Premium direct")
    combined = Policy("Combined", trim=True, cache=True, route=True, batch=True, cascade=True)
    return (
        baseline,
        replace(baseline, name="Token budget only", trim=True),
        replace(baseline, name="Prefix cache only", cache=True),
        replace(baseline, name="Batch tariff only", batch=True),
        Policy("Routing only", route=True),
        Policy("Routing + fallback", route=True, cascade=True),
        combined,
        replace(combined, name="Combined, tight cap", cap=TIGHT_CAP),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        tasks = make_workload(args.tasks, args.seed)
    except ValueError as error:
        parser.error(str(error))

    print(f"Synthetic workload and fictional USD rates | tasks={len(tasks)} seed={args.seed}")
    print(f"Hard tasks={sum(task.hard for task in tasks)} | offline tasks={sum(task.offline for task in tasks)}")
    print(f"{'Policy':<22} {'Total USD':>10} {'USD/task':>10} {'USD/success':>12} "
          f"{'Success':>8} {'Hard ok':>8} {'Wrong':>7} {'Blocked':>7} {'Fallback':>8} {'Calls':>7}")
    for policy in comparison_policies():
        summary = evaluate(tasks, policy)
        per_success = summary.cost_per_success
        success_cost = f"{per_success:.6f}" if per_success is not None else "n/a"
        total_usd = summary.cost / NANOS_PER_USD
        print(f"{policy.name:<22} {total_usd:>10.4f} {total_usd / summary.tasks:>10.6f} {success_cost:>12} "
              f"{summary.successes:>8} {summary.hard_successes:>8} {summary.wrong:>7} "
              f"{summary.blocked:>7} {summary.fallbacks:>8} {summary.calls:>7}")


if __name__ == "__main__":
    main()
