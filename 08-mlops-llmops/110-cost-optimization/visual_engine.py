"""Shared synthetic workload, inference accounting and policy evaluation."""

from dataclasses import asdict, dataclass, fields, replace
from itertools import product
from math import isfinite

import numpy as np

from from_scratch import NANOS_PER_USD, Rates, expected_cascade_cost

TIERS = ("Small", "Medium", "Premium")
TASK_TYPES = ("Extraction", "Summarization", "Reasoning")


@dataclass(frozen=True)
class Model:
    rates: Rates
    quality: tuple[float, float, float]
    seconds: float
    reason_tokens: int


@dataclass(frozen=True)
class Config:
    models: tuple[Model, Model, Model] = (
        Model(Rates(500, 100, 2_000), (0.96, 0.73, 0.34), 0.28, 32),
        Model(Rates(1_300, 325, 5_000), (0.98, 0.90, 0.72), 0.55, 96),
        Model(Rates(3_000, 600, 12_000), (0.995, 0.97, 0.93), 1.1, 220),
    )
    complexity_weights: tuple[float, float, float] = (0.48, 0.32, 0.20)
    input_budget: int = 2_200
    output_budget: int = 512
    cache_hit: float = 0.65
    cache_coverage: float = 0.65
    cache_discount: float = 1.0  # Fraction of the model's cached-rate saving applied.
    cache_write: float = 0.012
    cache_storage_per_hour: float = 0.006
    cache_ttl_hours: float = 2.0
    cache_lookups_per_fill: int = 120
    cache_lookup: float = 0.00004
    response_hit: float = 0.32
    response_quality: float = 0.98
    router_cost: float = 0.00012
    route_low: float = 0.37
    route_high: float = 0.69
    route_error: float = 0.12
    validation_cost: float = 0.00023
    detection: float = 0.88
    false_reject: float = 0.06
    fallback_limit: int = 1
    retrieval_cost: float = 0.00025
    tool_cost: float = 0.0005
    offline_share: float = 0.28
    batch_discount: float = 0.50
    stack_discounts: bool = False
    batch_delay: float = 1.8
    cap: float = 0.045
    architecture_cap: float = 0.013
    quality_floor: float = 0.88
    p95_limit: float = 3.8
    failure_limit: float = 0.15
    policy_budget: float = 0.023  # USD per offered task.
    quality_midpoint: float = 0.73
    quality_steepness: float = 11.0
    retry_limit: int = 2
    iterations: int = 4
    tool_failure: float = 0.78
    agent_acceptance: float = 0.12
    agent_cap: float = 0.012
    monthly_volume: int = 100_000
    arrival_rate: float = 0.75
    setup_seconds: float = 0.35
    setup_cost: float = 0.0005
    decode_step: float = 0.10
    batch_timeout: float = 2.0

    def __post_init__(self):
        probabilities = (
            "cache_hit", "cache_coverage", "cache_discount", "response_hit", "response_quality",
            "route_low", "route_high", "route_error", "detection", "false_reject", "offline_share",
            "batch_discount", "quality_floor", "failure_limit", "quality_midpoint", "tool_failure", "agent_acceptance",
        )
        if any(not 0 <= getattr(self, key) <= 1 for key in probabilities):
            raise ValueError("probabilities, discounts and routing thresholds must be in [0, 1]")
        if self.route_low > self.route_high:
            raise ValueError("routing thresholds must be ordered")
        if len(self.models) != 3 or len(self.complexity_weights) != 3:
            raise ValueError("exactly three model tiers and three task weights are required")
        routing_expected_cost(0, self.complexity_weights, (0, 0, 0))
        for model in self.models:
            if (len(model.quality) != 3 or any(not 0 <= p <= 1 for p in model.quality)
                    or not isfinite(model.seconds) or model.seconds <= 0
                    or type(model.reason_tokens) is not int or model.reason_tokens < 0):
                raise ValueError("invalid model quality, latency or reasoning token count")
        for key in ("input_budget", "output_budget", "cache_lookups_per_fill", "monthly_volume", "iterations"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.fallback_limit) is not int or self.fallback_limit not in (0, 1):
            raise ValueError("fallback_limit must be 0 or 1 for a two-stage cascade")
        if type(self.retry_limit) is not int or self.retry_limit < 0:
            raise ValueError("retry_limit must be a nonnegative integer")
        for key in ("cache_write", "cache_storage_per_hour", "cache_ttl_hours", "cache_lookup",
                    "router_cost", "validation_cost", "retrieval_cost", "tool_cost", "batch_delay",
                    "cap", "architecture_cap", "agent_cap", "p95_limit", "policy_budget", "setup_seconds",
                    "setup_cost", "batch_timeout"):
            value = getattr(self, key)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if any(not isfinite(v) or v <= 0 for v in (self.arrival_rate, self.decode_step, self.quality_steepness)):
            raise ValueError("arrival rate, decode step and quality steepness must be finite and positive")
        if type(self.stack_discounts) is not bool:
            raise ValueError("stack_discounts must be a boolean")

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        if "models" in values:
            values["models"] = tuple(
                Model(Rates(**row["rates"]), tuple(row["quality"]), row["seconds"], row["reason_tokens"])
                for row in values["models"]
            )
        if "complexity_weights" in values:
            values["complexity_weights"] = tuple(values["complexity_weights"])
        return cls(**values)


def routing_expected_cost(router, probabilities, costs):
    if (len(probabilities) != len(costs) or not np.isclose(sum(probabilities), 1, rtol=0, atol=1e-10)
            or any(not 0 <= p <= 1 for p in probabilities)):
        raise ValueError("routing probabilities must be normalized and align with model costs")
    if any(not isfinite(c) or c < 0 for c in (router, *costs)):
        raise ValueError("routing costs must be finite and nonnegative")
    return router + sum(p * c for p, c in zip(probabilities, costs))


def cache_overhead(config):
    fill = config.cache_write + config.cache_storage_per_hour * config.cache_ttl_hours
    return config.cache_lookup + fill / config.cache_lookups_per_fill


def expected_cache_cost(hit, miss_cost, hit_cost, overhead):
    hit = np.asarray(hit)
    if np.any(~np.isfinite(hit) | (hit < 0) | (hit > 1)):
        raise ValueError("cache hit probabilities must be in [0, 1]")
    if any(np.any(~np.isfinite(v) | (np.asarray(v) < 0)) for v in (miss_cost, hit_cost, overhead)):
        raise ValueError("cache costs must be finite and nonnegative")
    return (1 - hit) * miss_cost + hit * hit_cost + overhead


def break_even_hit(miss_cost, hit_cost, overhead):
    gap = miss_cost - hit_cost
    return overhead / gap if gap > 0 else float("inf")


def cascade_boundary(small_cost, validation_cost, premium_cost):
    expected_cascade_cost(small_cost, validation_cost, premium_cost, 0)
    if premium_cost <= 0:
        raise ValueError("premium cost must be positive for a threshold")
    return 1 - (small_cost + validation_cost) / premium_cost


def validator_reject(correct, draw, detection, false_reject):
    return draw < np.where(correct, false_reject, detection)


def context_quality(available, required, config):
    share = np.minimum(np.asarray(available) / required, 1.0)
    curve = 1 / (1 + np.exp(-config.quality_steepness * (share - config.quality_midpoint)))
    full = 1 / (1 + np.exp(-config.quality_steepness * (1 - config.quality_midpoint)))
    return curve / full


def choose_tier(complexity, risk, lower, upper):
    score = np.maximum(complexity, risk)
    return np.searchsorted([lower, upper], score, side="right")


@dataclass(frozen=True)
class Workload:
    request_id: np.ndarray
    kind: np.ndarray
    complexity: np.ndarray
    risk: np.ndarray
    input_tokens: np.ndarray
    output_tokens: np.ndarray
    prefix: np.ndarray
    required: np.ndarray
    offline: np.ndarray
    cache_eligible: np.ndarray
    deadline: np.ndarray
    allowed: np.ndarray
    route_draw: np.ndarray
    route_direction: np.ndarray
    cache_draw: np.ndarray
    response_draw: np.ndarray
    quality: np.ndarray
    validation: np.ndarray
    jitter: np.ndarray

    def __len__(self):
        return len(self.request_id)

    def first(self, count):
        return Workload(*(getattr(self, f.name)[:count] for f in fields(self)))


def make_tasks(count, seed, config):
    if type(count) is not int or count <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("count must be positive and seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    kind = rng.choice(3, count, p=config.complexity_weights)
    complexity = (kind + rng.uniform(0.06, 0.96, count)) / 3
    risk = np.clip(0.12 + 0.58 * complexity + rng.normal(0, 0.21, count), 0, 1)
    input_tokens = (rng.integers(720, 1_860, count) + 1_350 * kind)
    output_tokens = rng.integers(80, 250, count) + 85 * kind
    prefix = np.minimum(input_tokens, rng.integers(400, 1_650, count))
    required = input_tokens * rng.uniform(0.48, 0.96, count)
    shared = rng.random(count)
    quality = np.where(rng.random((count, 3)) < 0.60, shared[:, None], rng.random((count, 3)))
    offline = rng.random(count) < config.offline_share
    deadline = np.where(offline, rng.uniform(3, 6, count), rng.uniform(0.65, 2.8, count))
    return Workload(
        np.arange(1, count + 1), kind, complexity, risk, input_tokens, output_tokens, prefix, required,
        offline, rng.random(count) < 0.85, deadline, rng.random(count) >= 0.04,
        rng.random(count), rng.choice([-1, 1], count), rng.random(count), rng.random(count),
        quality, rng.random((count, 2)), rng.uniform(0.85, 1.17, (count, 3)),
    )


@dataclass(frozen=True)
class Policy:
    name: str
    initial: int = 2
    route: bool = False
    input_budget: int | None = None
    cache: bool = False
    batch: bool = False
    cascade: bool = False
    architecture: bool = False

    def __post_init__(self):
        if type(self.initial) is not int or not 0 <= self.initial < len(TIERS):
            raise ValueError("initial must select a model tier")
        if self.input_budget is not None and (type(self.input_budget) is not int or self.input_budget <= 0):
            raise ValueError("input_budget must be a positive integer")


@dataclass(frozen=True)
class Replay:
    cost: np.ndarray
    latency: np.ndarray
    success: np.ndarray
    delivered: np.ndarray
    budget_blocked: np.ndarray
    auth_blocked: np.ndarray
    deadline_blocked: np.ndarray
    tier: np.ndarray
    ideal: np.ndarray
    called: np.ndarray
    first_ok: np.ndarray
    validated: np.ndarray
    rejected: np.ndarray
    fallback: np.ndarray
    premium_ok: np.ndarray
    final_rejected: np.ndarray
    response_lookup: np.ndarray
    response_hit: np.ndarray
    prefix_hit: np.ndarray
    cache_eligible: np.ndarray
    batch: np.ndarray
    input_tokens: np.ndarray
    output_tokens: np.ndarray
    reasoning_tokens: np.ndarray
    stage_costs: np.ndarray


def inference_charge(model, inp, out, cached=0, reasoning=0, batch=False, config=None):
    inp, out, cached, reasoning = np.broadcast_arrays(inp, out, cached, reasoning)
    if any(v.dtype.kind not in "iu" or np.any(v < 0) for v in (inp, out, cached, reasoning)):
        raise ValueError("token counts must be nonnegative integers")
    if np.any(cached > inp):
        raise ValueError("cached tokens cannot exceed input tokens")
    if config is None:
        if np.any(batch):
            raise ValueError("batch prices require a configuration")
        cache_discount, batch_discount = 1.0, 0.0
    else:
        if np.any(np.asarray(batch) & (cached > 0)) and not config.stack_discounts:
            raise ValueError("batch and cache discounts cannot be combined under this configuration")
        cache_discount, batch_discount = config.cache_discount, config.batch_discount
    rate = model.rates
    # Unit rates come from the analytical study's validated billing primitive.
    regular = rate.charge(1, 0)
    saving = (regular - rate.charge(1, 0, 1)) * cache_discount
    output_rate = rate.charge(0, 1)
    total = inp * regular - cached * saving + (out + reasoning) * output_rate
    return total * np.where(batch, 1 - batch_discount, 1) / NANOS_PER_USD


def _model_attempt(tasks, cfg, tier, inp, out, cached, batch):
    costs = np.zeros(len(tasks))
    seconds = np.zeros(len(tasks))
    correct = np.zeros(len(tasks), dtype=bool)
    reasons = np.zeros(len(tasks), dtype=int)
    retention = context_quality(inp, tasks.required, cfg) * context_quality(out, tasks.output_tokens, cfg)
    for idx, model in enumerate(cfg.models):
        selected = tier == idx
        reasons[selected] = model.reason_tokens
        costs[selected] = inference_charge(
            model, inp[selected], out[selected], cached[selected], model.reason_tokens, batch[selected], cfg,
        )
        seconds[selected] = (
            model.seconds * (0.6 + 0.00014 * (inp[selected] - cached[selected])
                             + 0.0011 * (out[selected] + model.reason_tokens))
            * tasks.jitter[selected, idx]
        )
        correct[selected] = tasks.quality[selected, idx] < np.asarray(model.quality)[tasks.kind[selected]] * retention[selected]
    return costs, seconds, correct, reasons


def simulate(tasks, policy, cfg):
    n = len(tasks)
    ideal = choose_tier(tasks.complexity, tasks.risk, cfg.route_low, cfg.route_high)
    mistaken = tasks.route_draw < cfg.route_error
    neighbor = np.where(ideal == 0, 1, np.where(ideal == 2, 1, ideal + tasks.route_direction))
    tier = np.where(mistaken, neighbor, ideal) if policy.route else np.full(n, policy.initial)
    inp = np.minimum(tasks.input_tokens, policy.input_budget) if policy.input_budget is not None else tasks.input_tokens
    out = np.minimum(tasks.output_tokens, cfg.output_budget)
    allowed = tasks.allowed if policy.architecture else np.ones(n, dtype=bool)
    response_eligible = allowed & tasks.cache_eligible & policy.architecture & (tasks.risk < 0.50)
    response_hit = response_eligible & (tasks.response_draw < cfg.response_hit)
    response_fee = np.where(response_eligible, cfg.cache_lookup, 0.0)
    response_affordable = response_fee <= cfg.cap
    response_hit &= response_affordable
    response_fee *= response_affordable
    needs_model = allowed & response_affordable & ~response_hit
    batch = needs_model & tasks.offline & policy.batch
    cache_eligible = needs_model & tasks.cache_eligible & policy.cache & (~batch | cfg.stack_discounts)
    prefix_hit = cache_eligible & (tasks.cache_draw < cfg.cache_hit)
    cached = np.where(prefix_hit, np.minimum(tasks.prefix, np.floor(inp * cfg.cache_coverage).astype(int)), 0)
    prefix_hit = cached > 0
    first, first_time, first_correct, first_reason = _model_attempt(tasks, cfg, tier, inp, out, cached, batch)
    validate = needs_model & policy.cascade & (tier < 2)
    early = (
        cfg.retrieval_cost + np.where(tasks.kind == 2, cfg.tool_cost, 0.0)
        + np.where(policy.route, cfg.router_cost, 0.0) + cache_eligible * cache_overhead(cfg)
    )
    called = needs_model & (response_fee + early + first + validate * cfg.validation_cost <= cfg.cap)
    validated = called & validate
    rejected = validated & validator_reject(first_correct, tasks.validation[:, 0], cfg.detection, cfg.false_reject)
    support = response_fee + called * early
    initial_cost = called * first
    check_cost = validated * cfg.validation_cost
    cost = support + initial_cost + check_cost
    final, final_time, premium_ok, final_reason = _model_attempt(
        tasks, cfg, np.full(n, 2), inp, out, np.zeros(n, dtype=int), np.zeros(n, dtype=bool),
    )
    wants_fallback = rejected & (cfg.fallback_limit > 0)
    fallback = wants_fallback & (cost + final + cfg.validation_cost <= cfg.cap)
    final_cost = fallback * (final + cfg.validation_cost)
    cost += final_cost
    final_rejected = fallback & validator_reject(premium_ok, tasks.validation[:, 1], cfg.detection, cfg.false_reject)
    delivered = response_hit | (called & ~rejected) | (fallback & ~final_rejected)
    timing = response_fee.astype(bool) * 0.015 + called * (
        0.08 + first_time + batch * cfg.batch_delay + validated * 0.06
    ) + fallback * (final_time + 0.06)
    deadline = delivered & policy.architecture & (timing > tasks.deadline)
    delivered &= ~deadline
    has_answer = np.where(response_hit, tasks.quality[:, 2] < cfg.response_quality,
                          np.where(fallback, premium_ok, first_correct))
    budget_blocked = (allowed & ~response_affordable) | (needs_model & ~called) | (wants_fallback & ~fallback)
    return Replay(
        cost, timing, delivered & has_answer, delivered, budget_blocked, ~allowed, deadline,
        tier, ideal, called, first_correct, validated, rejected, fallback, premium_ok, final_rejected,
        response_eligible & response_affordable, response_hit, called & prefix_hit, called & cache_eligible, called & batch,
        inp, out, called * first_reason + fallback * final_reason,
        np.column_stack((support, initial_cost, check_cost, final_cost)),
    )


def cost_per_success(total, successes):
    return total / successes if successes else None


def metrics(replay, count=None):
    subset = slice(count)
    cost = float(replay.cost[subset].sum())
    successes = int(replay.success[subset].sum())
    n = len(replay.cost[subset])
    tiers = np.bincount(replay.tier[subset][replay.called[subset]], minlength=3)
    return {
        "tasks": n, "cost": cost, "per_task": cost / n, "per_success": cost_per_success(cost, successes),
        "successes": successes, "failures": n - successes, "quality": successes / n,
        "wrong": int((replay.delivered[subset] & ~replay.success[subset]).sum()),
        "mean": float(replay.latency[subset].mean()), "p95": float(np.quantile(replay.latency[subset], 0.95)),
        "budget_blocks": int(replay.budget_blocked[subset].sum()), "fallbacks": int(replay.fallback[subset].sum()),
        "prefix_hits": int(replay.prefix_hit[subset].sum()), "response_hits": int(replay.response_hit[subset].sum()),
        "routing_errors": int((replay.called[subset] & (replay.tier[subset] != replay.ideal[subset])).sum()),
        "models": tiers.tolist(), "calls": int(tiers.sum() + replay.fallback[subset].sum()),
    }


def comparisons(cfg):
    return (
        Policy("Premium only"), Policy("Small only", initial=0), Policy("Routing only", route=True),
        Policy("Prefix cache only", cache=True), Policy("Token budget only", input_budget=cfg.input_budget),
        Policy("Small-first cascade", initial=0, cascade=True),
        Policy("Combined", route=True, input_budget=cfg.input_budget, cache=True, batch=True, cascade=True),
        Policy("Severe context cap", input_budget=max(1, cfg.input_budget // 12)),
    )


def frontier(rows):
    mask = np.zeros(len(rows), dtype=bool)
    valid = [i for i, row in enumerate(rows) if row["per_success"] is not None]
    points = np.asarray([(rows[i]["per_success"], rows[i]["p95"], -rows[i]["quality"]) for i in valid])
    for pos, point in zip(valid, points):
        dominated = (points <= point).all(axis=1) & (points < point).any(axis=1)
        mask[pos] = not dominated.any()
    return mask


def feasible(row, cfg):
    return (row["per_success"] is not None and row["quality"] >= cfg.quality_floor
            and 1 - row["quality"] <= cfg.failure_limit + 1e-12 and row["p95"] <= cfg.p95_limit
            and row["per_task"] <= cfg.policy_budget)


def select_policy(rows, cfg):
    return min((row for row in rows if feasible(row, cfg)), key=lambda row: row["per_success"], default=None)


def policy_grid(tasks, cfg):
    lows = (max(0.0, cfg.route_low - 0.10), cfg.route_low, min(cfg.route_high, cfg.route_low + 0.13))
    budgets = (max(1, cfg.input_budget // 2), cfg.input_budget, cfg.input_budget * 2)
    caches = [(0.0, 0.0)]
    if cfg.cache_hit > 0:
        caches.extend(((cfg.cache_hit, 0.25), (cfg.cache_hit, cfg.cache_coverage)))
    validators = ((False, cfg.detection), (True, 0.55), (True, cfg.detection))
    grid = product(dict.fromkeys(budgets), dict.fromkeys(lows), dict.fromkeys(caches),
                   dict.fromkeys(validators), (False, True))
    rows = []
    for idx, (tokens, low, (hit, coverage), (cascade, detection), batch) in enumerate(grid, start=1):
        policy_cfg = replace(cfg, route_low=min(low, cfg.route_high), cache_hit=hit,
                             cache_coverage=coverage, detection=detection)
        policy = Policy(f"P{idx:03}", route=True, input_budget=tokens, cache=hit > 0, batch=batch, cascade=cascade)
        row = metrics(simulate(tasks, policy, policy_cfg))
        row.update(asdict(policy), low=policy_cfg.route_low, hit=hit, coverage=coverage, detection=detection)
        rows.append(row)
    return rows
