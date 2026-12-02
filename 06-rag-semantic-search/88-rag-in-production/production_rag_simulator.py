"""Shared numerical production-RAG simulation. All service behavior is synthetic."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import heapq
import json
import math
from time import perf_counter

import numpy as np
import pandas as pd

from from_scratch import Answer, ResponseCache, Scope, cache_key, unit_vector

CATEGORIES = ("refund", "shipping", "payment", "support", "account", "unsupported")
CENTERS = np.array([unit_vector(v) for v in [(1, .1, .1), (.1, 1, .1), (.1, .1, 1),
                                            (-1, .2, .3), (.3, -1, .2), (-.2, -.3, -1)]])
COST_PARTS = ("authorization", "cache", "embedding", "retrieval", "reranking",
              "primary", "fallback", "validation", "evaluation")


def finite(value, name, low=0, high=math.inf):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite in [{low}, {high}]")
    return float(value)


def token_cost(input_tokens, output_tokens, input_price=1.5, output_price=6.0):
    for name, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens),
                        ("input_price", input_price), ("output_price", output_price)):
        finite(value, name)
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def reference(category, intent, version):
    if category == 5:
        return None
    value = (30 if version == 1 else 15) if category == 0 else (5, 1, 8, 2)[category-1]
    return f"{CATEGORIES[category]} / condition-{intent}: {value}"


@dataclass(frozen=True)
class Request:
    id: int
    arrival_ms: float
    query: str
    category: int
    intent: int
    tenant: str
    permission: str
    authorized: bool
    complexity: float
    vector: tuple[float, ...]
    retrieval_ms: float
    primary_ms: float
    fallback_ms: float
    query_tokens: int
    output_tokens: int
    rank_u: float
    retrieval_u: float
    primary_u: tuple[float, ...]
    primary_quality_u: tuple[float, ...]
    fallback_u: float
    fallback_quality_u: float
    shared_u: float
    validation_u: float
    jitter: tuple[float, ...]
    cold_ms: float = 0
    phase: str = "normal"


@dataclass(frozen=True)
class Workload:
    requests: tuple[Request, ...]
    update_ms: float
    seed: int
    split: str = "workload"


def generate_workload(n=1500, seed=42, repetition=.75, popularity="skewed", split="workload", spacing_ms=1400):
    if type(n) is not int or n < 5 or type(seed) is not int or seed < 0:
        raise ValueError("n must be an integer >= 5 and seed a nonnegative integer")
    finite(repetition, "repetition", 0, 1)
    finite(spacing_ms, "spacing_ms", 1)
    if popularity not in {"uniform", "skewed"}:
        raise ValueError("popularity must be uniform or skewed")
    rng = np.random.default_rng(seed)
    rows, arrival = [], 0.0
    for i in range(n):
        fraction = i/n
        phase = ("traffic_spike" if .15 <= fraction < .23 else "degradation" if .30 <= fraction < .38
                 else "primary_outage" if .38 <= fraction < .46 else "recovery" if .46 <= fraction < .52
                 else "retrieval_incident" if .64 <= fraction < .70 else "shared_outage" if .75 <= fraction < .79 else "normal")
        arrival += spacing_ms * (.16 if phase == "traffic_spike" and split == "workload" else 1)
        category = int(rng.choice(6, p=[.38, .21, .13, .10, .10, .08] if popularity == "skewed" else None))
        intent = int(rng.integers(2))
        repeated = rng.random() < repetition
        query = f"{split}/{CATEGORIES[category]}/condition-{intent}/" + ("common" if repeated else str(i))
        vector = unit_vector(CENTERS[category] + rng.normal(0, .018, 3) + intent*np.array([0, .008, -.008]))
        rows.append(Request(i, arrival, query, category, intent, f"tenant-{i%2}", f"scope-{i%3}",
                            bool(rng.random() > .02), float(rng.uniform(.1, 1)), vector,
                            float(rng.lognormal(4.7, .35)), float(rng.lognormal(6.05, .55)),
                            float(rng.lognormal(5.6, .40)), int(rng.integers(35, 100)), int(rng.integers(80, 350)),
                            float(rng.random()), float(rng.random()), tuple(rng.random(3)), tuple(rng.random(3)),
                            float(rng.random()), float(rng.random()), float(rng.random()), float(rng.random()),
                            tuple(rng.random(3)), 450.0 if rng.random() < .035 else 0.0, phase))
    return Workload(tuple(rows), rows[int(.60*n)].arrival_ms, seed, split)


@dataclass(frozen=True)
class Config:
    name: str = "versioned exact + fallback"
    cache: str = "exact"
    ttl_ms: float | None = 30_000
    versioned: bool = True
    threshold: float = .97
    top_k: int = 4
    context_tokens: int = 1200
    rerank: bool = True
    model: str = "adaptive"
    policy: str = "fallback"
    retries: int = 2
    primary_failure: float = .06
    fallback_failure: float = .04
    shared_failure: float = 0.0
    retrieval_quality: float = .86
    validator_recall: float = .8
    deadline_ms: float = 1600
    primary_timeout_ms: float = 850
    fallback_reserve_ms: float = 350
    timeout_policy: str = "reserved"
    input_price: float = 1.5
    output_price: float = 6.0
    ingestion_lag_ms: float = 0
    breaker_threshold: int = 3
    breaker_reset_ms: float = 12_000

    def __post_init__(self):
        for name, allowed in (("cache", {"none", "exact", "semantic"}), ("model", {"small", "large", "adaptive"}),
                              ("policy", {"none", "retry", "fallback", "breaker"}),
                              ("timeout_policy", {"fixed", "global", "reserved", "adaptive"})):
            if getattr(self, name) not in allowed:
                raise ValueError(f"invalid {name}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("configuration needs a name")
        for name in ("versioned", "rerank"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name, minimum, maximum in (("top_k", 1, 20), ("context_tokens", 0, 32_000), ("retries", 0, 2), ("breaker_threshold", 1, 100)):
            if type(getattr(self, name)) is not int or not minimum <= getattr(self, name) <= maximum:
                raise ValueError(f"invalid {name}")
        for name in ("primary_failure", "fallback_failure", "shared_failure", "retrieval_quality", "validator_recall"):
            finite(getattr(self, name), name, 0, 1)
        finite(self.threshold, "threshold", -1, 1)
        for name in ("deadline_ms", "primary_timeout_ms", "breaker_reset_ms"):
            finite(getattr(self, name), name, .001)
        for name in ("input_price", "output_price", "ingestion_lag_ms", "fallback_reserve_ms"):
            finite(getattr(self, name), name)
        if self.ttl_ms is not None:
            finite(self.ttl_ms, "ttl_ms", .001)


@dataclass
class CircuitBreaker:
    threshold: int = 3
    reset_ms: float = 12_000
    state: str = "CLOSED"
    failures: int = 0
    reopen_at: float = 0

    def __post_init__(self):
        if type(self.threshold) is not int or self.threshold < 1:
            raise ValueError("breaker threshold must be positive")
        finite(self.reset_ms, "reset_ms", .001)

    def allow(self, now):
        finite(now, "now")
        if self.state == "OPEN" and now >= self.reopen_at:
            self.state = "HALF_OPEN"
        return self.state != "OPEN"

    def observe(self, success, now):
        if success:
            self.state, self.failures = "CLOSED", 0
        else:
            self.failures += 1
            if self.state == "HALF_OPEN" or self.failures >= self.threshold:
                self.state, self.reopen_at = "OPEN", now + self.reset_ms


@dataclass
class Simulation:
    frame: pd.DataFrame
    traces: dict[str, list[dict]]
    config: Config
    python_ms: float


def simulate(workload: Workload, config: Config, trace_ids=None) -> Simulation:
    if not isinstance(workload, Workload) or not workload.requests or not isinstance(config, Config):
        raise ValueError("provide a nonempty Workload and Config")
    arrivals = [r.arrival_ms for r in workload.requests]
    if any(not math.isfinite(t) or t < 0 for t in arrivals) or any(b < a for a, b in zip(arrivals, arrivals[1:])):
        raise ValueError("workload arrivals must be finite, nonnegative and ordered")
    if len({r.id for r in workload.requests}) != len(arrivals):
        raise ValueError("request IDs must be unique")
    clock_start = perf_counter()
    capture = set(trace_ids or ())
    cache = ResponseCache(config.ttl_ms if config.ttl_ms is not None else 1e15, max_entries=128)
    breaker = CircuitBreaker(config.breaker_threshold, config.breaker_reset_ms)
    records, traces, pending = [], {}, []
    worker_free = 0.0
    for req in workload.requests:
        request_clock = perf_counter()
        while pending and pending[0] <= req.arrival_ms:
            heapq.heappop(pending)
        queue_depth = len(pending)
        start = max(req.arrival_ms, worker_free)
        elapsed = start - req.arrival_ms
        queue_ms = elapsed
        events = []
        costs = dict.fromkeys(COST_PARTS, 0.0)
        input_tokens = output_tokens = primary_attempts = retries = 0
        fallback_attempted = fallback_executed = fallback_completed = fallback_correct = False
        primary_success = generation_eligible = rate_limited = False
        cache_kind, hit_score, answer, source_id, source_version = "disabled", None, None, None, None
        rank, retrieval_recall, reciprocal_rank = None, None, None
        retrieved = []
        true_version = 2 if req.arrival_ms >= workload.update_ms else 1
        lag = config.ingestion_lag_ms + (25_000 if req.phase == "retrieval_incident" else 0)
        index_version = 2 if req.arrival_ms-lag >= workload.update_ms else 1
        truth = reference(req.category, req.intent, true_version)
        status, reason, operational_error = "abstain", "unstarted", False
        global_budget = config.timeout_policy != "fixed"
        last_token_count = 0
        breaker_changes = []

        def emit(stage, duration=0.0, charge=0.0, part=None, outcome="ok", requested_ms=None):
            nonlocal elapsed
            before = elapsed
            elapsed += duration
            if part:
                costs[part] += charge
            if req.id in capture:
                events.append({"correlation_id":f"{config.name}/{req.id}", "request_id":req.id,
                               "stage":stage, "start_ms":before, "duration_ms":duration,
                               "requested_ms":duration if requested_ms is None else requested_ms,
                               "elapsed_ms":elapsed, "remaining_ms":max(0, config.deadline_ms-elapsed),
                               "cost":charge, "cumulative_cost":sum(costs.values()), "outcome":outcome,
                               "documents":len(retrieved), "input_tokens":input_tokens,
                               "output_tokens":output_tokens, "breaker":breaker.state})

        def stage(name, duration, charge=0, part=None, cap=None, failed=False):
            remaining = max(0, config.deadline_ms-elapsed) if global_budget else math.inf
            allowed = min(remaining, cap if cap is not None else math.inf)
            if allowed <= 0:
                emit(name, outcome="budget_rejected", requested_ms=duration)
                return False
            used = min(duration, allowed)
            outcome = "timeout" if used < duration else "failure" if failed else "ok"
            emit(name, used, charge, part, outcome, duration)
            return used >= duration and not failed

        def generation(kind, attempt, supported):
            nonlocal input_tokens, output_tokens, last_token_count, rate_limited, primary_attempts
            large = config.model == "large" or (config.model == "adaptive" and req.complexity > .55)
            multiplier = (1.35 if large else .75) if kind == "primary" else .70
            duration = (req.primary_ms if kind == "primary" else req.fallback_ms) * multiplier
            if kind == "primary" and req.phase in {"degradation", "recovery"}:
                duration *= 2.2
            failure_prob = config.primary_failure if kind == "primary" else config.fallback_failure
            if kind == "primary" and req.phase == "primary_outage":
                failure_prob = 1.0
            elif kind == "primary" and req.phase in {"degradation", "recovery"}:
                failure_prob = max(failure_prob, .45)
            draw = req.primary_u[attempt] if kind == "primary" else req.fallback_u
            shared_probability = max(config.shared_failure, .95 if req.phase == "shared_outage" and config.shared_failure > 0 else 0)
            failed = draw < failure_prob or req.shared_u < shared_probability
            limited = kind == "primary" and req.phase == "degradation" and draw < .22
            if limited:
                duration, rate_limited = 25.0, True
            reserve = 21.0
            if kind == "primary":
                if config.policy in {"fallback", "breaker"} and config.timeout_policy in {"reserved", "adaptive"}:
                    reserve += config.fallback_reserve_ms
                cap = config.primary_timeout_ms * (.6+.6*req.complexity if config.timeout_policy == "adaptive" else 1)
            else:
                cap = 1000.0 if not global_budget else math.inf
            if global_budget:
                cap = min(cap, max(0.0, config.deadline_ms-elapsed-reserve))
            if cap <= 0:
                emit(kind, outcome="budget_rejected", requested_ms=duration)
                return False, None, None, None
            if kind == "primary":
                primary_attempts += 1
            ni = req.query_tokens + min(config.context_tokens, config.top_k*250) + 180
            no = 0 if limited else int(req.output_tokens * min(1, cap/duration))
            input_tokens += ni
            output_tokens += no
            last_token_count = no
            price_scale = (2 if large else .6) if kind == "primary" else .45
            charge = token_cost(ni, no, config.input_price*price_scale, config.output_price*price_scale)
            ok = stage(kind, duration, charge, kind, cap=cap, failed=failed)
            if not ok:
                return False, None, None, None
            accuracy = (.96 if large else .87) if kind == "primary" else .85
            quality_draw = req.primary_quality_u[attempt] if kind == "primary" else req.fallback_quality_u
            correct_generation = quality_draw < (accuracy if supported else .035)
            text = reference(req.category, req.intent, index_version) if correct_generation else f"Unsupported generated claim {req.id}."
            if text is None:
                text = f"Unverifiable answer {req.id}."
            doc = f"doc-{req.category}-{req.intent}" if supported else "unrelated-doc"
            return True, text, doc, index_version

        if queue_ms:
            elapsed = 0
            emit("queue", min(queue_ms, config.deadline_ms) if global_budget else queue_ms)
        if global_budget and queue_ms >= config.deadline_ms:
            status, reason, operational_error = "deadline", "expired_in_queue", True
        elif not stage("authorization", 3, .00001, "authorization"):
            status, reason, operational_error = "deadline", "authorization_timeout", True
        elif not req.authorized:
            status, reason = "denied", "authorization_denied"
        else:
            scope = Scope(req.tenant, req.permission, str(index_version) if config.versioned else "unversioned")
            entry = None
            cache_kind = "miss" if config.cache != "none" else "disabled"
            if config.cache != "none" and stage("cache_lookup", 2, .00001, "cache"):
                cached = cache.entries.get(cache_key(req.query, scope))
                if cached and cached.expires_ms <= req.arrival_ms+elapsed:
                    cache_kind = "expired"
                entry = cache.exact(req.query, scope, req.arrival_ms+elapsed)
                if entry:
                    cache_kind = "exact"
                elif config.cache == "semantic":
                    entry, hit_score = cache.semantic(req.vector, scope, req.arrival_ms+elapsed, config.threshold)
                    if entry:
                        cache_kind = "semantic"
            if entry:
                answer, source_id, source_version = entry.answer.text, entry.answer.source_id, int(entry.answer.source_version)
                emit("cache_hit", outcome=cache_kind)
                status, reason = "answer", f"{cache_kind}_cache"
            else:
                if config.cache != "none":
                    emit("cache_miss", outcome=cache_kind)
                cold_ok = stage("cold_start", req.cold_ms) if req.cold_ms else True
                embedded = cold_ok and stage("embedding", 25+req.query_tokens*.15,
                                            req.query_tokens*.10/1e6, "embedding")
                retrieval_failed = req.retrieval_u < (.20 if req.phase == "retrieval_incident" else .025)
                ret = embedded and stage("retrieval", req.retrieval_ms*(2.8 if req.phase == "retrieval_incident" else 1),
                                         .00012+.00001*config.top_k, "retrieval", failed=retrieval_failed)
                if not ret:
                    status, reason, operational_error = "abstain", "retrieval_failure_or_timeout", True
                else:
                    probability = max(.05, config.retrieval_quality-.15*req.complexity-(.35 if req.phase == "retrieval_incident" else 0))
                    rank = 1+int(math.log(max(1e-12, 1-req.rank_u))/math.log(max(.0001, 1-probability)))
                    if req.category == 5:
                        rank = 999
                    retrieved = [f"doc-{req.category}-{req.intent}" if j == rank else f"noise-{j}" for j in range(1, config.top_k+1)]
                    retrieval_recall = int(rank <= config.top_k) if req.category != 5 else None
                    reciprocal_rank = 1/rank if req.category != 5 and rank <= config.top_k else 0 if req.category != 5 else None
                    ready = not config.rerank or stage("reranking", 15*config.top_k, .000015*config.top_k, "reranking")
                    context_rank = 1 if config.rerank and rank <= config.top_k else rank
                    supported = req.category != 5 and rank <= config.top_k and context_rank <= config.context_tokens//250
                    ready = ready and stage("context", 5+config.context_tokens*.005)
                    generation_eligible = ready
                    generated = False
                    if ready:
                        for attempt in range(1+(config.retries if config.policy == "retry" else 0)):
                            if config.policy == "breaker":
                                old = breaker.state
                                allowed = breaker.allow(req.arrival_ms+elapsed)
                                if old != breaker.state:
                                    breaker_changes.append({"time_ms":req.arrival_ms+elapsed,"from":old,"to":breaker.state})
                                    emit("breaker_transition", outcome=f"{old}->{breaker.state}")
                                if not allowed:
                                    emit("breaker_blocked", outcome=breaker.state)
                                    break
                            attempts_before = primary_attempts
                            generated, text, doc, ver = generation("primary", attempt, supported)
                            if config.policy == "breaker" and primary_attempts > attempts_before:
                                old = breaker.state
                                breaker.observe(generated, req.arrival_ms+elapsed)
                                if old != breaker.state:
                                    breaker_changes.append({"time_ms":req.arrival_ms+elapsed,"from":old,"to":breaker.state})
                                    emit("breaker_transition", outcome=f"{old}->{breaker.state}")
                            if generated:
                                primary_success = True
                                break
                            if config.policy == "retry" and attempt < config.retries:
                                delay = 60*2**attempt*(.5+req.jitter[attempt])
                                if not stage("retry_backoff", delay):
                                    break
                                retries += 1
                        if not generated and config.policy in {"fallback", "breaker"}:
                            if not global_budget or config.deadline_ms-elapsed > 21:
                                fallback_attempted = True
                                fallback_executed = True
                                generated, text, doc, ver = generation("fallback", 0, supported)
                                fallback_completed = generated
                                fallback_correct = generated and text == truth and supported and ver == true_version
                        if generated:
                            faithful = text == reference(req.category, req.intent, ver) and doc != "unrelated-doc"
                            rejected = (not faithful and req.validation_u < config.validator_recall) or (faithful and req.validation_u > .99)
                            validated = stage("validation", 20, .000025, "validation", failed=rejected)
                            if validated:
                                answer, source_id, source_version = text, doc, ver
                                status, reason = "answer", "validated_shape_and_sampled_support"
                                if config.cache != "none" and stage("cache_write", 1, .00001, "cache"):
                                    cache.put(req.query, scope, Answer(answer, source_id, str(source_version)),
                                              req.arrival_ms+elapsed, req.vector)
                            else:
                                status, reason = "abstain", "validation_rejected_or_timed_out"
                        else:
                            status, reason, operational_error = "abstain", "generation_unavailable_or_timeout", True
                    else:
                        status, reason, operational_error = "deadline", "context_budget", True
        deadline_exceeded = elapsed > config.deadline_ms + 1e-8
        if global_budget and elapsed >= config.deadline_ms-1e-8 and answer is None:
            status, reason, operational_error = "deadline", "global_deadline", True
        stale = answer is not None and source_version != true_version
        correct = answer is not None and truth is not None and answer == truth
        faithful = answer is not None and source_id == f"doc-{req.category}-{req.intent}" and answer == reference(req.category, req.intent, source_version)
        # This proxy evaluates the cached source actually used. A different intent
        # may be faithful to its old source but is not faithful to this question.
        useful = correct and faithful and not stale and not deadline_exceeded and req.authorized
        expected_abstention = req.category == 5 or not req.authorized
        task_success = (status in {"abstain", "denied"} if expected_abstention else useful)
        emit("evaluation", charge=.00003, part="evaluation", outcome="offline_proxy")
        emit("response", outcome=status)
        service_finish = req.arrival_ms+elapsed
        if not (global_budget and queue_ms >= config.deadline_ms):
            worker_free = max(worker_free, service_finish)
        heapq.heappush(pending, service_finish)
        record = {"request_id":req.id, "configuration":config.name, "arrival_ms":req.arrival_ms,
                  "category":CATEGORIES[req.category], "query":req.query, "intent":req.intent,
                  "tenant":req.tenant, "permission":req.permission, "authorized":req.authorized,
                  "answerable":req.category != 5, "true_version":true_version, "index_version":index_version,
                  "reference":truth, "answer":answer, "source_id":source_id, "source_version":source_version,
                  "phase":req.phase, "status":status, "reason":reason,
                  "technical_success":not operational_error and not deadline_exceeded,
                  "correct":correct, "faithfulness_proxy":faithful, "useful":useful,
                  "task_success":bool(task_success), "expected_abstention":expected_abstention,
                  "appropriate_abstention":status in {"abstain", "denied"} if expected_abstention else None,
                  "incorrect_abstention":req.category != 5 and req.authorized and answer is None,
                  "citation_validity_proxy":source_id is not None and source_id.startswith("doc-"),
                  "answer_relevance_proxy":source_id == f"doc-{req.category}-{req.intent}" if answer is not None else None,
                  "cache_kind":cache_kind, "cache_hit":cache_kind in {"exact", "semantic"},
                  "cache_false_hit":cache_kind in {"exact", "semantic"} and not correct,
                  "cache_similarity":hit_score, "stale":stale, "latency_ms":elapsed,
                  "queue_ms":queue_ms, "queue_depth":queue_depth,
                  "deadline_exceeded":deadline_exceeded, "deadline_failure":status == "deadline" or deadline_exceeded,
                  "primary_attempts":primary_attempts, "primary_success":primary_success,
                  "retries":retries, "rate_limited":rate_limited, "fallback_attempted":fallback_attempted,
                  "fallback_executed":fallback_executed, "fallback_completed":fallback_completed, "fallback_correct":fallback_correct,
                  "generation_eligible":generation_eligible, "breaker_state":breaker.state,
                  "breaker_transitions":breaker_changes,
                  "input_tokens":input_tokens, "output_tokens":output_tokens,
                  "retrieval_recall":retrieval_recall, "reciprocal_rank":reciprocal_rank,
                  "retrieved_ids":retrieved, "index_age_ms":max(0, req.arrival_ms-workload.update_ms) if index_version != true_version else 0,
                  "ingestion_incident":req.phase == "retrieval_incident", "cost":sum(costs.values()),
                  **{f"cost_{part}":value for part, value in costs.items()},
                  "local_python_ms":(perf_counter()-request_clock)*1000}
        records.append(record)
        if req.id in capture:
            traces[str(req.id)] = events
    return Simulation(pd.DataFrame(records), traces, config, (perf_counter()-clock_start)*1000)


def ratio(numerator, denominator):
    return float(numerator/denominator) if denominator else None


def metrics(frame):
    if frame.empty:
        raise ValueError("metrics need nonempty request results")
    n = len(frame)
    answers = frame.answer.notna()
    eligible = frame.generation_eligible
    primary_failed = eligible & ~frame.primary_success
    p1 = ratio(frame.primary_success.sum(), eligible.sum())
    p2 = ratio((primary_failed & frame.fallback_completed).sum(), primary_failed.sum())
    return {"requests":n, "mean_ms":float(frame.latency_ms.mean()),
            **{f"p{p}_ms":float(frame.latency_ms.quantile(p/100)) for p in (50,95,99)},
            "total_cost":float(frame.cost.sum()), "mean_cost":float(frame.cost.mean()),
            "cost_per_useful":ratio(frame.cost.sum(), frame.useful.sum()),
            "cost_per_delivered":ratio(frame.cost.sum(), frame.technical_success.sum()),
            "availability":float(frame.technical_success.mean()), "correct_rate":float(frame.correct.mean()),
            "useful_rate":float(frame.useful.mean()), "task_success":float(frame.task_success.mean()),
            "correct_per_answer":ratio(frame.correct.sum(), answers.sum()),
            "faithfulness_proxy":float(frame.loc[answers,"faithfulness_proxy"].mean()) if answers.any() else None,
            "answer_relevance_proxy":float(frame.answer_relevance_proxy.dropna().mean()) if frame.answer_relevance_proxy.notna().any() else None,
            "citation_validity_proxy":ratio(frame.citation_validity_proxy.sum(), answers.sum()),
            "abstention_rate":float((~answers).mean()), "appropriate_abstention":float(frame.appropriate_abstention.dropna().mean()) if frame.appropriate_abstention.notna().any() else None,
            "incorrect_abstention_rate":float(frame.incorrect_abstention.mean()),
            "hit_rate":float(frame.cache_hit.mean()), "false_hit_rate":ratio(frame.cache_false_hit.sum(), frame.cache_hit.sum()),
            "stale_rate":float(frame.stale.mean()), "deadline_violation_rate":float(frame.deadline_exceeded.mean()),
            "deadline_failure_rate":float(frame.deadline_failure.mean()),
            "fallback_attempt_rate":float(frame.fallback_attempted.mean()),
            "fallback_execution_rate":ratio(frame.fallback_executed.sum(), frame.fallback_attempted.sum()),
            "fallback_completion_rate":ratio(frame.fallback_completed.sum(), frame.fallback_attempted.sum()),
            "fallback_correct_rate":ratio(frame.fallback_correct.sum(), frame.fallback_attempted.sum()),
            "retry_rate":float(frame.retries.mean()), "model_calls":int(frame.primary_attempts.sum()+frame.fallback_attempted.sum()),
            "input_tokens":int(frame.input_tokens.sum()), "output_tokens":int(frame.output_tokens.sum()),
            "recall_at_k":float(frame.retrieval_recall.dropna().mean()) if frame.retrieval_recall.notna().any() else None,
            "mrr":float(frame.reciprocal_rank.dropna().mean()) if frame.reciprocal_rank.notna().any() else None,
            "primary_success_probability":p1, "fallback_given_primary_failure":p2,
            "conditional_success_identity":p1+(1-p1)*(p2 or 0) if p1 is not None else None,
            "observed_generation_execution_success":ratio((eligible & (frame.primary_success | frame.fallback_completed)).sum(), eligible.sum())}


def wilson(successes, total, z=1.959963984540054):
    if type(total) is not int or type(successes) is not int or total < 1 or not 0 <= successes <= total:
        raise ValueError("Wilson interval needs integer 0 <= successes <= total, total > 0")
    finite(z, "z", .001)
    p, z2 = successes/total, z*z
    center, half = (p+z2/(2*total))/(1+z2/total), z*math.sqrt(p*(1-p)/total+z2/(4*total*total))/(1+z2/total)
    return max(0, center-half), min(1, center+half)


def pareto_mask(cost, latency, quality):
    points = np.column_stack((cost, latency, -np.asarray(quality)))
    if not np.isfinite(points).all():
        raise ValueError("Pareto objectives must be finite")
    return np.array([not np.any(np.all(points <= p, axis=1) & np.any(points < p, axis=1)) for p in points], dtype=bool)


def deterministic_digest(value):
    def clean(item):
        if isinstance(item, dict):
            return {k:clean(v) for k,v in item.items() if not k.startswith("local_") and k != "python_ms"}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        return item
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def records(frame):
    return json.loads(frame.to_json(orient="records"))


def pipeline_schedule(parallel=True, contention=0.0, queue_ms=0.0, sync_ms=25.0):
    finite(contention, "contention", 0, 5)
    finite(queue_ms, "queue_ms")
    finite(sync_ms, "sync_ms")
    definitions = [("queue", queue_ms, ()), ("embedding", 80, ("queue",)),
                   ("dense", 180, ("embedding",)), ("sparse", 110, ("embedding",)),
                   ("metadata", 60, ("embedding",)), ("fetch", 160, ("dense", "sparse", "metadata")),
                   ("rerank", 100, ("fetch",)), ("generation", 650, ("rerank",)),
                   ("validation", 30, ("generation",))]
    ends, rows, previous = {}, [], 0
    for name, duration, dependencies in definitions:
        if parallel and name in {"dense", "sparse", "metadata"}:
            duration *= 1+2*contention
        start = max((ends[d] for d in dependencies), default=0)
        if not parallel:
            start = max(start, previous)
        if parallel and name == "fetch":
            start += sync_ms
        ends[name] = previous = start+duration
        rows.append({"stage":name, "start_ms":start, "duration_ms":duration,
                     "end_ms":previous, "dependencies":list(dependencies)})
    return pd.DataFrame(rows)
