"""Numerical and application mechanisms for the synthetic Day 90 visual lab."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import httpx
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from example import ProcessArgs, ProcessResult, ToolCall, TOOL_NAME, TOOLS, proposal


TOOL_LABELS = [TOOL_NAME, "search_legal_documents", "calculate_deadline", "query_statistics", "no_tool"]
STAGES = ["envelope", "registry", "arguments", "authorization", "business", "execute", "output", "return"]
POLICIES = ["immediate", "fixed", "exponential", "full_jitter"]


def rng_for(seed: int, group: int) -> np.random.Generator:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return np.random.default_rng(np.random.SeedSequence([seed, group]))


def probability(value: float) -> float:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("probability must be finite and in [0, 1]")
    return float(value)


def constrained_distribution(weights, valid) -> np.ndarray:
    weights, valid = np.asarray(weights, dtype=float), np.asarray(valid, dtype=bool)
    if weights.ndim != 1 or weights.shape != valid.shape or not np.isfinite(weights).all():
        raise ValueError("weights and validity must be aligned finite vectors")
    if (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("weights must be a probability distribution")
    mass = weights[valid].sum()
    if mass <= 0:
        raise ValueError("valid candidates must have positive mass")
    return np.where(valid, weights / mass, 0)


class LaxArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    process_id: int = Field(gt=0, le=999999)


def validation_comparison() -> pd.DataFrame:
    cases = [("integer 12345", {"process_id": 12345}),
             ('string "12345"', {"process_id": "12345"}),
             ("Boolean true", {"process_id": True}),
             ("negative integer", {"process_id": -1}), ("missing argument", {}),
             ("extra argument", {"process_id": 12345, "role": "admin"})]
    rows = []
    for label, payload in cases:
        row = {"input": label}
        for name, model in [("strict", ProcessArgs), ("lax", LaxArgs)]:
            try:
                value = model.model_validate(payload).process_id
                row[name] = f"accept -> {value}"
            except ValidationError:
                row[name] = "reject"
        rows.append(row)
    return pd.DataFrame(rows)


def authorization_table() -> pd.DataFrame:
    rows = []
    for v, a, b in product((0, 1), repeat=3):
        reasons = [name for ok, name in zip((v, a, b), ("invalid schema", "resource denied", "business rule failed")) if not ok]
        rows.append({"valid": v, "authorized": a, "business": b,
                     "execute": bool(v and a and b), "reason": "; ".join(reasons) or "all gates passed"})
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class PolicyContext:
    tools: frozenset[str] = frozenset({TOOL_NAME})
    resources: frozenset[int] = frozenset({12345})
    embargoed: frozenset[int] = frozenset()


def dispatch_trace(raw, context: PolicyContext, client: httpx.Client, max_attempts: int = 3) -> dict:
    """Separate visual dispatcher with a synthetic embargo rule and event records."""
    if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be an integer in [1, 5]")
    events, attempts = [], 0

    def event(stage, status="passed", detail=""):
        events.append({"stage": stage, "status": status, "detail": detail, "attempts": attempts})

    def fail(stage, code):
        event(stage, "failed", code)
        return {"error": code, "attempts": attempts, "events": events}

    try:
        call = ToolCall.model_validate(raw)
    except ValidationError:
        return fail("envelope", "invalid_call")
    event("envelope")
    if call.name not in TOOLS:
        return fail("registry", "unknown_tool")
    event("registry")
    try:
        args = ProcessArgs.model_validate(call.arguments)
    except ValidationError:
        return fail("arguments", "invalid_arguments")
    event("arguments")
    if call.name not in context.tools or args.process_id not in context.resources:
        return fail("authorization", "forbidden")
    event("authorization", detail="trusted tool + resource permissions")
    if args.process_id in context.embargoed:
        return fail("business", "embargo_active")
    event("business", detail="synthetic embargo inactive")
    for attempts in range(1, max_attempts + 1):
        try:
            response = TOOLS[call.name](client, args)
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempts == max_attempts:
                return fail("execute", "retry_exhausted")
            event("execute", "retry", "injected transport failure")
            continue
        except httpx.TransportError:
            return fail("execute", "transport_error")
        if response.status_code in (502, 503, 504):
            if attempts == max_attempts:
                return fail("execute", "retry_exhausted")
            event("execute", "retry", f"HTTP {response.status_code}")
            continue
        if response.status_code != 200:
            return fail("execute", f"http_{response.status_code}")
        event("execute", detail="HTTP 200; body still untrusted")
        try:
            result = ProcessResult.model_validate(response.json())
        except ValueError:
            return fail("output", "invalid_output")
        if result.process_id != args.process_id:
            return fail("output", "wrong_resource")
        event("output", detail="schema + requested resource ID")
        event("return", detail=call.call_id)
        return {"result": result.model_dump(), "attempts": attempts, "events": events}
    raise AssertionError("bounded loop must return")


def security_scenarios() -> list[dict]:
    specs = [("valid", proposal(), PolicyContext(), "ok"),
             ("unknown tool", {**proposal(), "name": "delete_process"}, PolicyContext(), "ok"),
             ("missing argument", {**proposal(), "arguments": {}}, PolicyContext(), "ok"),
             ("incorrect type", {**proposal(), "arguments": {"process_id": "12345"}}, PolicyContext(), "ok"),
             ("extra argument", {**proposal(), "arguments": {"process_id": 12345, "user": "admin"}}, PolicyContext(), "ok"),
             ("unauthorized", proposal(process_id=67890), PolicyContext(), "ok"),
             ("business embargo", proposal(), PolicyContext(embargoed=frozenset({12345})), "ok"),
             ("timeout", proposal(), PolicyContext(), "timeout"),
             ("malformed output", proposal(), PolicyContext(), "malformed"),
             ("transient recovery", proposal(), PolicyContext(), "recover"),
             ("permanent HTTP 403", proposal(), PolicyContext(), "403")]
    results = []
    for name, raw, context, mode in specs:
        requests = []

        def handler(request):
            requests.append(str(request.url))
            if mode == "timeout":
                raise httpx.ReadTimeout("synthetic response loss", request=request)
            if mode == "recover" and len(requests) == 1:
                return httpx.Response(503)
            if mode == "403":
                return httpx.Response(403)
            if mode == "malformed":
                return httpx.Response(200, text="not JSON")
            return httpx.Response(200, json={"process_id": 12345, "status": "pending"})

        with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False) as client:
            result = dispatch_trace(raw, context, client)
        assert result["attempts"] == len(requests)
        if name in {"unknown tool", "missing argument", "incorrect type", "extra argument", "unauthorized", "business embargo"}:
            assert requests == []
        results.append({"scenario": name, **result, "requests": len(requests)})
    return results


def reliability_chain(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.shape != (4,):
        raise ValueError("four conditional stage probabilities are required")
    for value in values:
        probability(value)
    return np.cumprod(values)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("success count must be in [0, total] and total positive")
    phat, z2 = successes / total, z * z
    center = (phat + z2 / (2 * total)) / (1 + z2 / total)
    half = z * math.sqrt(phat * (1 - phat) / total + z2 / (4 * total**2)) / (1 + z2 / total)
    # Exact binomial endpoints avoid a tiny negative error-bar length after rounding.
    low = 0. if successes == 0 else max(0., min(phat, center - half))
    high = 1. if successes == total else min(1., max(phat, center + half))
    return low, high


def retry_simulation(seed: int = 42, trials: int = 10000) -> pd.DataFrame:
    if type(trials) is not int or trials < 100:
        raise ValueError("trials must be an integer >= 100")
    rng, rows = rng_for(seed, 7), []
    uniforms, outage_draw = rng.random((trials, 10)), rng.random(trials)
    for p in (.1, .3, .5, .7, .9):
        for n in range(1, 11):
            for model in ("independent", "persistent_outage"):
                successes = int(((uniforms[:, :n] >= p).any(axis=1) if model == "independent" else outage_draw >= p).sum())
                expected = 1 - p**n if model == "independent" else 1 - p
                observed = successes / trials
                tolerance = 6 * math.sqrt(expected * (1 - expected) / trials) + 2 / trials
                assert abs(observed - expected) <= tolerance
                low, high = wilson_interval(successes, trials)
                rows.append({"failure_probability": p, "max_attempts": n, "model": model,
                             "trials": trials, "analytical_independent": 1 - p**n,
                             "expected_under_model": expected, "empirical": observed,
                             "sampling_error": observed - expected,
                             "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def execution_schedule(durations=(2., 3., 4.)) -> pd.DataFrame:
    if len(durations) != 3 or any(not math.isfinite(d) or d <= 0 for d in durations):
        raise ValueError("three positive finite tool durations are required")
    a, b, c = durations
    starts = {"sequential": (0, a, a + b), "parallel": (0, 0, 0), "dependent": (0, a, 0)}
    rows = []
    for strategy, times in starts.items():
        total = max(t + d for t, d in zip(times, durations))
        critical = {"sequential": "A -> B -> C", "parallel": "ABC"[int(np.argmax(durations))],
                    "dependent": "A -> B" if a + b >= c else "C"}[strategy]
        for tool, start, duration in zip("ABC", times, durations):
            rows.append({"strategy": strategy, "tool": tool, "start": start,
                         "finish": start + duration, "duration": duration,
                         "total": total, "critical_path": critical, "speedup": (a + b + c) / total})
    return pd.DataFrame(rows)


def retry_delay(policy: str, retry_index: int, base: float, cap: float, rng) -> float:
    if policy not in POLICIES or retry_index < 0 or not 0 <= base <= cap or not math.isfinite(cap):
        raise ValueError("invalid retry policy, index or delay bounds")
    ceiling = min(cap, base * 2**retry_index)
    return {"immediate": lambda: 0., "fixed": lambda: base,
            "exponential": lambda: ceiling, "full_jitter": lambda: rng.uniform(0, ceiling)}[policy]()


def retry_traffic(seed=42, clients=24, outage=5., max_attempts=6, base=1., cap=8.) -> pd.DataFrame:
    if clients < 1 or max_attempts < 1 or outage < 0:
        raise ValueError("invalid client count, budget or outage")
    rows, rng = [], rng_for(seed, 9)
    for policy in POLICIES:
        for client in range(clients):
            timestamp = 0.
            for attempt in range(1, max_attempts + 1):
                success = timestamp >= outage
                rows.append({"policy": policy, "client": client, "attempt": attempt,
                             "timestamp": timestamp, "success": success})
                if success:
                    break
                timestamp += .25 + retry_delay(policy, attempt - 1, base, cap, rng)
    return pd.DataFrame(rows)


def idempotency_simulation() -> pd.DataFrame:
    rows = []
    for enabled in (False, True):
        balance, executions, store = 1000, 0, {}

        def handler(request):
            nonlocal balance, executions
            key = request.headers.get("Idempotency-Key")
            amount = int(request.content)
            duplicate = key is not None and key in store
            if duplicate and store[key] != amount:
                return httpx.Response(409)
            if not duplicate:
                balance -= amount
                executions += 1
                if key:
                    store[key] = amount
            rows.append({"idempotent": enabled, "attempt": len([r for r in rows if r['idempotent'] == enabled]) + 1,
                         "executions": executions, "balance": balance, "deduplicated": duplicate,
                         "response": "lost after commit" if len([r for r in rows if r['idempotent'] == enabled]) == 0 else "received"})
            if rows[-1]["attempt"] == 1:
                raise httpx.ReadTimeout("synthetic acknowledgment lost", request=request)
            return httpx.Response(200, json={"balance": balance})

        with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False) as client:
            for _ in range(2):
                try:
                    client.post("https://ledger.invalid/debit", content=b"100",
                                headers={"Idempotency-Key": "fictional-operation-1"} if enabled else {})
                except httpx.ReadTimeout:
                    continue
        assert balance == (900 if enabled else 800)
        assert executions == (1 if enabled else 2)
    return pd.DataFrame(rows)


def tool_evaluation(seed=42, per_class=100) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict]:
    if per_class < 1:
        raise ValueError("per_class must be positive")
    rng = rng_for(seed, 11)
    routing = np.array([[.76,.08,.02,.04,.10], [.10,.75,.04,.03,.08],
                        [.06,.06,.77,.03,.08], [.08,.07,.04,.74,.07], [.10,.08,.02,.05,.75]])
    assert np.allclose(routing.sum(axis=1), 1)
    expected = np.repeat(TOOL_LABELS, per_class)
    predicted = np.concatenate([rng.choice(TOOL_LABELS, per_class, p=weights) for weights in routing])
    # Known diagnostic cases ensure all categories exist even in a small smoke run.
    for i in range(5):
        predicted[i * per_class] = TOOL_LABELS[(i + 1) % 5]
    precision, recall, f1, support = precision_recall_fscore_support(expected, predicted, labels=TOOL_LABELS, zero_division=0)
    metrics = pd.DataFrame({"tool": TOOL_LABELS, "precision": precision, "recall": recall, "f1": f1, "support": support})
    no_tool = expected == "no_tool"
    summary = {"accuracy": accuracy_score(expected, predicted),
               "unnecessary_call_rate": float((predicted[no_tool] != "no_tool").mean()),
               "missed_required_call_rate": float((predicted[~no_tool] == "no_tool").mean()),
               "no_tool_denominator": int(no_tool.sum()), "required_tool_denominator": int((~no_tool).sum())}
    cases = pd.DataFrame({"case_id": np.arange(len(expected)), "expected": expected, "predicted": predicted})
    return cases, metrics, confusion_matrix(expected, predicted, labels=TOOL_LABELS), summary


def pareto_mask(frame: pd.DataFrame) -> np.ndarray:
    """Minimize latency/cost and maximize completion; exact ties do not dominate."""
    values = frame[["p95_latency", "cost_per_success", "completion_rate"]].to_numpy(dtype=float, copy=True)
    eligible = np.isfinite(values).all(axis=1)
    efficient = eligible.copy()
    values[:, 2] *= -1
    for i in np.flatnonzero(eligible):
        efficient[i] = not np.any(eligible & np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1))
    return efficient


def production_tradeoffs(seed=42, trials=10000, p=.5, duration=.4, base=.5, cap=4., cost=.01, deadline=3.) -> pd.DataFrame:
    probability(p)
    if trials < 100 or any(not math.isfinite(x) for x in (duration, base, cap, cost, deadline)):
        raise ValueError("finite parameters and at least 100 trials are required")
    if duration <= 0 or cost < 0 or deadline < 0 or not 0 <= base <= cap:
        raise ValueError("invalid duration, cost, deadline or backoff bounds")
    outcomes = rng_for(seed, 12).random((trials, 5)) >= p
    jitter = rng_for(seed, 120).random((trials, 5))
    rows = []
    for policy in POLICIES:
        for budget in (1, 2, 3, 5):
            elapsed, attempts = np.zeros(trials), np.zeros(trials, dtype=int)
            success, active = np.zeros(trials, dtype=bool), np.ones(trials, dtype=bool)
            for k in range(budget):
                eligible = active & (elapsed + duration <= deadline + 1e-12)
                elapsed[active & ~eligible] = deadline
                active &= eligible
                attempts[eligible] += 1
                elapsed[eligible] += duration
                won = eligible & outcomes[:, k]
                success |= won
                active &= ~won
                if k < budget - 1:
                    delay = {"immediate": 0., "fixed": base, "exponential": min(cap, base * 2**k),
                             "full_jitter": jitter[:, k] * min(cap, base * 2**k)}[policy]
                    elapsed[active] = np.minimum(deadline, elapsed[active] + (delay[active] if isinstance(delay, np.ndarray) else delay))
            total_cost = attempts.sum() * cost
            completed = int(success.sum())
            rows.append({"policy": policy, "max_attempts": budget, "trials": trials,
                         "failure_probability": p, "attempt_duration": duration, "base_delay": base,
                         "max_delay": cap, "cost_per_attempt": cost, "deadline": deadline,
                         "successes": completed, "completion_rate": completed / trials,
                         "mean_latency": elapsed.mean(), "p95_latency": np.quantile(elapsed, .95),
                         "mean_attempts": attempts.mean(), "mean_cost": total_cost / trials,
                         "cost_per_success": total_cost / completed if completed else np.nan})
    frame = pd.DataFrame(rows)
    frame["pareto"] = pareto_mask(frame)
    return frame
