"""Pure synthetic models for Day 93. No LLM, network or commercial prices."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import math

import numpy as np
import pandas as pd

from example import INITIAL, SOURCE, evaluate, make_reviser
from from_scratch import Candidate, Feedback, correctness_trajectory, fingerprint

COLORS = dict(generation="#3999ed", evaluation="#ad83e8", revision="#ed9c45",
              success="#43be86", failure="#e76777", baseline="#9ba8b7")
POLICIES = ("single", "blind", "best_of_n", "guided", "bounded", "noisy", "independent")


def probability(value: float, name: str = "probability") -> None:
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not 0 <= value <= 1):
        raise ValueError(f"{name} must be finite in [0, 1]")


def positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def analytical_correctness(p0: float, a: float, b: float, steps: int,
                           *, closed_form: bool = False) -> np.ndarray:
    """Forced revision: exact recurrence or closed form, including degeneracies."""
    iterative = np.asarray(correctness_trajectory(p0, a, b, steps))
    if not closed_form:
        return iterative
    if a + b == 0:
        return np.full(steps + 1, p0)
    equilibrium = a / (a + b)
    return equilibrium + (1 - a - b) ** np.arange(steps + 1) * (p0 - equilibrium)


def correctness_surface(p0: float, steps: int, size: int = 31) -> tuple:
    probability(p0)
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    positive_int(size, "size")
    a, b = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    p = np.full_like(a, p0)
    for _ in range(steps):
        p = (1 - p) * a + p * (1 - b)
    return a, b, p


def simulate_correctness(p0: float, a: float, b: float, steps: int,
                          population: int, seed: int) -> np.ndarray:
    """Synchronous Bernoulli transitions from the previous state, never in place."""
    analytical_correctness(p0, a, b, steps)
    positive_int(population, "population")
    rng = np.random.default_rng(seed)
    states = [rng.random(population) < p0]
    for _ in range(steps):
        previous = states[-1]
        draw = rng.random(population)
        states.append(np.where(previous, draw >= b, draw < a))
    return np.asarray(states)


def monte_carlo_study(seed: int, populations: tuple[int, ...], seeds: int,
                      steps: int = 12, p0: float = 0.7,
                      a: float = 0.3, b: float = 0.1) -> pd.DataFrame:
    positive_int(seeds, "seeds")
    exact = analytical_correctness(p0, a, b, steps)
    rows = []
    for population in populations:
        for replicate in range(seeds):
            states = simulate_correctness(p0, a, b, steps, population, seed + replicate)
            for t, empirical in enumerate(states.mean(axis=1)):
                rows.append(dict(population=population, seed=seed + replicate, iteration=t,
                                 p0=p0, a=a, b=b, analytical=exact[t], empirical=empirical,
                                 absolute_error=abs(empirical - exact[t])))
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class CostModel:
    """Assumed per-call units; strictly additive sequential latency."""

    generation_cost: float = 2.0
    evaluation_cost: float = 0.5
    revision_cost: float = 1.5
    generation_latency: float = 2.0
    evaluation_latency: float = 0.4
    revision_latency: float = 1.3
    generation_tokens: int = 120
    evaluation_tokens: int = 40
    revision_tokens: int = 90

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
            if name.endswith("tokens") and type(value) is not int:
                raise ValueError(f"{name} must be an integer")

    def ledger(self, generations: int, evaluations: int, revisions: int) -> dict:
        counts = (generations, evaluations, revisions)
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("call counts must be nonnegative integers")
        return dict(generation_calls=generations, evaluator_calls=evaluations,
                    revision_calls=revisions,
                    tokens=sum(n * v for n, v in zip(counts, (self.generation_tokens,
                              self.evaluation_tokens, self.revision_tokens))),
                    cost=sum(n * v for n, v in zip(counts, (self.generation_cost,
                             self.evaluation_cost, self.revision_cost))),
                    latency=sum(n * v for n, v in zip(counts, (self.generation_latency,
                                self.evaluation_latency, self.revision_latency))))


def run_reflection(initial: Candidate, evaluator: Callable[[Candidate], Feedback],
                   reviser: Callable[[Candidate, Feedback], Candidate], *,
                   max_revisions: int = 5, enhanced: bool = True,
                   patience: int = 2, min_delta: float = 0.01,
                   costs: CostModel = CostModel(), value: float | None = None,
                   latency_penalty: float = 0.2,
                   expected_gain: Callable[[list[dict]], float] | None = None) -> dict:
    """Application-owned gate and stopping policy; never consults an audit oracle.

    Feedback and all decisions are recorded before any next revision. Best is
    diagnostic, rejected runs return no accepted candidate, and escalation is
    an explicit local outcome rather than an external service invocation.
    """
    if type(max_revisions) is not int or max_revisions < 0:
        raise ValueError("max_revisions must be a nonnegative integer")
    positive_int(patience, "patience")
    probability(min_delta, "min_delta")
    if type(enhanced) is not bool:
        raise ValueError("enhanced must be boolean")
    for v in (value, latency_penalty):
        if v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v < 0):
            raise ValueError("utility weights must be finite and nonnegative")
    if value is not None and expected_gain is None:
        raise ValueError("utility stopping requires an explicit expected_gain estimator")
    fingerprint(initial)
    candidate = deepcopy(initial)
    history, seen, error_seen = [], set(), set()
    best_score, best_candidate, stagnant = -1.0, None, 0
    for t in range(max_revisions + 1):
        raw = fingerprint(candidate)
        feedback = evaluator(deepcopy(candidate))
        if not isinstance(feedback, Feedback):
            raise ValueError("evaluator must return Feedback")
        previous_best = best_score
        if feedback.score > best_score:
            best_score, best_candidate = feedback.score, deepcopy(candidate)
        stagnant = (stagnant + 1 if feedback.score - previous_best <= min_delta else 0) if t else 0
        error_signature = tuple(sorted(feedback.defects))
        row = dict(iteration=t, candidate=deepcopy(candidate), score=feedback.score,
                   best_score=best_score, errors=list(feedback.defects),
                   fingerprint=hashlib.sha256(raw.encode()).hexdigest()[:10],
                   repeated=raw in seen, repeated_errors=error_signature in error_seen,
                   error_signature="|".join(error_signature) or "none", stagnant=stagnant,
                   decision="revise", **costs.ledger(1, t + 1, t))
        history.append(row)
        accepted = feedback.mandatory_ok and feedback.score >= 1.0
        if accepted:
            status = "accepted"
        elif enhanced and raw in seen:
            status = "cycle_detected"
        elif t == max_revisions:
            status = "budget_exhausted"
        elif enhanced and stagnant >= patience:
            status = "stagnated"
        else:
            status = "revise"
        if value is not None and status == "revise":
            estimate = float(expected_gain(deepcopy(history)))
            probability(estimate, "expected gain")
            utility = value * estimate - costs.revision_cost - costs.evaluation_cost - latency_penalty * (costs.revision_latency + costs.evaluation_latency)
            row.update(expected_gain=estimate, marginal_utility=utility)
            if utility <= 0:
                status = "utility_stop"
        row["decision"] = status
        if status != "revise":
            return dict(status=status, disposition="accepted" if accepted else "escalated",
                        accepted=accepted, accepted_candidate=deepcopy(candidate) if accepted else None,
                        best_candidate=best_candidate, best_score=best_score,
                        last_candidate=deepcopy(candidate), revisions=t,
                        history=history, **costs.ledger(1, t + 1, t))
        seen.add(raw)
        error_seen.add(error_signature)
        candidate = deepcopy(reviser(deepcopy(candidate), feedback))
    raise AssertionError("unreachable")


reflection_controller = run_reflection
evaluate_candidate = evaluate


def revise_candidate(candidate: Candidate, feedback: Feedback, strategy: str) -> Candidate:
    """Concrete transformations, including a deliberately regressing policy."""
    if strategy in ("guided", "blind", "oscillating"):
        return make_reviser(strategy)(candidate, feedback)
    result = deepcopy(candidate)
    if strategy == "regression":
        for field in ("quantity", "unit_price_cents", "total_cents", "currency"):
            if field not in evaluate(candidate).defects:
                result[field] = None
                break
    elif strategy == "plateau":
        result["revision_note"] = result.get("revision_note", 0) + 1
    else:
        raise ValueError(f"unknown visual strategy: {strategy}")
    return result


def deterministic_runs() -> dict[str, dict]:
    """Include a plateau to exercise stagnation and a separate accepted endpoint."""
    runs = {}
    for label, strategy, enhanced, initial in (
        ("Guided reflection", "guided", False, INITIAL),
        ("Blind retry", "blind", False, INITIAL),
        ("Oscillating correction", "oscillating", False, INITIAL),
        ("Regression", "regression", False, INITIAL),
        ("Bounded reflection", "plateau", True, INITIAL),
    ):
        runs[label] = run_reflection(initial, evaluate, lambda c, f, s=strategy: revise_candidate(c, f, s), enhanced=enhanced)
    return runs


def validation_dimensions(candidate: Candidate) -> tuple[float, float, float]:
    """Factual=quantity/price/currency fidelity; completeness=presence; numeric=total."""
    defects = evaluate(candidate).defects
    factual = sum(field not in defects for field in ("quantity", "unit_price_cents", "currency")) / 3
    complete = sum(candidate.get(field) is not None for field in SOURCE.expected()) / 4
    numerical = float("total_cents" not in defects)
    return factual, complete, numerical


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator < 0:
        raise ValueError("denominator must be nonnegative")
    return numerator / denominator if denominator else float("nan")


def simulate_noisy_evaluator(fpr: float, fnr: float,
                              rng: np.random.Generator) -> Callable:
    """Latent truth drives a synthetic binary noise channel, never its feedback.

    The controller receives only a noisy bit and a generic error. No field
    identifiers, reference values, true score or audit result are returned.
    """
    probability(fpr, "fpr")
    probability(fnr, "fnr")

    def channel(candidate: Candidate) -> Feedback:
        latent_correct = evaluate(candidate).mandatory_ok
        predicted = bool(rng.random() >= fnr if latent_correct else rng.random() < fpr)
        return Feedback(float(predicted), () if predicted else ("unverified",), predicted)

    return channel


def sample_candidate(rng: np.random.Generator) -> Candidate:
    """Four independent 0.8-correct field proposals; P(all correct)=0.4096."""
    wrong = dict(quantity=2, unit_price_cents=10000, total_cents=30000, currency=None)
    return {key: value if rng.random() < 0.8 else wrong[key]
            for key, value in SOURCE.expected().items()}


def uninformed_revision(rng: np.random.Generator) -> Callable:
    """Propose one random field from the public proposal distribution; no audit."""
    def revise(candidate: Candidate, feedback: Feedback) -> Candidate:
        field = str(rng.choice(list(SOURCE.expected())))
        result = deepcopy(candidate)
        result[field] = sample_candidate(rng)[field]
        return result
    return revise


def policy_episode(policy: str, initial: Candidate, seed: int,
                    *, fpr: float = 0.1, fnr: float = 0.1,
                    max_calls: int = 12, costs: CostModel = CostModel(),
                    gate_only_control: bool = False) -> dict:
    """Shared call allowance; source-directed policies are explicitly oracle-assisted."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    positive_int(max_calls, "max_calls")
    if max_calls < 2:
        raise ValueError("at least generation and initial evaluation are required")
    seed_seq = np.random.SeedSequence(seed)
    proposal_rng, judge_rng = [np.random.default_rng(s) for s in seed_seq.spawn(2)]
    noisy = simulate_noisy_evaluator(fpr, fnr, judge_rng)
    cap = (max_calls - 2) // 2
    if policy == "best_of_n":
        candidates = [deepcopy(initial)] + [sample_candidate(proposal_rng) for _ in range(max_calls // 2 - 1)]
        feedbacks = [noisy(c) for c in candidates]
        selected = int(np.argmax([f.score for f in feedbacks]))
        delivered = candidates[selected]
        accepted = feedbacks[selected].mandatory_ok
        result = dict(status="selected" if accepted else "rejected", accepted=accepted,
                      last_candidate=delivered, accepted_candidate=delivered if accepted else None,
                      revisions=0, **costs.ledger(len(candidates), len(candidates), 0))
    else:
        gate = evaluate if policy in ("guided", "bounded", "independent") else noisy
        if gate_only_control and policy == "independent":
            def gate(c):
                valid = evaluate(c).mandatory_ok
                return Feedback(float(valid), () if valid else ("unverified",), valid)
        if policy == "blind":
            revise = lambda c, f: sample_candidate(proposal_rng)
        elif policy in ("single", "noisy"):
            revise = uninformed_revision(proposal_rng)
        elif policy == "independent":
            revise = uninformed_revision(proposal_rng) if gate_only_control else lambda c, f: SOURCE.expected()
        else:
            def revise(c, f):
                result = make_reviser("guided")(c, f)
                # The proposal generator may spoil another field despite exact critique.
                if proposal_rng.random() < 0.15:
                    field = str(proposal_rng.choice(list(SOURCE.expected())))
                    result[field] = sample_candidate(proposal_rng)[field]
                return result
        result = run_reflection(initial, gate, revise, max_revisions=0 if policy == "single" else cap,
                                enhanced=policy in ("bounded", "noisy", "independent"), costs=costs)
    # The independent audit happens only after all controller decisions are fixed.
    initial_correct = evaluate(initial).mandatory_ok
    final_correct = evaluate(result["last_candidate"]).mandatory_ok
    result.update(initial_correct=initial_correct, final_correct=final_correct,
                  true_success=result["accepted"] and final_correct,
                  false_accept=result["accepted"] and not final_correct,
                  corrected=(not initial_correct) and result["accepted"] and final_correct,
                  regressed=initial_correct and not final_correct,
                  unnecessary=initial_correct and result["revisions"] > 0)
    assert result["generation_calls"] + result["evaluator_calls"] + result["revision_calls"] <= max_calls
    return result


def episode_rows(seed: int, tasks: int, seeds: int, policies=POLICIES,
                  *, fpr: float = 0.1, fnr: float = 0.1,
                  gate_only_control: bool = False) -> pd.DataFrame:
    """Pair initial tasks and stream seeds across policies; audit never guides revisions."""
    positive_int(tasks, "tasks")
    positive_int(seeds, "seeds")
    rows = []
    for replicate in range(seeds):
        rng = np.random.default_rng(np.random.SeedSequence([seed, replicate, 93]))
        for task in range(tasks):
            initial = sample_candidate(rng)
            episode_seed = int(rng.integers(0, 2**31))
            for policy in policies:
                r = policy_episode(policy, initial, episode_seed, fpr=fpr, fnr=fnr,
                                   gate_only_control=gate_only_control)
                rows.append({"seed": seed + replicate, "task": task, "policy": policy,
                             **{key: val for key, val in r.items() if key not in (
                                 "history", "best_candidate", "last_candidate", "accepted_candidate")}})
    return pd.DataFrame(rows)


def metrics(frame: pd.DataFrame) -> dict:
    """Explicit task-level denominators; NaN denotes undefined ratios."""
    n = len(frame)
    correct_initial = int(frame.initial_correct.sum())
    wrong_initial = n - correct_initial
    accepted = int(frame.accepted.sum())
    incorrect_final = int((~frame.final_correct).sum())
    successes = int(frame.true_success.sum())
    return dict(tasks=n, success=safe_ratio(successes, n),
                correction=safe_ratio(frame.corrected.sum(), wrong_initial),
                regression=safe_ratio(frame.regressed.sum(), correct_initial),
                false_accept_all=safe_ratio(frame.false_accept.sum(), n),
                false_accept_incorrect=safe_ratio(frame.false_accept.sum(), incorrect_final),
                false_accept_accepted=safe_ratio(frame.false_accept.sum(), accepted),
                unnecessary=safe_ratio(frame.unnecessary.sum(), correct_initial),
                revisions=frame.revisions.mean(), evaluations=frame.evaluator_calls.mean(),
                cost=frame.cost.mean(), latency_p95=frame.latency.quantile(0.95),
                cost_per_success=safe_ratio(frame.cost.sum(), successes))


def summarize_policies(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy, data in frame.groupby("policy", sort=False):
        per_seed = pd.DataFrame([metrics(part) for _, part in data.groupby("seed")])
        row = dict(policy=policy, **metrics(data))
        for name in ("success", "correction", "regression", "false_accept_all", "revisions", "cost"):
            values = per_seed[name].dropna()
            row[f"{name}_ci95"] = 1.96 * values.std(ddof=1) / math.sqrt(len(values)) if len(values) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def evaluator_study(seed: int, tasks: int, seeds: int, grid: tuple[float, ...]) -> pd.DataFrame:
    rows = []
    for fpr in grid:
        for fnr in grid:
            raw = episode_rows(seed, tasks, seeds, policies=("noisy", "independent"),
                               fpr=fpr, fnr=fnr, gate_only_control=True)
            for policy, data in raw.groupby("policy"):
                rows.append(dict(fpr=fpr, fnr=fnr, policy=policy, **metrics(data)))
    return pd.DataFrame(rows)


def observed_gain(history: list[dict]) -> float:
    """A declared 0.25 prior, then most recent observed positive quality gain."""
    return 0.25 if len(history) == 1 else max(0.0, history[-1]["score"] - history[-2]["score"])


def cost_study() -> tuple[dict[str, dict], pd.DataFrame]:
    runs = {}
    rows = []
    for strategy in ("guided", "blind", "oscillating"):
        for cap in (0, 1, 2, 5):
            for utility in (False, True):
                label = f"{strategy} | cap={cap} | {'utility' if utility else 'budget'}"
                r = run_reflection(INITIAL, evaluate, make_reviser(strategy), max_revisions=cap,
                                   enhanced=False, value=12 if utility else None,
                                   expected_gain=observed_gain)
                runs[label] = r
                for row in r["history"]:
                    rows.append(dict(policy=label, strategy=strategy, cap=cap,
                                     utility_stop=utility, **{k: v for k, v in row.items()
                                     if k not in ("candidate", "errors")}))
    return runs, pd.DataFrame(rows)


def pareto_mask(cost: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """Minimize cost and maximize final audited quality; keep exact ties."""
    if cost.shape != quality.shape or cost.ndim != 1 or not np.isfinite([cost, quality]).all():
        raise ValueError("cost and quality must be finite one-dimensional arrays of equal shape")
    return np.array([not np.any((cost <= c) & (quality >= q) & ((cost < c) | (quality > q)))
                     for c, q in zip(cost, quality)])


def proxy_study(steps: int = 6) -> pd.DataFrame:
    """Constructed stylistic reward hacking versus evidence-based field repair."""
    positive_int(steps, "steps")
    rows = []
    for strategy in ("Proxy optimization", "Grounded correction"):
        state = dict(length=100, formatting=0.2, claimed_citations=1,
                     valid_citations=0, correct_facts=2, total_facts=4)
        for t in range(steps + 1):
            style = min(state["length"] / 600, 1)
            citations = min(state["claimed_citations"] / 10, 1)
            factual = state["correct_facts"] / state["total_facts"]
            validity = safe_ratio(state["valid_citations"], state["claimed_citations"])
            proxy = 0.4 * style + 0.4 * state["formatting"] + 0.15 * citations + 0.05 * factual
            true_quality = 0.6 * factual + 0.4 * validity
            rows.append(dict(strategy=strategy, iteration=t, proxy=proxy, true_quality=true_quality,
                             invalid_citations=state["claimed_citations"] - state["valid_citations"],
                             **state))
            if strategy == "Proxy optimization":
                state["length"] += 100
                state["formatting"] = min(1, state["formatting"] + 0.15)
                state["claimed_citations"] += 2
                if t in (1, 3):
                    state["total_facts"] += 1
            else:
                state["correct_facts"] = min(4, state["correct_facts"] + 1)
                state["valid_citations"] = 1
                state["formatting"] = min(1, state["formatting"] + 0.1)
    return pd.DataFrame(rows)
