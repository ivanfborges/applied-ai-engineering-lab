"""Synthetic populations, outcome-blind routing, expected accounting and queues."""

from dataclasses import dataclass, replace
import heapq
import math

import numpy as np
import pandas as pd

from example import Costs, finite_nonnegative, probability


CATEGORIES = (
    "Document retrieval", "Document summarization", "Read-only SQL",
    "Customer communication", "Customer refund", "Database modification",
    "Financial transaction", "Infrastructure deletion", "Legal publication",
)
POLICIES = ("autonomous", "full_review", "selective", "guarded")
ROUTES = ("auto", "review", "escalate", "blocked")
THRESHOLDS = (0., 5., 10., 25., 50., 100., 250., 500., 1000., 3000.)


@dataclass(frozen=True)
class Population:
    category: np.ndarray
    p: np.ndarray
    estimated_p: np.ndarray
    impact: np.ndarray
    reversible: np.ndarray
    mandatory: np.ndarray
    eligible: np.ndarray
    harmful: np.ndarray
    review_u: np.ndarray

    def __post_init__(self):
        n = len(self.p)
        if n == 0:
            raise ValueError("population must be nonempty")
        for name in self.__dataclass_fields__:
            a = np.asarray(getattr(self, name))
            if a.ndim != 1 or a.size != n:
                raise ValueError("population arrays must be aligned vectors")
            if name in {"reversible", "mandatory", "eligible", "harmful"}:
                if a.dtype != np.bool_:
                    raise ValueError(f"{name} must be boolean")
            else:
                if a.dtype.kind not in "fiu" or not np.isfinite(a).all() or (a < 0).any():
                    raise ValueError(f"invalid {name}")
                if name in {"p", "estimated_p", "review_u"} and (a > 1).any():
                    raise ValueError(f"{name} must be in [0,1]")
                if name == "category" and (a.dtype.kind not in "iu" or (a >= len(CATEGORIES)).any()):
                    raise ValueError("unknown category")
            owned = a.copy()
            owned.flags.writeable = False
            object.__setattr__(self, name, owned)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({"action_id": [f"act-{i:05d}" for i in range(len(self.p))],
                             "category": [CATEGORIES[i] for i in self.category],
                             **{name: getattr(self, name) for name in self.__dataclass_fields__
                                if name != "category"},
                             "estimated_risk": self.estimated_p * self.impact,
                             "true_expected_loss": self.p * self.impact})


def population(n=10_000, seed=42, *, bias=0., noise=.04, impact_scale=1.,
               p_scale=1.) -> Population:
    if type(n) is not int or not 1 <= n <= 200_000 or type(seed) is not int or seed < 0:
        raise ValueError("n must be in [1,200000]; seed must be a nonnegative integer")
    if not math.isfinite(bias):
        raise ValueError("bias must be finite")
    for name, value in (("noise", noise), ("impact_scale", impact_scale), ("p_scale", p_scale)):
        finite_nonnegative(value, name)
    rng = np.random.default_rng(seed)
    category = rng.integers(0, len(CATEGORIES), n)
    base_p = np.array([.015, .08, .025, .09, .06, .10, .04, .035, .10])
    p = np.clip(base_p[category] * rng.uniform(.3, 1.7, n) * p_scale, 0, 1)
    impact = np.array([10., 100., 200., 500., 1000., 5000., 10_000., 30_000., 15_000.])[category]
    impact = impact * rng.uniform(.5, 1.5, n) * impact_scale
    estimated = np.clip(p + bias + rng.normal(0, noise, n), 0, 1)
    return Population(category, p, estimated, impact, category < 4, category >= 4,
                      rng.random(n) >= .025, rng.random(n) < p, rng.random(n))


def route(estimated_p, impact, mandatory, eligible, t1=25., t2=3000., policy="guarded"):
    """Only observable proposal fields enter routing; no ground truth argument."""
    finite_nonnegative(t1, "t1")
    finite_nonnegative(t2, "t2")
    if t2 < t1 or policy not in POLICIES:
        raise ValueError("require t1 <= t2 and a known policy")
    p, loss, required, permitted = map(np.asarray, (estimated_p, impact, mandatory, eligible))
    if (p.ndim != 1 or p.size == 0 or any(a.shape != p.shape for a in (loss, required, permitted))
            or required.dtype != np.bool_ or permitted.dtype != np.bool_
            or p.dtype.kind not in "fiu" or loss.dtype.kind not in "fiu"
            or not np.isfinite(p).all() or not np.isfinite(loss).all()
            or (p < 0).any() or (p > 1).any() or (loss < 0).any()):
        raise ValueError("invalid routing vectors")
    risk = p * loss
    routes = np.full(p.shape, "auto", dtype="<U8")
    if policy == "full_review":
        routes[:] = "review"
    elif policy != "autonomous":
        routes[risk >= t1] = "review"
        routes[risk >= t2] = "escalate"
        if policy == "guarded":
            routes[required & (routes == "auto")] = "review"
    routes[~permitted] = "blocked"
    return routes


def routed(data, t1=25., t2=3000., policy="guarded"):
    return route(data.estimated_p, data.impact, data.mandatory, data.eligible, t1, t2, policy)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def outcomes(data, routes, costs=Costs()):
    routes = np.asarray(routes)
    if routes.shape != data.p.shape or not np.isin(routes, ROUTES).all():
        raise ValueError("invalid routes")
    review = np.isin(routes, ("review", "escalate"))
    rejects = data.review_u < np.where(data.harmful, costs.detection, costs.false_rejection)
    rejected = review & rejects
    blocked = routes == "blocked"
    executed = ~(rejected | blocked)
    return review, rejected, blocked, executed


def evaluate(data, routes, costs=Costs()):
    routes = np.asarray(routes)
    review, rejected, blocked, executed = outcomes(data, routes, costs)
    auto = routes == "auto"
    harmful = executed & data.harmful
    safe_rejected = rejected & ~data.harmful
    safe_blocked = blocked & ~data.harmful
    residual = data.impact * harmful
    # The oracle p is used only for evaluation, never routing.
    expected_harm = data.p * data.impact * (auto + review * (1-costs.detection))
    expected_opportunity = (1-data.p) * costs.safe_rejection * (blocked + review * costs.false_rejection)
    review_cost = costs.review * review
    loss = residual + review_cost + costs.safe_rejection * (safe_rejected | safe_blocked)
    n = len(data.p)
    baseline_harm = int((data.harmful & data.eligible).sum())
    return {
        "n": n, "autonomous_coverage": float(auto.mean()), "review_rate": float(review.mean()),
        "escalation_rate": float((routes == "escalate").mean()),
        "blocked_rate": float(blocked.mean()), "execution_rate": float(executed.mean()),
        "harmful_executions": int(harmful.sum()),
        "harmful_rate_all": float(harmful.mean()),
        "harmful_rate_executed": ratio(harmful.sum(), executed.sum()),
        "harmful_auto_rate_all": float((auto & data.harmful).mean()),
        "selective_risk": ratio((data.impact * data.harmful * auto).sum(), auto.sum()),
        "expected_selective_risk": ratio((data.p * data.impact * auto).sum(), auto.sum()),
        "safe_rejection_rate_all": float(safe_rejected.mean()),
        "safe_rejection_given_safe": ratio(safe_rejected.sum(), (~data.harmful).sum()),
        "safe_blocked": int(safe_blocked.sum()), "harm_prevented": baseline_harm-int(harmful.sum()),
        "review_workload": int(review.sum()), "review_cost": float(review_cost.sum()),
        "residual_loss": float(residual.sum()), "total_cost": float(loss.sum()),
        "cost_per_action": float(loss.mean()),
        "expected_residual_per_action": float(expected_harm.mean()),
        "expected_cost_per_action": float((expected_harm+expected_opportunity+review_cost).mean()),
        "mandatory_auto_violations": int((auto & data.mandatory).sum()),
    }


def sweep(data, costs=Costs(), thresholds=THRESHOLDS, policy="guarded", t2=3000.):
    return pd.DataFrame([{"threshold": t, **evaluate(data, routed(data, t, t2, policy), costs)}
                         for t in thresholds])


def cost_surface(data, thresholds, sensitivities, costs=Costs(), t2=3000.):
    return np.array([[evaluate(data, routed(data, t, t2), replace(costs, detection=float(s)))
                      ["expected_cost_per_action"] for t in thresholds] for s in sensitivities])


def non_dominated(rows):
    values = np.array([[r["cost_per_action"], r["harmful_rate_all"], r["review_workload"]] for r in rows])
    return [not any(np.all(other <= point) and np.any(other < point) for other in values)
            for point in values]


def calibration(estimated, harmful, bins=10):
    if type(bins) is not int or bins < 1:
        raise ValueError("bins must be a positive integer")
    estimated, harmful = np.asarray(estimated), np.asarray(harmful)
    if (estimated.ndim != 1 or estimated.size == 0 or estimated.shape != harmful.shape
            or harmful.dtype != np.bool_ or not np.isfinite(estimated).all()
            or (estimated < 0).any() or (estimated > 1).any()):
        raise ValueError("invalid calibration vectors")
    indices = np.minimum((estimated * bins).astype(int), bins-1)
    rows = []
    ece = 0.
    for i in range(bins):
        mask = indices == i
        if mask.any():
            predicted, observed = float(estimated[mask].mean()), float(harmful[mask].mean())
            ece += mask.mean() * abs(predicted-observed)
            rows.append({"bin": i, "n": int(mask.sum()), "predicted": predicted, "observed": observed})
    return rows, {"brier": float(np.mean((estimated-harmful)**2)), "ece": float(ece)}


def shift_experiment(n, seed, costs=Costs()):
    calibration_data = population(n, seed+2000)
    validation = population(n, seed+3000)
    test = population(n, seed+4000)
    offset = float((calibration_data.harmful - np.clip(calibration_data.p-.05, 0, 1)).mean())
    scenarios = {
        "specified": lambda d: replace(d, estimated_p=d.p),
        "underestimated": lambda d: replace(d, estimated_p=np.clip(d.p-.05, 0, 1)),
        "overestimated": lambda d: replace(d, estimated_p=np.clip(d.p+.05, 0, 1)),
        "noisy": lambda d: d,
        "corrected_underestimate": lambda d: replace(d, estimated_p=np.clip(d.p-.05+offset, 0, 1)),
    }
    result, diagrams = [], {}
    selected_specified = None
    for name, transform in scenarios.items():
        val, held = transform(validation), transform(test)
        rows = sweep(val, costs)
        threshold = float(rows.loc[rows.cost_per_action.idxmin(), "threshold"])
        if name == "specified":
            selected_specified = threshold
        diagram, metrics = calibration(held.estimated_p, held.harmful)
        diagrams[name] = diagram
        result.append({"scenario": name, "threshold": threshold, **metrics,
                       **evaluate(held, routed(held, threshold), costs)})
    shifted = replace(test, estimated_p=test.p, impact=test.impact*np.where(test.category >= 4, 4., 1.))
    diagram, metrics = calibration(shifted.estimated_p, shifted.harmful)
    diagrams["impact_shift_frozen"] = diagram
    result.append({"scenario": "impact_shift_frozen", "threshold": selected_specified, **metrics,
                   **evaluate(shifted, routed(shifted, selected_specified), costs)})
    return result, diagrams, {"calibration_offset": offset, "calibration_seed": seed+2000,
                              "validation_seed": seed+3000, "test_seed": seed+4000}


@dataclass(frozen=True)
class QueueConfig:
    arrival_rate: float = 28.  # Incoming requests/hour, before review thinning.
    review_fraction: float = .8
    reviewers: int = 3
    mean_service: float = .15  # Hours.
    ttl: float = .75
    horizon: float = 8.
    escalation_fraction: float = .15

    def __post_init__(self):
        for name in ("arrival_rate", "mean_service", "ttl", "horizon"):
            finite_nonnegative(getattr(self, name), name)
            if getattr(self, name) == 0:
                raise ValueError(f"{name} must be positive")
        if type(self.reviewers) is not int or not 1 <= self.reviewers <= 100:
            raise ValueError("reviewers must be in [1,100]")
        probability(self.review_fraction, "review_fraction")
        probability(self.escalation_fraction, "escalation_fraction")
        if self.arrival_rate*self.horizon > 200_000:
            raise ValueError("queue scenario exceeds bounded arrival budget")

    @property
    def rho(self):
        return self.arrival_rate*self.review_fraction*self.mean_service/self.reviewers


def simulate_queue(config=QueueConfig(), seed=42):
    """FCFS shared pool, Poisson arrivals, exponential service, expiry in queue/service.

    Escalation is a labeled subset using the same pool and service distribution.
    A deadline takes priority over completion/arrival at equal event times.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    jobs, events, pending, active = [], [], [], {}
    now = 0.
    while True:
        now += rng.exponential(1/config.arrival_rate)
        if now > config.horizon:
            break
        if rng.random() >= config.review_fraction:
            continue
        i = len(jobs)
        job = {"id": i, "arrival": now, "deadline": now+config.ttl,
               "service": float(rng.exponential(config.mean_service)),
               "escalated": bool(rng.random() < config.escalation_fraction),
               "start": None, "finish": None, "status": "not_arrived", "reviewer": None}
        jobs.append(job)
        heapq.heappush(events, (now, 2, i))
        heapq.heappush(events, (job["deadline"], 0, i))
    snapshots = []

    def snapshot(t):
        completed = [j for j in jobs if j["status"] == "completed"]
        started = [j for j in jobs if j["start"] is not None and j["arrival"] <= t]
        snapshots.append({"time": float(t), "queue": sum(j["status"] == "pending" for j in jobs),
                          "busy": len(active), "completed": len(completed),
                          "expired": sum(j["status"] == "expired" for j in jobs),
                          "mean_wait_started": float(np.mean([j["start"]-j["arrival"] for j in started])) if started else 0.,
                          "completed_latency": float(np.mean([j["finish"]-j["arrival"] for j in completed])) if completed else None,
                          "waiting_ids": [j["id"] for j in jobs if j["status"] == "pending"],
                          "active_ids": [active.get(worker) for worker in range(config.reviewers)]})

    snapshot(0.)
    while events:
        t, kind, i = heapq.heappop(events)
        if t > config.horizon:
            break
        j = jobs[i]
        if kind == 2:
            j["status"] = "pending"
            pending.append(i)
        elif kind == 0 and j["status"] in {"pending", "active"}:
            if j["status"] == "active":
                active.pop(j["reviewer"])
            j["status"], j["finish"] = "expired", t
        elif kind == 1 and j["status"] == "active":
            active.pop(j["reviewer"])
            j["status"], j["finish"] = "completed", t
        while pending and len(active) < config.reviewers:
            index = pending.pop(0)
            candidate = jobs[index]
            if candidate["status"] != "pending":
                continue
            worker = next(k for k in range(config.reviewers) if k not in active)
            candidate.update(start=t, status="active", reviewer=worker)
            active[worker] = index
            heapq.heappush(events, (t+candidate["service"], 1, index))
        snapshot(t)
    snapshot(config.horizon)
    frame = pd.DataFrame(jobs)
    done = [j for j in jobs if j["status"] == "completed"]
    busy_time = sum(max(0., min(j["finish"] if j["finish"] is not None else config.horizon,
                                config.horizon)-j["start"])
                    for j in jobs if j["start"] is not None)
    summary = {"rho": config.rho, "review_arrivals": len(jobs), "completed": len(done),
               "expired": sum(j["status"] == "expired" for j in jobs),
               "backlog": sum(j["status"] in {"pending", "active"} for j in jobs),
               "escalated": sum(j["escalated"] for j in jobs),
               "busy_fraction": busy_time/(config.horizon*config.reviewers),
               "mean_completed_latency": float(np.mean([j["finish"]-j["arrival"] for j in done])) if done else None}
    return frame, snapshots, summary
