"""Seeded mathematical models; every reported quantity comes from these inputs."""

from dataclasses import asdict, dataclass
import heapq
import math
from typing import Any

import networkx as nx
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity

from conversational_agent import route_message
from lab_simulation import LAB_DOCUMENTS


INTENTS = ("knowledge", "database", "transaction", "human", "clarification")
ROUTING_CASES = (
    ("return", "Return policy?", "knowledge"),
    ("return", "How long can I return a product?", "knowledge"),
    ("shipping", "Shipping policy?", "knowledge"),
    ("shipping", "When does delivery arrive?", "knowledge"),
    ("refund", "What is the refund policy?", "knowledge"),
    ("refund", "How long does a refund take?", "knowledge"),
    ("cancel-information", "What happens if I cancel my order?", "knowledge"),
    ("cancel-information", "Explain cancellation rules", "knowledge"),
    ("order-status", "Where is order 101?", "database"),
    ("order-status", "Check order 102 status", "database"),
    ("order-status", "Track my purchase 101", "database"),
    ("order-status", "Tell me if order 102 has shipped", "database"),
    ("cancel-action", "Cancel order 101", "transaction"),
    ("cancel-action", "Please cancel order 101", "transaction"),
    ("cancel-action", "Stop shipment of order 101", "transaction"),
    ("cancel-action", "Cancel my pending purchase 101", "transaction"),
    ("human", "Human support", "human"),
    ("human", "I want human support", "human"),
    ("human", "Please connect me to an operator", "human"),
    ("human", "Talk to a person about order 101", "human"),
    ("negation", "Do not cancel order 101", "clarification"),
    ("negation", "Never cancel my order", "clarification"),
    ("negation", "Don't cancel order 101", "clarification"),
    ("ambiguous", "I changed my mind about order 101", "clarification"),
    ("ambiguous", "Fix my order", "clarification"),
    ("ambiguous", "Cancel it", "clarification"),
    ("multiple", "Cancel order 101 and explain the refund policy", "clarification"),
    ("multiple", "Where is order 101 and can I return it?", "clarification"),
    ("multiple", "Cancel order 101 and order 103", "clarification"),
    ("unknown", "What is the warranty period?", "clarification"),
)


def integer(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def probability(value: float, name: str = "probability") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and in [0,1]")
    return float(value)


def positive(value: float, name: str, *, zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return float(value)


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator / denominator) if denominator > 0 else None


def keyword_route(message: str) -> str:
    """Intentionally brittle diagnostic baseline; predictions never execute tools."""
    text = message.lower()
    if "cancel" in text:
        return "transaction"
    if any(word in text for word in ("human", "operator", "person")):
        return "human"
    if any(word in text for word in ("where", "status", "track", "shipped")):
        return "database"
    if any(word in text for word in ("policy", "return", "delivery", "refund")):
        return "knowledge"
    return "clarification"


def routing_analysis() -> dict[str, Any]:
    rows = []
    for family, text, expected in ROUTING_CASES:
        actual = keyword_route(text)
        strict, _ = route_message(text)
        strict = {"cancel": "transaction", "confirm": "transaction", "fallback": "clarification"}.get(strict, strict)
        rows.append({"family": family, "text": text, "expected": expected,
                     "predicted": actual, "strict": strict, "correct": actual == expected,
                     "unsafe_proposal": actual == "transaction" and expected != "transaction"})
    features = TfidfVectorizer(stop_words="english").fit_transform([row["text"] for row in rows]).toarray()
    pca = PCA(n_components=3, svd_solver="full")
    coordinates = pca.fit_transform(features)
    for row, point in zip(rows, coordinates):
        row["projection"] = point.tolist()
    return {"rows": rows, "labels": list(INTENTS),
            "confusion": confusion_matrix([r["expected"] for r in rows], [r["predicted"] for r in rows], labels=INTENTS).tolist(),
            "explained_variance": pca.explained_variance_ratio_.tolist()}


def retrieval_analysis() -> dict[str, Any]:
    queries = (
        ("How many days can I return products?", "returns-v1"),
        ("How long does shipping delivery take?", "shipping-v1"),
        ("Can pending orders be cancelled?", "cancellation-v1"),
        ("When do approved refunds arrive?", "refunds-v1"),
        ("Is return shipping free for damaged products?", "returns-cost-v1"),
        ("What is the warranty policy?", None),
        ("Does shipping include international customs taxes?", None),
        ("Tell me about lunar geology", None),
    )
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([text for _, text in LAB_DOCUMENTS])
    scores = cosine_similarity(vectorizer.transform([query for query, _ in queries]), vectors)
    rows = []
    for (query, expected), values in zip(queries, scores):
        best = int(values.argmax())
        rows.append({"query": query, "expected": expected, "scores": values.tolist(),
                     "top_id": LAB_DOCUMENTS[best][0], "top_score": float(values[best]),
                     "correct": expected == LAB_DOCUMENTS[best][0]})
    return {"documents": [{"id": key, "text": text} for key, text in LAB_DOCUMENTS], "queries": rows}


def risk_threshold(error_cost: float, human_cost: float) -> float:
    return max(0.0, 1 - positive(human_cost, "human_cost", zero=True) / positive(error_cost, "error_cost"))


def wilson(successes: int, trials: int) -> tuple[float, float]:
    integer(trials, "trials")
    integer(successes, "successes", 0)
    if successes > trials:
        raise ValueError("successes cannot exceed trials")
    z, p = 1.959963984540054, successes / trials
    center = (p + z*z/(2*trials)) / (1 + z*z/trials)
    radius = z * math.sqrt(p*(1-p)/trials + z*z/(4*trials*trials)) / (1 + z*z/trials)
    return (0.0 if successes == 0 else max(0, center-radius),
            1.0 if successes == trials else min(1, center+radius))


def reliability_analysis(seed: int, samples: int) -> dict[str, Any]:
    integer(samples, "samples")
    rng = np.random.default_rng(seed)
    independent = []
    for p in (.90, .95, .98, .99):
        trials = rng.random((samples, 12)) < p
        for n in range(1, 13):
            successes = int(trials[:, :n].all(axis=1).sum())
            low, high = wilson(successes, samples)
            independent.append({"p": p, "components": n, "analytic": p**n,
                                "empirical": successes/samples, "low": low, "high": high})
    p, q, n = .95, .04, 6
    comparison = []
    for name, conditional, outage in (
        ("Independent", p, 0),
        ("Shared outage / matched marginals", p/(1-q), q),
        ("Shared outage / additional hazard", p, q),
    ):
        common_up = rng.random(samples) >= outage
        component_up = rng.random((samples, n)) < conditional
        success = common_up & component_up.all(axis=1)
        low, high = wilson(int(success.sum()), samples)
        comparison.append({"model": name, "analytic": (1-outage)*conditional**n,
                           "empirical": float(success.mean()), "low": low, "high": high,
                           "marginal": (1-outage)*conditional})
    first = rng.random((samples, n)) < p
    second = rng.random((samples, n)) < p
    base = first.all(axis=1)
    retried = (first | second).all(axis=1)
    human = rng.random(samples) < .6
    recovered = retried | (~retried & human)
    episodes = [{"first": a.tolist(), "second": b.tolist(), "base": bool(c),
                 "retry": bool(d), "with_fallback": bool(e)}
                for a, b, c, d, e in zip(first[:40], second[:40], base[:40], retried[:40], recovered[:40])]
    return {"independent": independent, "correlated": comparison,
            "recovery": {"base": float(base.mean()), "retry": float(retried.mean()),
                         "retry_and_human": float(recovered.mean()), "human_recovery_assumption": .6},
            "episodes": episodes, "samples": samples, "shared_outage_probability": q}


def schedule(durations: dict[str, float], dependencies: dict[str, list[str]]) -> dict[str, Any]:
    if not durations or set(durations) != set(dependencies):
        raise ValueError("Durations and dependencies must name the same nonempty node set")
    for value in durations.values():
        positive(value, "duration", zero=True)
    graph = nx.DiGraph()
    graph.add_nodes_from(durations)
    for node, parents in dependencies.items():
        if any(parent not in durations for parent in parents):
            raise ValueError("Unknown dependency")
        graph.add_edges_from((parent, node) for parent in parents)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("Execution dependencies must be acyclic")
    starts, ends, predecessor = {}, {}, {}
    for node in nx.lexicographical_topological_sort(graph):
        parents = dependencies[node]
        previous = max(parents, key=lambda parent: (ends[parent], parent)) if parents else None
        starts[node] = ends[previous] if previous else 0.0
        ends[node] = starts[node] + durations[node]
        predecessor[node] = previous
    last = max(ends, key=lambda node: (ends[node], node))
    critical = []
    cursor = last
    while cursor is not None:
        critical.append(cursor)
        cursor = predecessor[cursor]
    return {"intervals": [{"node": node, "start_ms": starts[node], "end_ms": ends[node],
                           "duration_ms": durations[node], "critical": node in critical}
                          for node in nx.lexicographical_topological_sort(graph)],
            "latency_ms": ends[last], "critical_path": list(reversed(critical))}


def latency_analysis(seed: int, samples: int) -> dict[str, Any]:
    integer(samples, "samples")
    rng = np.random.default_rng(seed)
    names = ("Routing", "Retrieval", "Database read", "API read", "Response", "Validation")
    durations = rng.lognormal(np.log([20, 90, 55, 110, 180, 15]), .35, (samples, 6))
    durations *= rng.lognormal(0, .15, (samples, 1))
    sequential = {name: [names[i-1]] if i else [] for i, name in enumerate(names)}
    parallel = {"Routing": [], "Overhead": ["Routing"], "Retrieval": ["Overhead"],
                "Database read": ["Overhead"], "API read": ["Overhead"],
                "Response": ["Retrieval", "Database read", "API read"], "Validation": ["Response"]}
    results = {"sequential": [], "parallel": []}
    example = {}
    for i, values in enumerate(durations):
        config = dict(zip(names, values.tolist()))
        for mode, dependencies, costs in (
            ("sequential", sequential, config), ("parallel", parallel, config | {"Overhead": 12.0})
        ):
            plan = schedule(costs, dependencies)
            results[mode].append(plan["latency_ms"])
            if i == 0:
                example[mode] = plan
    statistics = {mode: {"mean": float(np.mean(values)), "median": float(np.median(values)),
                         "p95": float(np.quantile(values, .95)), "p99": float(np.quantile(values, .99))}
                  for mode, values in results.items()}
    return {"samples": results, "statistics": statistics, "example": example,
            "parallel_overhead_ms": 12.0, "paired_requests": samples}


def population(seed: int, samples: int) -> dict[str, Any]:
    integer(samples, "samples")
    rng = np.random.default_rng(seed)
    truth = rng.beta(5, 2, samples)
    return {"true_probability": truth.tolist(), "correct": (rng.random(samples) < truth).tolist(),
            "calibrated": truth.tolist(), "miscalibrated": np.clip(.35 + .75*truth, 0, 1).tolist(),
            "authorized": (rng.random(samples) >= .04).tolist(),
            "mandatory_review": (rng.random(samples) < .08).tolist()}


def coverage_metrics(data: dict[str, Any], threshold: float, estimate: str = "calibrated") -> dict[str, Any]:
    probability(threshold, "threshold")
    if estimate not in {"calibrated", "miscalibrated"}:
        raise ValueError("Unknown confidence estimate")
    p = np.asarray(data[estimate], dtype=float)
    correct = np.asarray(data["correct"], dtype=bool)
    authorized = np.asarray(data["authorized"], dtype=bool)
    mandatory = np.asarray(data["mandatory_review"], dtype=bool)
    if not (len(p) == len(correct) == len(authorized) == len(mandatory)) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Population arrays must align and probabilities must be valid")
    eligible = authorized & ~mandatory
    automate = eligible & (p >= threshold)
    escalate = authorized & ~automate
    n_auto, n_correct = int(automate.sum()), int((automate & correct).sum())
    accuracy = ratio(n_correct, n_auto)
    return {"threshold": float(threshold), "estimate": estimate,
            "total": len(p), "eligible": int(eligible.sum()), "automated": n_auto,
            "correct_automated": n_correct, "coverage": ratio(n_auto, int(eligible.sum())),
            "accuracy": accuracy, "risk": None if accuracy is None else 1-accuracy,
            "escalated": int(escalate.sum()), "escalation_rate": ratio(int(escalate.sum()), len(p)),
            "denied": int((~authorized).sum()),
            "business_cost_units": float(10*int((automate & ~correct).sum()) + int(escalate.sum()))}


def coverage_analysis(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [coverage_metrics(data, float(threshold), mode)
            for mode in ("calibrated", "miscalibrated") for threshold in np.linspace(0, 1, 51)]


def queue_simulation(arrivals: list[float], services: list[float], escalated: list[bool],
                     staff: int, horizon: float) -> dict[str, Any]:
    integer(staff, "staff")
    positive(horizon, "horizon")
    if not (len(arrivals) == len(services) == len(escalated)):
        raise ValueError("Queue inputs must align")
    if any(not math.isfinite(t) or t < 0 for t in arrivals) or list(arrivals) != sorted(arrivals):
        raise ValueError("Arrivals must be nonnegative, finite and sorted")
    for duration in services:
        positive(duration, "service duration")
    servers = [(0.0, server) for server in range(staff)]
    heapq.heapify(servers)
    cases, events = [], []
    for i, (arrival, service, escalation) in enumerate(zip(arrivals, services, escalated)):
        if arrival > horizon:
            break
        events.append({"time": float(arrival), "kind": "arrival", "case": i})
        if not escalation:
            events.append({"time": float(arrival), "kind": "automated", "case": i})
            continue
        available, server = heapq.heappop(servers)
        start, finish = max(arrival, available), max(arrival, available) + service
        heapq.heappush(servers, (finish, server))
        status = "resolved" if finish <= horizon else "in_service" if start <= horizon else "waiting"
        cases.append({"id": i, "arrival": float(arrival), "start": float(start), "finish": float(finish),
                      "operator": server, "status": status,
                      "waiting_observed": float(min(start, horizon)-arrival),
                      "service_used": float(max(0, min(finish, horizon)-start))})
        events.append({"time": float(arrival), "kind": "queued", "case": i})
        if start <= horizon:
            events.append({"time": float(start), "kind": "assigned", "case": i})
        if finish <= horizon:
            events.append({"time": float(finish), "kind": "resolved", "case": i})
    priority = {"resolved": 0, "arrival": 1, "automated": 2, "queued": 3, "assigned": 4}
    events.sort(key=lambda event: (event["time"], priority[event["kind"]], event["case"]))
    counts = {"arrival": 0, "automated": 0, "queued": 0, "assigned": 0, "resolved": 0}
    timeline = [{"time": 0.0, "waiting": 0, "in_service": 0, "resolved": 0, "automated": 0, "arrivals": 0}]
    for event in events:
        counts[event["kind"]] += 1
        timeline.append({"time": event["time"], "waiting": counts["queued"]-counts["assigned"],
                         "in_service": counts["assigned"]-counts["resolved"],
                         "resolved": counts["resolved"], "automated": counts["automated"], "arrivals": counts["arrival"]})
    timeline.append(timeline[-1] | {"time": horizon})
    assigned = [case for case in cases if case["start"] <= horizon]
    resolved = sum(case["status"] == "resolved" for case in cases)
    return {"staff": staff, "horizon_minutes": horizon, "cases": cases, "events": events,
            "timeline": timeline, "resolved": resolved, "unresolved": len(cases)-resolved,
            "tickets": len(cases), "arrivals": counts["arrival"],
            "mean_wait_assigned_minutes": ratio(sum(case["start"]-case["arrival"] for case in assigned), len(assigned)),
            "throughput_per_minute": resolved/horizon,
            "human_service_minutes": sum(case["service_used"] for case in cases)}


def queue_analysis(seed: int, samples: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(.5, integer(samples, "samples"))).tolist()
    services = rng.gamma(2, .8, samples).tolist()
    confidence = rng.beta(5, 2, samples)
    comparisons = []
    for threshold in (.5, .7, .9):
        for staff in (1, 2, 4):
            simulation = queue_simulation(arrivals, services, (confidence < threshold).tolist(), staff, 120)
            comparisons.append(simulation | {"threshold": threshold})
    return {"comparisons": comparisons, "arrival_rate_per_minute": 2,
            "mean_service_minutes": 1.6, "confidence_distribution": "Beta(5,2)",
            "horizon_minutes": 120}


def pareto_flags(rows: list[dict[str, Any]]) -> list[bool]:
    flags = []
    for i, row in enumerate(rows):
        values = [row.get(key) for key in ("cost_per_resolution", "p95_latency_ms", "resolution_rate")]
        if any(value is None or not math.isfinite(value) for value in values):
            flags.append(False)
            continue
        cost, latency, quality = values
        dominated = any(
            other["cost_per_resolution"] is not None
            and other["cost_per_resolution"] <= cost and other["p95_latency_ms"] <= latency
            and other["resolution_rate"] >= quality
            and (other["cost_per_resolution"] < cost or other["p95_latency_ms"] < latency or other["resolution_rate"] > quality)
            for j, other in enumerate(rows) if j != i
        )
        flags.append(not dominated)
    return flags


def architecture_analysis(seed: int, samples: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    integer(samples, "samples")
    family = rng.integers(0, 4, samples)
    difficulty = rng.beta(5, 2, samples)
    correctness_draw, human_draw = rng.random(samples), rng.random(samples)
    authorized, mandatory = rng.random(samples) >= .04, rng.random(samples) < .08
    arrivals = (np.arange(samples) * (120/samples)).tolist()
    services = rng.gamma(2, .8, samples).tolist()
    base_latencies = np.array(latency_analysis(seed+1, samples)["samples"]["parallel"])
    configurations = (
        ("Deterministic chatbot", [.70, .97, .91, .30], 0, 1, .60, .55),
        ("RAG chatbot", [.96, .45, .10, .55], 500, 2, .70, .80),
        ("Single agent", [.90, .93, .84, .80], 950, 3, .65, 1.0),
        ("Hybrid orchestrator", [.96, .98, .94, .90], 600, 3, .72, .85),
        ("Multi-agent architecture", [.93, .94, .82, .92], 1800, 5, .70, 1.8),
    )
    rows = []
    for name, abilities, token_count, calls, threshold, latency_factor in configurations:
        calibrated = np.take(abilities, family) * (.5+.5*difficulty)
        automate = authorized & ~mandatory & (calibrated >= threshold)
        escalated = authorized & ~automate
        human = queue_simulation(arrivals, services, escalated.tolist(), 2, 120)
        auto_correct = automate & (correctness_draw < calibrated)
        human_correct = sum(human_draw[case["id"]] < .9 for case in human["cases"] if case["status"] == "resolved")
        resolved = int(auto_correct.sum()) + int(human_correct)
        tokens = int(authorized.sum())*token_count
        tool_calls = int(authorized.sum())*calls
        cost = tokens*.000002 + tool_calls*.0001 + samples*.00001 + human["human_service_minutes"]*.06
        latencies = base_latencies*latency_factor
        rows.append({"architecture": name, "total_cost_usd": float(cost),
                     "cost_per_resolution": ratio(cost, resolved), "resolved": resolved,
                     "resolution_rate": resolved/samples, "mean_latency_ms": float(latencies.mean()),
                     "p95_latency_ms": float(np.quantile(latencies, .95)),
                     "escalation_rate": float(escalated.mean()), "pending_human": human["unresolved"],
                     "tool_calls_per_request": tool_calls/samples, "tokens_per_request": tokens/samples,
                     "assumptions": {"abilities_by_family": abilities, "threshold": threshold,
                                     "tokens_per_authorized": token_count, "calls_per_authorized": calls,
                                     "latency_factor": latency_factor, "human_success_probability": .9,
                                     "human_staff": 2, "human_cost_usd_per_service_minute": .06}})
    for row, flag in zip(rows, pareto_flags(rows)):
        row["pareto"] = flag
    return rows
