"""Virtual-clock scheduling, routing and policy state; no infrastructure effects."""

from dataclasses import dataclass
import heapq

import networkx as nx
import numpy as np
import pandas as pd

from from_scratch import evaluate_candidate, finite_number


@dataclass(frozen=True)
class Task:
    name: str
    duration: float
    dependencies: tuple = ()
    retries: int = 1
    failure_probability: float = 0.0


def default_tasks():
    return [Task("ingest", 2), Task("schema", 1, ("ingest",)),
            Task("preprocess", 2, ("schema",)), Task("features", 2, ("preprocess",)),
            Task("train_A", 5, ("features",)), Task("train_B", 9, ("features",)),
            Task("train_C", 7, ("features",)),
            Task("evaluate", 2, ("train_A", "train_B", "train_C")),
            Task("gate", 1, ("evaluate",)), Task("register", 1, ("gate",))]


def task_graph(tasks):
    names = [t.name for t in tasks]
    if not names or len(names) != len(set(names)):
        raise ValueError("task identifiers must be unique and nonempty")
    graph = nx.DiGraph()
    for task in tasks:
        finite_number(task.duration, "duration")
        finite_number(task.failure_probability, "failure_probability", upper=1)
        if task.duration <= 0 or not isinstance(task.retries, int) or task.retries < 0:
            raise ValueError("positive durations and nonnegative integer retry budgets required")
        graph.add_node(task.name, duration=task.duration)
        for dependency in task.dependencies:
            if dependency not in names:
                raise ValueError("unknown dependency")
            graph.add_edge(dependency, task.name)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("pipeline must be acyclic")
    return graph


def critical_path(tasks):
    graph = task_graph(tasks)
    lengths, paths = {}, {}
    for name in nx.topological_sort(graph):
        parents = list(graph.predecessors(name))
        previous = max(parents, key=lambda p: lengths[p]) if parents else None
        lengths[name] = graph.nodes[name]["duration"] + (lengths[previous] if previous else 0)
        paths[name] = (paths[previous] if previous else []) + [name]
    last = max(lengths, key=lambda name: lengths[name])
    return {"duration": lengths[last], "path": paths[last],
            "sequential_duration": sum(t.duration for t in tasks)}


def schedule(tasks=None, workers=3, failures=None, gate_pass=True, seed=101):
    """Deterministic event simulation; failed attempts occupy a worker before retry."""
    tasks = default_tasks() if tasks is None else tasks
    graph = task_graph(tasks)
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer from 1 to 16")
    failures = failures or {}
    if any(name not in graph or not isinstance(count, int) or count < 0 for name, count in failures.items()):
        raise ValueError("failure injection requires known tasks and nonnegative counts")
    rng = np.random.default_rng(seed)
    status = {t.name: "pending" for t in tasks}
    attempts = {t.name: 0 for t in tasks}
    by_name = {t.name: t for t in tasks}
    clock, queue, rows, events = 0.0, [], [], []
    while any(value in ("pending", "running") for value in status.values()):
        for name in nx.topological_sort(graph):
            parents = list(graph.predecessors(name))
            if status[name] == "pending" and any(status[p] in ("failed", "skipped", "rejected") for p in parents):
                status[name] = "skipped"
                events.append({"time": clock, "task": name, "status": "skipped"})
        for name in graph:
            if len(queue) >= workers:
                break
            if status[name] != "pending" or not all(status[p] == "completed" for p in graph.predecessors(name)):
                continue
            task = by_name[name]
            attempts[name] += 1
            status[name] = "running"
            failure = attempts[name] <= failures.get(name, 0) or rng.random() < task.failure_probability
            result = "failed" if failure else "rejected" if name == "gate" and not gate_pass else "completed"
            heapq.heappush(queue, (clock + task.duration, name, result))
            rows.append({"task": name, "attempt": attempts[name], "start": clock,
                         "end": clock + task.duration, "result": result})
            events.append({"time": clock, "task": name, "status": "running"})
        if not queue:
            if any(v == "pending" for v in status.values()):
                raise RuntimeError("scheduler has pending tasks without a runnable dependency")
            break
        clock, name, result = heapq.heappop(queue)
        if result == "failed" and attempts[name] <= by_name[name].retries:
            status[name] = "pending"
            event_status = "retry"
        else:
            status[name] = result
            event_status = result
        events.append({"time": clock, "task": name, "status": event_status})
    return {"attempts": pd.DataFrame(rows), "events": events, "statuses": status,
            "makespan": clock, "critical": critical_path(tasks), "graph": graph,
            "assumptions": "virtual durations, identical workers, no communication cost; no actual parallel jobs"}


def promotion(candidate, incumbent_auc=0.88, min_auc=0.85, improvement=0.005,
              max_latency=100.0, max_cost=0.4, max_error=0.02):
    report = evaluate_candidate(candidate, incumbent_auc, min_auc=min_auc,
                                min_improvement=improvement, max_latency_ms=max_latency, max_cost=max_cost)
    report["checks"]["relative_quality"] = candidate["auc"] >= incumbent_auc + improvement
    maximum = finite_number(max_error, "max_error", upper=1)
    if "error_rate" not in candidate:
        raise ValueError("candidate requires error_rate")
    error = finite_number(candidate["error_rate"], "error_rate", upper=1)
    report["checks"]["error_rate"] = error <= maximum
    report["eligible"] = all(report["checks"].values())
    return report


def selection_table(rows, max_latency=2.0, max_cost=0.2, min_auc=0.8):
    table = pd.DataFrame(rows).copy()
    for value in (max_latency, max_cost, min_auc):
        finite_number(value, "selection constraint")
    if not 0 <= min_auc <= 1 or table.empty:
        raise ValueError("quality bound must be in [0, 1] and candidates nonempty")
    table["latency_pass"] = table.latency_ms <= max_latency
    table["cost_pass"] = table.hypothetical_cost <= max_cost
    table["quality_pass"] = table.validation_auc >= min_auc
    table["feasible"] = table[["latency_pass", "cost_pass", "quality_pass"]].all(axis=1)
    values = table[["latency_ms", "hypothetical_cost", "validation_auc"]].to_numpy(copy=True)
    if not np.isfinite(values).all():
        raise ValueError("candidate metrics must be finite")
    if np.any(values[:, :2] < 0) or np.any((values[:, 2] < 0) | (values[:, 2] > 1)):
        raise ValueError("latency/cost must be nonnegative and AUC must be in [0, 1]")
    values[:, 2] *= -1
    table["pareto"] = [not any(np.all(other <= point) and np.any(other < point) for other in values) for point in values]
    table["best"] = False
    feasible = table[table.feasible]
    if not feasible.empty:
        table.loc[feasible.validation_auc.idxmax(), "best"] = True
    return table


STRATEGIES = ("Direct", "Blue-green", "Canary", "A/B", "Shadow")


def deployment(strategy="Canary", fraction=0.1, n=1000, seed=101, max_error=0.08,
               candidate_error=0.12, minimum_exposed=20):
    if strategy not in STRATEGIES:
        raise ValueError("unknown deployment strategy")
    for value in (fraction, max_error, candidate_error):
        finite_number(value, "routing probability", upper=1)
    if not isinstance(n, int) or n < 1:
        raise ValueError("request count must be positive")
    rng = np.random.default_rng(seed)
    # A/B hashes randomized user assignment: repeated users retain their arm.
    user_ids = rng.integers(0, max(2, n // 3), n)
    assignment = rng.random(max(2, n // 3))
    canary = rng.random(n)
    old_errors, new_errors = rng.random(n), rng.random(n)
    latencies = rng.lognormal(np.log(25), 0.2, n)
    rows, candidate_seen, candidate_failed, rolled_back = [], 0, 0, False
    for i in range(n):
        intended = strategy in ("Direct", "Blue-green") or (
            strategy == "A/B" and assignment[user_ids[i]] < fraction) or (
            strategy == "Canary" and canary[i] < fraction)
        serving = "candidate" if intended and not rolled_back else "incumbent"
        mirrored = strategy == "Shadow" and not rolled_back
        candidate_called = serving == "candidate" or mirrored
        if candidate_called:
            candidate_seen += 1
            candidate_failed += int(new_errors[i] < candidate_error)
        user_error = new_errors[i] < candidate_error if serving == "candidate" else old_errors[i] < 0.02
        rows.append({"request": i, "user": int(user_ids[i]), "serving": serving,
                     "mirrored": mirrored, "user_error": bool(user_error),
                     "candidate_called": candidate_called,
                     "simulated_latency_ms": float(latencies[i] * (1.4 if serving == "candidate" else 1.0)),
                     "rollback_already_active": rolled_back})
        if candidate_seen >= minimum_exposed and candidate_failed / candidate_seen > max_error:
            rolled_back = True
    return {"rows": pd.DataFrame(rows), "rolled_back": rolled_back,
            "candidate_requests": candidate_seen, "candidate_errors": candidate_failed,
            "label": "synthetic requests, errors and latencies; no network service"}


LIFECYCLE = ("Ingest", "Validate data", "Preprocess", "Train", "Track", "Evaluate",
             "Quality gate", "Register", "Deploy (simulated)", "Monitor", "Feedback")


def lifecycle_events(passed=True):
    events = []
    status = {name: "pending" for name in LIFECYCLE}
    for i, name in enumerate(LIFECYCLE):
        if not passed and i > 6:
            status[name] = "skipped"
            continue
        for phase in ("running", "completed"):
            status[name] = "failed" if not passed and i == 6 and phase == "completed" else phase
            if not passed and i == 6 and phase == "completed":
                for blocked in LIFECYCLE[7:]:
                    status[blocked] = "skipped"
            note = ("Model artifact created" if i == 3 else "Measured validation evidence available" if i == 5 else
                    f"Illustrative gate minimum AUC {'0.80' if passed else '1.00'}; branch outcome is simulated" if i == 6 else
                    "Alias and serving version remain distinct" if i == 8 else
                    "Alert → investigate; retraining requires a separate decision" if i >= 9 else name)
            events.append({"stage": name, "status": status.copy(), "note": note,
                           "artifact_exists": i >= 3, "metrics_visible": i >= 5})
    return events


def automation_events(trigger="Monitoring alert", approved=False):
    routes = {"Code change": ["CI: functional checks", "Build eligible pipeline", "Delivery: await approval"],
              "New data": ["Data validation", "CT: train candidate", "Evaluate + quality gates", "Delivery: await approval"],
              "Schedule": ["CT: train candidate", "Evaluate + quality gates", "Delivery: await approval"],
              "Monitoring alert": ["CM: alert", "Investigate", "Validate data", "Decision: propose CT, not release"],
              "Manual approval": ["Verify eligible version", "Record approval", "Controlled release", "CM: observe"]}
    if trigger not in routes:
        raise ValueError("unknown trigger")
    result = routes[trigger].copy()
    if approved and trigger in ("New data", "Schedule", "Code change"):
        result += ["Approval recorded", "CD: release eligible version", "CM: observe"]
    return result


DEPENDENCIES = {"Code": ["Application"], "Configuration": ["Application"], "Dependencies": ["Application"],
                "Infrastructure": ["Application"], "Training data": ["Feature transforms"],
                "Feature transforms": ["Model artifact"], "Model artifact": ["Registry", "Evaluation"],
                "Evaluation": ["Release review"], "Registry": ["Release review"],
                "Foundation model": ["End-to-end eval"], "Prompt": ["End-to-end eval"],
                "Embedding model": ["Re-embed documents"], "Knowledge snapshot": ["Re-embed documents"],
                "Re-embed documents": ["Vector index"], "Vector index": ["Retrieval eval"],
                "Retrieval config": ["Retrieval eval"], "Retrieval eval": ["End-to-end eval"],
                "Tools / agent policy": ["Safety / grounding eval"], "Safety / grounding eval": ["End-to-end eval"],
                "End-to-end eval": ["Release review"], "Release review": ["Application"],
                "Application": ["Statistical monitoring", "Token / cost monitoring"]}


def dependency_graph():
    return nx.DiGraph((source, target) for source, targets in DEPENDENCIES.items() for target in targets)
