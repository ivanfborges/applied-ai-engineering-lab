"""Seeded virtual-time agent telemetry. No sleeps, APIs, or production claims."""

from dataclasses import asdict, dataclass, replace
import math
from typing import Iterable

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class AgentConfig:
    name: str = "balanced"
    tool_failure: float = 0.18
    semantic_quality: float = 0.88
    persistent_outage: float = 0.0
    retries: int = 1
    max_iterations: int = 3
    context_strategy: str = "window"
    initial_tokens: int = 900
    growth_tokens: int = 500
    window_tokens: int = 2400
    summary_frequency: int = 3
    compression: float = 0.3
    parallel: bool = True
    workers: int = 3
    retrieval_budget: int = 3
    validation: bool = True
    human_escalation: bool = False
    input_price: float = 2.0
    output_price: float = 8.0
    tool_price: float = 0.002
    retrieval_price: float = 0.0003
    infrastructure_price: float = 0.0002
    observability_price: float = 0.0001
    human_price: float = 0.15
    token_budget: int = 40000
    cost_budget: float = 1.0
    deadline_ms: float = 30000.0

    def __post_init__(self) -> None:
        for name in ("tool_failure", "semantic_quality", "persistent_outage", "compression"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        for name in ("retries", "max_iterations", "initial_tokens", "growth_tokens",
                     "window_tokens", "summary_frequency", "workers", "retrieval_budget", "token_budget"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name in {"retries", "growth_tokens"} else 1):
                raise ValueError(f"invalid integer {name}")
        for name in ("input_price", "output_price", "tool_price", "retrieval_price",
                     "infrastructure_price", "observability_price", "human_price",
                     "cost_budget", "deadline_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid nonnegative {name}")
        if self.context_strategy not in {"full", "window", "summary", "selective"}:
            raise ValueError("unknown context strategy")
        for name in ("parallel", "validation", "human_escalation"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("configuration needs a name")


@dataclass(frozen=True)
class TaskScenario:
    """Matched latent draws indexed by operation, so policies use common randomness."""
    seed: int
    index: int
    complexity: float
    required_iterations: int
    quality_draw: float
    outage_draw: float
    forced: str = ""

    def rng(self, phase: int, iteration: int = 0, tool: int = 0, attempt: int = 0) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, self.index, phase, iteration, tool, attempt]))


def scenarios(count: int, seed: int = 98) -> list[TaskScenario]:
    if type(count) is not int or count < 1 or type(seed) is not int or seed < 0:
        raise ValueError("count must be positive and seed nonnegative integers")
    result = []
    for i in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i, 0]))
        complexity = float(rng.lognormal(0, 0.40))
        result.append(TaskScenario(seed, i, complexity, min(6, 1 + int(complexity)),
                                   float(rng.random()), float(rng.random())))
    return result


@dataclass
class TelemetrySpan:
    task_id: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    operation_type: str
    operation_name: str
    service: str
    start_time: float
    end_time: float
    dependencies: tuple[str, ...] = ()
    operational_status: str = "OK"
    error_type: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    tool_name: str | None = None
    attempt_number: int = 0
    iteration: int = 0
    model_name: str | None = None
    prompt_version: str = "synthetic-v1"
    links: tuple[str, ...] = ()
    container: bool = False

    @property
    def duration_ms(self) -> float:
        return self.end_time - self.start_time

    def record(self) -> dict:
        return {**asdict(self), "duration_ms": self.duration_ms}


@dataclass
class TaskTrace:
    task_id: str
    agent_configuration: dict
    spans: list[TelemetrySpan]
    termination_reason: str
    operational_success: bool
    semantic_success: bool
    task_success: bool
    human_assisted: bool
    iterations: int
    complexity: float

    @property
    def root(self) -> TelemetrySpan:
        return self.spans[0]

    def record(self) -> dict:
        return {**{k: v for k, v in asdict(self).items() if k != "spans"},
                "spans": [s.record() for s in self.spans]}


class BudgetStop(Exception):
    pass


def context_inputs(strategy: str, iterations: int, initial: int = 2000,
                   growth: int = 1000, window: int = 6000, frequency: int = 3,
                   compression: float = 0.3, output: int = 200) -> list[dict]:
    """Return every inference call, including extra summarization calls."""
    AgentConfig(context_strategy=strategy, max_iterations=iterations, initial_tokens=initial,
                growth_tokens=growth, window_tokens=window,
                summary_frequency=frequency, compression=compression)
    if type(output) is not int or output < 0:
        raise ValueError("output must be a nonnegative integer")
    context = initial
    records = []
    for j in range(iterations):
        if strategy == "summary" and j and j % frequency == 0:
            compressed = int(context * compression)
            records.append({"iteration": j + 1, "role": "summary", "input_tokens": context,
                            "output_tokens": compressed})
            context = compressed
        inputs = context
        if strategy == "window":
            inputs = min(window, context)
        elif strategy == "selective":
            inputs = min(window, initial + min(j * growth, 2 * growth))
        records.append({"iteration": j + 1, "role": "model", "input_tokens": inputs,
                        "output_tokens": output})
        context += growth
    return records


def simulate(config: AgentConfig, scenario: TaskScenario) -> TaskTrace:
    """Schedule leaf operations on a dependency DAG, retaining direct charges once.

    Budgets use exact virtual operation sizes/durations known at admission time.
    Rejected operations never start or incur costs. This is an educational
    admission policy, not a claim about predicting real provider completion time.
    """
    task_id = f"task-{scenario.index:05d}"
    trace_id = f"{scenario.seed:08x}{scenario.index:024x}"
    root = TelemetrySpan(task_id, trace_id, "s0000", None, "orchestration", "agent.request",
                         "Agent API", 0, 0, container=True)
    spans = [root]
    by_id = {root.span_id: root}
    tokens = 0
    cost = 0.0
    iteration = 0
    human = False
    semantic = False
    operational = False
    reason = "completed"

    def add(name: str, kind: str, duration: float, deps: Iterable[str] = (),
            charge: float = 0, inputs: int = 0, outputs: int = 0,
            failed: bool = False, tool: str | None = None, attempt: int = 0,
            parent: str = "s0000", service: str = "Agent API") -> str:
        nonlocal tokens, cost
        deps = tuple(deps)
        start = max((by_id[d].end_time for d in deps), default=0.0)
        if tokens + inputs + outputs > config.token_budget:
            raise BudgetStop("token_budget")
        if cost + charge > config.cost_budget + 1e-12:
            raise BudgetStop("cost_budget")
        if start + duration > config.deadline_ms + 1e-9:
            raise BudgetStop("deadline")
        sid = f"s{len(spans):04d}"
        span = TelemetrySpan(task_id, trace_id, sid, parent, kind, name, service,
                             start, start + duration, deps, "ERROR" if failed else "OK",
                             "SyntheticFailure" if failed else None, inputs, outputs,
                             charge, tool, attempt, iteration,
                             "synthetic-model" if kind == "model" else None)
        spans.append(span)
        by_id[sid] = span
        tokens += inputs + outputs
        cost += charge
        return sid

    def model(name: str, inputs: int, outputs: int, dep: str) -> str:
        duration = float(scenario.rng(10 if name == "llm.plan" else 11, iteration).lognormal(5.55, 0.42))
        duration *= scenario.complexity * (0.7 + inputs / 4000)
        return add(name, "model", duration, [dep],
                   (inputs * config.input_price + outputs * config.output_price) / 1e6,
                   inputs, outputs, service="LLM inference")

    try:
        dep = add("request.queue", "queue", float(scenario.rng(1).lognormal(3, 0.8)))
        dep = add("infrastructure", "orchestration", 2, [dep],
                  config.infrastructure_price + config.observability_price)
        context_calls = context_inputs(config.context_strategy, config.max_iterations,
                                       config.initial_tokens, config.growth_tokens, config.window_tokens,
                                       config.summary_frequency, config.compression)
        needed = scenario.required_iterations
        if scenario.forced == "iterations":
            needed = config.max_iterations + 1
        for iteration in range(1, min(needed, config.max_iterations) + 1):
            for call in [c for c in context_calls if c["iteration"] == iteration]:
                dep = model("context.summary" if call["role"] == "summary" else "llm.plan",
                            call["input_tokens"], call["output_tokens"], dep)
            # A retrieval container demonstrates nested service/database spans.
            group = TelemetrySpan(task_id, trace_id, f"s{len(spans):04d}", "s0000",
                                  "retrieval", "retrieval.request", "Retrieval service",
                                  by_id[dep].end_time, by_id[dep].end_time, container=True)
            spans.append(group)
            by_id[group.span_id] = group
            dep = add("database.search", "retrieval", float(scenario.rng(2, iteration).lognormal(4.2, 0.35)),
                      [dep], config.retrieval_budget * config.retrieval_price,
                      parent=group.span_id, service="Database")
            group.end_time = by_id[dep].end_time
            branch_ends: list[str] = []
            failed_tools = False
            for tool_index in range(3):
                predecessors = [dep]
                if not config.parallel and branch_ends:
                    predecessors = [branch_ends[-1]]
                elif config.parallel and len(branch_ends) >= config.workers:
                    predecessors = [branch_ends[-config.workers]]
                branch = add(f"tool.{tool_index}.schedule", "queue", 4 if config.parallel else 1,
                             predecessors)
                recovered = False
                for attempt in range(1, config.retries + 2):
                    rng = scenario.rng(3, iteration, tool_index, attempt)
                    duration = float(rng.lognormal(4.8, 0.65)) * scenario.complexity
                    failed = scenario.outage_draw < config.persistent_outage or rng.random() < config.tool_failure
                    if scenario.forced in {"immediate", "semantic", "validation"}:
                        failed = False
                    elif scenario.forced == "recovered":
                        failed = tool_index == 0 and attempt == 1
                    elif scenario.forced in {"permanent", "human"}:
                        failed = tool_index == 0
                    branch = add(f"tool.{tool_index}", "tool", duration, [branch], config.tool_price,
                                 failed=failed, tool=f"tool-{tool_index}", attempt=attempt,
                                 service="External tool API")
                    if not failed:
                        recovered = True
                        break
                    if attempt <= config.retries:
                        branch = add("retry.backoff", "retry", 40 * 2 ** (attempt - 1), [branch])
                branch_ends.append(branch)
                failed_tools |= not recovered
            dep = add("context.update", "memory", 8, branch_ends)
            if failed_tools:
                if config.human_escalation:
                    dep = add("human.simulated_correction", "human", 4500, [dep], config.human_price,
                              service="Simulated human")
                    human = True
                else:
                    raise BudgetStop("tool_failure")
        if needed > config.max_iterations:
            raise BudgetStop("iteration_budget")
        dep = model("llm.generate", min(config.window_tokens, config.initial_tokens + iteration * config.growth_tokens),
                    int(280 * scenario.complexity), dep)
        semantic = human or scenario.quality_draw < config.semantic_quality
        if scenario.forced in {"semantic", "validation"}:
            semantic = False
        if config.validation:
            detected = not semantic and (scenario.forced == "validation" or scenario.rng(6).random() < 0.65)
            dep = add("answer.validate", "validation", 25, [dep], failed=detected,
                      service="Validation service")
            if detected:
                if config.human_escalation:
                    dep = add("human.simulated_review", "human", 4500, [dep], config.human_price,
                              service="Simulated human")
                    semantic, human = True, True
                else:
                    raise BudgetStop("validation_rejected")
        add("task.complete", "completion", 1, [dep])
        operational = True
        reason = "human_assisted" if human else ("completed" if semantic else "semantic_failure")
    except BudgetStop as exc:
        reason = str(exc)
    root.end_time = max(s.end_time for s in spans)
    root.operational_status = "OK" if operational else "ERROR"
    root.error_type = None if operational else reason
    return TaskTrace(task_id, asdict(config), spans, reason, operational, semantic,
                     operational and semantic, human, iteration, scenario.complexity)


def dependency_graph(trace: TaskTrace) -> nx.DiGraph:
    """Execution prerequisites are independent of the trace's parent hierarchy."""
    graph = nx.DiGraph()
    for span in trace.spans:
        if not span.container:
            graph.add_node(span.span_id, duration=span.duration_ms, name=span.operation_name)
            graph.add_edges_from((p, span.span_id) for p in span.dependencies)
    if not nx.is_directed_acyclic_graph(graph):
        raise ValueError("execution dependencies must be acyclic")
    return graph


def critical_path(trace: TaskTrace) -> tuple[float, list[str]]:
    graph = dependency_graph(trace)
    distances: dict[str, float] = {}
    paths: dict[str, list[str]] = {}
    for node in nx.topological_sort(graph):
        parents = list(graph.predecessors(node))
        previous = max(parents, key=lambda p: distances[p]) if parents else None
        distances[node] = graph.nodes[node]["duration"] + (distances[previous] if previous else 0)
        paths[node] = (paths[previous] if previous else []) + [node]
    if not distances:
        return 0.0, []
    last = max(distances, key=distances.get)
    return distances[last], paths[last]


def propagation_view(trace: TaskTrace, missing: bool = False) -> list[dict]:
    """Synthetic service-boundary fragmentation; never alters dependency records."""
    records = [s.record() for s in trace.spans]
    if missing:
        by_id = {s["span_id"]: s for s in records}
        for s in records[1:]:
            parent = by_id[s["parent_span_id"]]
            if s["service"] != parent["service"]:
                s["parent_span_id"] = None
                s["trace_id"] = f"fragment-{s['span_id']}"
            else:
                s["trace_id"] = parent["trace_id"]
    return records


def demonstration_traces(seed: int = 98) -> list[TaskTrace]:
    baseline = scenarios(9, seed)
    names = ["immediate", "recovered", "permanent", "iterations", "tokens", "cost", "deadline", "semantic", "human"]
    result = []
    for latent, name in zip(baseline, names):
        config = AgentConfig(name=name, validation=False, semantic_quality=1)
        changes = {"tokens": {"token_budget": 100}, "cost": {"cost_budget": 0.0001},
                   "deadline": {"deadline_ms": 5}, "human": {"human_escalation": True}}
        config = replace(config, **changes.get(name, {}))
        result.append(simulate(config, replace(latent, forced=name, required_iterations=1)))
    return result
