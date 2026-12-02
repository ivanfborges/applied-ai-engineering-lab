"""Shared synthetic traces and explicit analytical models for the visual lab.

The original analytical engine remains the source of execution and validation.
All token, latency and price quantities below are assumptions, not measurements.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import numpy as np

import example as core


SCENARIOS = ("primary", "recovery", "unavailable", "budget", "invalid", "repeated")
STRATEGIES = ("fixed", "react", "plan_execute")
ACTION_NAMES = {name: f"get_{name}" for name in ("sales", "products", "inventory", "backup_inventory")}


@dataclass(frozen=True)
class Assumptions:
    initial_tokens: int = 1000
    context_growth: int = 400
    output_tokens: int = 80
    model_latency: float = 1.5
    tool_latency: float = .5
    input_price: float = .000002
    output_price: float = .000006
    tool_cost: float = .0001

    def __post_init__(self):
        for name in ("initial_tokens", "context_growth", "output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("model_latency", "tool_latency", "input_price", "output_price", "tool_cost"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


class Environment(core.SyntheticTools):
    """Same validated tool executor as example.py, with a configurable bad payload."""

    def __init__(self, scenario: str):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {scenario}")
        super().__init__(primary_available=scenario in {"primary", "invalid"},
                         backup_available=scenario != "unavailable")
        self.scenario = scenario
        self.rejected_payload = None
        self.registry.update({
            "sales": (self.get_sales, set()),
            "products": (self.get_products, {"region"}),
            "inventory": (self.get_inventory, {"product"}),
            "backup_inventory": (self.get_backup_inventory, {"product"}),
        })

    def get_sales(self):
        return self.sales()

    def get_products(self, region):
        return self.products(region)

    def get_inventory(self, product):
        if self.scenario == "invalid":
            self.rejected_payload = {"product": product}
            return deepcopy(self.rejected_payload)  # Missing duration must fail validation.
        return self.inventory(product)

    def get_backup_inventory(self, product):
        return self.backup_inventory(product)


def fixed_policy(history):
    """Three predetermined stages; arguments bind prior results, no recovery stage."""
    seen = core.evidence(history)
    if len(history) < 2:
        return core.decide(history)
    if len(history) == 2:
        return core.Action("inventory", {"product": seen["products"]["product"]}, "Execute fixed inventory stage.")
    return core.Finish(abstain="inventory" not in seen)


class PlanPolicy:
    """Initial three-stage plan; append one backup step only after a source outage."""

    def __init__(self):
        self.plan = ["sales", "products", "inventory"]
        self.updates = ["Initial plan: sales -> products -> inventory"]

    def __call__(self, history):
        seen = core.evidence(history)
        if history and history[-1].observation.status not in {"ok", "unavailable", "tool_error"}:
            return core.Finish(True)
        if (len(history) == 3 and history[-1].observation.status in {"unavailable", "tool_error"}
                and len(self.plan) == 3):
            self.plan.append("backup_inventory")
            self.updates.append("Replan: append backup_inventory after primary failure")
        if len(history) >= len(self.plan):
            return core.Finish(not ("inventory" in seen or "backup_inventory" in seen))
        name = self.plan[len(history)]
        args = ({} if name == "sales" else {"region": seen["sales"]["region"]}
                if name == "products" else {"product": seen["products"]["product"]})
        return core.Action(name, args, f"Execute plan stage {len(history) + 1}: {name}.")


def evidence_id(tool, data):
    if tool == "sales":
        return f"sales:{data['region']}"
    if tool == "products":
        return f"product:{data['region']}:{data['product']}"
    # The primary and backup describe the same snapshot, not two independent items.
    return f"inventory:{data['product']}:month-30d"


def simulate(scenario="recovery", strategy="react", assumptions=None):
    if scenario not in SCENARIOS or strategy not in STRATEGIES:
        raise ValueError("Unknown scenario or strategy")
    assumptions = assumptions or Assumptions()
    environment = Environment(scenario)
    plan = PlanPolicy()
    selected = {"fixed": fixed_policy, "react": core.decide, "plan_execute": plan}[strategy]
    decisions = []

    def observed_policy(history):
        decision = (core.Action("sales", {}, "Request sales again without progress.")
                    if scenario == "repeated" else selected(history))
        decisions.append({"decision": deepcopy(decision), "plan": list(plan.plan) if strategy == "plan_execute" else [],
                          "plan_updates": list(plan.updates) if strategy == "plan_execute" else []})
        return decision

    budget = 2 if scenario == "budget" else 4
    result = core.run_agent(environment, budget, observed_policy)
    status = {"finished": "completed", "abstained": "insufficient_evidence"}.get(result.status, result.status)
    if status == "insufficient_evidence" and any(s.observation.status == "invalid_observation" for s in result.trace):
        status = "invalid_observation"
    states = []
    ids, calls, total_input, total_output, latency, cost = set(), 0, 0, 0, 0., 0.

    def state(index, action, observation, observation_status, kind, remaining, terminal="running"):
        return {"step": index, "scenario": scenario, "strategy": strategy,
                "decision_summary": action.summary if isinstance(action, core.Action) else
                    "Validate required evidence and finish." if terminal == "completed" else "Stop safely; investigation is incomplete.",
                "action": ACTION_NAMES.get(action.tool, action.tool) if isinstance(action, core.Action) else "finish",
                "arguments": deepcopy(action.arguments) if isinstance(action, core.Action) else {},
                "observation": observation, "observation_status": observation_status,
                "evidence_ids": sorted(ids), "unique_evidence": len(ids), "tool_calls": calls,
                "input_tokens": total_input, "output_tokens": total_output,
                "latency_seconds": latency, "cost_usd": cost, "remaining_budget": remaining,
                "budget_consumed_pct": 100 * (budget - remaining) / budget,
                "termination_status": terminal, "kind": kind,
                "plan": decisions[index - 1]["plan"] if index else [],
                "plan_updates": decisions[index - 1]["plan_updates"] if index else []}

    initial = state(0, core.Action("none", {}, "Start the synthetic investigation."), {}, "not_invoked", "initial", budget)
    states.append(initial)
    redundant = 0
    for index, step in enumerate(result.trace, 1):
        input_tokens = assumptions.initial_tokens + (index - 1) * assumptions.context_growth
        total_input += input_tokens
        total_output += assumptions.output_tokens
        calls += int(step.observation.invoked)
        latency += assumptions.model_latency + step.observation.invoked * assumptions.tool_latency
        cost += (input_tokens * assumptions.input_price + assumptions.output_tokens * assumptions.output_price
                 + step.observation.invoked * assumptions.tool_cost)
        if step.observation.status == "ok":
            identifier = evidence_id(step.action.tool, step.observation.data)
            redundant += identifier in ids
            ids.add(identifier)
        kind = ("invalid" if step.observation.status == "invalid_observation" else
                "failed" if step.observation.status != "ok" else
                "recovery" if step.action.tool == "backup_inventory" else "success")
        states.append(state(index, step.action, deepcopy(step.observation.data), step.observation.status,
                            kind, budget - index))
        if step.observation.status == "invalid_observation":
            states[-1]["observation"] = {"rejected_payload": deepcopy(environment.rejected_payload), "accepted_as_evidence": False}
        states[-1].update({"call_input_tokens": input_tokens, "call_output_tokens": assumptions.output_tokens})
    index = len(decisions)
    final_input = assumptions.initial_tokens + (index - 1) * assumptions.context_growth
    total_input += final_input
    total_output += assumptions.output_tokens
    latency += assumptions.model_latency
    cost += final_input * assumptions.input_price + assumptions.output_tokens * assumptions.output_price
    states.append(state(index, decisions[-1]["decision"], {"answer": result.answer}, "not_invoked",
                        "completed" if status == "completed" else "repeated" if status == "repeated_action" else "safe_stop",
                        budget - len(result.trace), status))
    states[-1].update({"call_input_tokens": final_input, "call_output_tokens": assumptions.output_tokens})
    return {"scenario": scenario, "strategy": strategy, "budget": budget, "status": status,
            "answer": result.answer, "states": states, "core_trace_length": len(result.trace),
            "model_calls": len(decisions), "tool_calls": calls, "redundant_calls": redundant,
            "input_tokens": total_input, "output_tokens": total_output,
            "latency_seconds": latency, "cost_usd": cost, "unique_evidence": len(ids),
            "unsupported": int(status == "completed" and core.grounded_answer(result.trace) is None),
            "assumptions": asdict(assumptions)}


def experiment(assumptions=None):
    return [simulate(scenario, strategy, assumptions) for scenario in SCENARIOS for strategy in STRATEGIES]


def metrics(runs):
    """All rates use scenarios per strategy, except recovery: recoverable outage cases."""
    if not runs:
        raise ValueError("At least one run is required")
    result = []
    for strategy in dict.fromkeys(run["strategy"] for run in runs):
        group = [r for r in runs if r["strategy"] == strategy]
        recoverable = [r for r in group if r["scenario"] == "recovery"]
        n = len(group)
        result.append({"strategy": strategy, "scenarios": n,
                       "task_success_rate": sum(r["status"] == "completed" for r in group) / n,
                       "mean_tool_calls": sum(r["tool_calls"] for r in group) / n,
                       "mean_redundant_calls": sum(r["redundant_calls"] for r in group) / n,
                       "failure_recovery_rate": (sum(r["status"] == "completed" for r in recoverable) / len(recoverable)
                                                 if recoverable else None),
                       "recovery_denominator": len(recoverable),
                       "safe_abstention_rate": sum(r["status"] != "completed" and not r["unsupported"] for r in group) / n,
                       "unsupported_conclusion_rate": sum(r["unsupported"] for r in group) / n,
                       "mean_latency_seconds": sum(r["latency_seconds"] for r in group) / n,
                       "mean_tokens": sum(r["input_tokens"] + r["output_tokens"] for r in group) / n,
                       "mean_cost_usd": sum(r["cost_usd"] for r in group) / n})
    return result


def context_curves(n=30, initial=1000, growth=400, cap=2600, summary_cap=1800, evidence_limit=3):
    for value in (n, initial, growth, cap, summary_cap, evidence_limit):
        if type(value) is not int or value < 0:
            raise ValueError("Context parameters must be nonnegative integers")
    if n < 1 or cap < initial or summary_cap < initial:
        raise ValueError("n must be positive; retained caps must include the initial context")
    previous = np.arange(n)
    full = initial + previous * growth
    window = np.minimum(full, cap)
    summarized = np.minimum(full, summary_cap)
    # After each overflowing call, a separate summarizer reads the uncapped candidate
    # (previous retained content + new observation) and emits the entire summary.
    summary_input = np.zeros(n, dtype=int)
    summary_output = np.zeros(n, dtype=int)
    for t in range(1, n):
        candidate = int(summarized[t - 1]) + growth
        if candidate > summary_cap:
            summary_input[t] = candidate
            summary_output[t] = summary_cap - initial
    selective = initial + np.minimum(previous, evidence_limit) * growth
    return {"iteration": previous + 1,
            "per_call": {"Full history": full, "Sliding window": window,
                         "Summarized": summarized, "Selective evidence": selective},
            "cumulative": {name: np.cumsum(values) for name, values in
                           {"Full history": full, "Sliding window": window,
                            "Summarized": summarized, "Selective evidence": selective}.items()},
            "summarizer_input": np.cumsum(summary_input), "summarizer_output": np.cumsum(summary_output)}


def reliability(n, p, recovery=0.):
    n, p, recovery = np.asarray(n), np.asarray(p), np.asarray(recovery)
    if (not np.all(np.isfinite(n)) or not np.all(np.isfinite(p)) or not np.all(np.isfinite(recovery))
            or np.any(n < 0) or np.any(n != np.floor(n)) or np.any((p < 0) | (p > 1))
            or np.any((recovery < 0) | (recovery > 1))):
        raise ValueError("Use nonnegative integer action counts and probabilities in [0, 1]")
    return (p + (1 - p) * recovery) ** n


def monte_carlo(n=30, p=.95, recovery=.5, trials=10000, seed=42):
    reliability(n, p, recovery)
    if type(n) is not int or n < 1 or type(trials) is not int or not 1 <= trials <= 1000000:
        raise ValueError("Positive integer n and trials in [1, 1000000] required")
    rng = np.random.default_rng(seed)
    correct = rng.random((trials, n)) < p
    recovered = correct | (rng.random((trials, n)) < recovery)
    return {"plain": np.logical_and.accumulate(correct, axis=1).mean(axis=0),
            "recovered": np.logical_and.accumulate(recovered, axis=1).mean(axis=0),
            "trials": trials, "seed": seed}


def latency_cost(n, growth=400, tool_latency=.5, assumptions=None):
    a = assumptions or Assumptions()
    n, growth, tool_latency = np.asarray(n), np.asarray(growth), np.asarray(tool_latency)
    if (any(not np.all(np.isfinite(x)) for x in (n, growth, tool_latency))
            or np.any(n < 0) or np.any(n != np.floor(n)) or np.any(growth < 0) or np.any(tool_latency < 0)):
        raise ValueError("Finite nonnegative values and integer cycle counts required")
    inputs = n * a.initial_tokens + growth * n * (n - 1) / 2
    return {"latency": n * (a.model_latency + tool_latency),
            "cost": inputs * a.input_price + n * a.output_tokens * a.output_price + n * a.tool_cost,
            "input_tokens": inputs, "output_tokens": n * a.output_tokens}


def trajectory(run):
    return np.array([[s["step"], s["unique_evidence"], s["budget_consumed_pct"]] for s in run["states"]], dtype=float)
