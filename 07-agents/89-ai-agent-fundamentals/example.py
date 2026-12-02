"""Compare control flow over fictional read-only order tools; no LLM or network."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from math import isfinite
from typing import Callable


ACTIONS = ("order", "carrier", "support")
MODES = ("chain", "workflow", "agent")


@dataclass(frozen=True)
class Order:
    status: str
    tracking: str | None = None


@dataclass
class Environment:
    orders: dict[str, Order]
    carrier: dict[str, str]
    support: dict[str, str]
    costs: dict[str, int] = field(
        default_factory=lambda: {"order": 1, "carrier": 2, "support": 4}
    )
    information: dict[str, float] = field(
        default_factory=lambda: {"order": 0.8, "carrier": 0.9, "support": 0.6}
    )

    def validate(self) -> None:
        if set(self.costs) != set(ACTIONS) or set(self.information) != set(ACTIONS):
            raise ValueError("Costs and information must specify exactly the three tools.")
        for value in self.costs.values():
            if type(value) is not int or value <= 0:
                raise ValueError("Tool costs must be positive integers.")
        for value in self.information.values():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or value < 0):
                raise ValueError("Information scores must be finite and nonnegative.")
        for order in self.orders.values():
            if not isinstance(order, Order) or order.status not in {"processing", "shipped"}:
                raise ValueError("Orders must have a supported status.")
            if order.tracking is not None and (
                not isinstance(order.tracking, str) or not order.tracking.strip()
            ):
                raise ValueError("Tracking must be a nonempty string or None.")
        if any(status not in {"delivered", "in_transit"}
               for status in (*self.carrier.values(), *self.support.values())):
            raise ValueError("Carrier/support evidence must contain a supported status.")


def demo_environment() -> Environment:
    """Return fresh synthetic fixtures; missing records mean no evidence, not an outage."""
    return Environment(
        orders={
            "A": Order("processing"),
            "B": Order("shipped", "T1"),
            "C": Order("shipped", "T2"),
            "D": Order("shipped", "T3"),
        },
        carrier={"T1": "delivered"},
        support={"C": "in_transit"},
    )


@dataclass(frozen=True)
class Event:
    action: str
    observation: str
    cost: int


@dataclass
class State:
    order_id: str
    order: Order | None = None
    status: str | None = None
    source: str | None = None
    trace: list[Event] = field(default_factory=list)
    cost: int = 0
    reason: str | None = None

    @property
    def attempted(self) -> set[str]:
        return {event.action for event in self.trace}


Policy = Callable[[State, Environment], str | None]


def decide(state: State, environment: Environment) -> str | None:
    """Greedy hand-authored value/cost heuristic, not learned information gain."""
    if state.status is not None:
        return None
    if "order" not in state.attempted:
        return "order"
    if state.order is None or state.order.status != "shipped":
        return None
    candidates = [
        action for action in ("carrier", "support")
        if action not in state.attempted
        and (action != "carrier" or state.order.tracking is not None)
    ]
    # Candidate order breaks equal-score ties reproducibly.
    return max(candidates, key=lambda a: environment.information[a] / environment.costs[a],
               default=None)


def execute(action: str, state: State, environment: Environment,
            budget: int, max_steps: int) -> bool:
    """Validate a proposal and enforce limits before any synthetic tool call."""
    if action not in ACTIONS:
        raise ValueError(f"Unknown or disallowed action: {action!r}")
    if action != "order" and "order" not in state.attempted:
        raise ValueError("Order lookup must precede carrier or support lookup.")
    if action in state.attempted:
        state.reason = "repeated_action"
        return False
    if len(state.trace) >= max_steps:
        state.reason = "step_limit"
        return False
    cost = environment.costs[action]
    if state.cost + cost > budget:
        state.reason = "budget_limit"
        return False

    observation = "no_evidence"
    status = None
    if action == "order":
        state.order = environment.orders.get(state.order_id)
        if state.order is not None:
            observation = state.order.status
            if state.order.status == "processing":
                status = "processing"
    elif action == "carrier":
        tracking = state.order.tracking if state.order else None
        observation = environment.carrier.get(tracking, "no_evidence")
        if tracking is None:
            observation = "not_applicable"
        elif observation != "no_evidence":
            status = observation
    else:
        observation = environment.support.get(state.order_id, "no_evidence")
        if state.order is not None and state.order.status == "shipped":
            if observation != "no_evidence":
                status = observation

    state.trace.append(Event(action, observation, cost))
    state.cost += cost
    # The fixture assumes consistent sources. First supported status is retained.
    if state.status is None and status is not None:
        state.status, state.source = status, action
    return True


def run(mode: str, order_id: str, environment: Environment | None = None, *,
        budget: int = 7, max_steps: int = 3, policy: Policy = decide) -> State:
    """Run one bounded episode with the same executor for all three architectures."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode!r}")
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must be a nonempty string.")
    if any(type(value) is not int or value < 0 for value in (budget, max_steps)):
        raise ValueError("budget and max_steps must be nonnegative integers.")
    environment = environment if environment is not None else demo_environment()
    environment.validate()
    state = State(order_id)
    if mode == "chain":
        # Intentionally naive baseline: always request all three lookups.
        for action in ACTIONS:
            if not execute(action, state, environment, budget, max_steps):
                break
    elif mode == "workflow":
        if execute("order", state, environment, budget, max_steps):
            if state.status is None and state.order is not None:
                if state.order.tracking is not None:
                    execute("carrier", state, environment, budget, max_steps)
                if state.status is None and state.reason is None:
                    execute("support", state, environment, budget, max_steps)
    else:
        while state.status is None and state.reason is None:
            action = policy(state, environment)
            if action is None:
                break
            execute(action, state, environment, budget, max_steps)
    if state.reason is None:
        state.reason = "objective_met" if state.status is not None else "no_evidence"
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=7)
    parser.add_argument("--max-steps", type=int, default=3)
    args = parser.parse_args()
    rows = []
    for order_id in ("A", "B", "C", "D"):
        for mode in MODES:
            try:
                state = run(mode, order_id, budget=args.budget, max_steps=args.max_steps)
            except ValueError as error:
                parser.error(str(error))
            rows.append({"mode": mode, **asdict(state),
                         "resolved": state.status is not None, "calls": len(state.trace)})
    print(json.dumps({"synthetic": True, "budget": args.budget,
                      "max_steps": args.max_steps, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
