"""Offline ReAct control-loop demonstration with fictional, read-only tools."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from typing import Callable


GOAL = "Investigate a fictional monthly revenue decline without claiming causality."


@dataclass(frozen=True)
class Action:
    tool: str
    arguments: dict
    summary: str


@dataclass(frozen=True)
class Finish:
    abstain: bool = False


@dataclass(frozen=True)
class Observation:
    status: str
    data: dict
    invoked: bool


@dataclass(frozen=True)
class Step:
    action: Action
    observation: Observation


@dataclass(frozen=True)
class Result:
    status: str
    answer: str
    trace: tuple[Step, ...]

    @property
    def tool_calls(self) -> int:
        return sum(step.observation.invoked for step in self.trace)


class ToolUnavailable(Exception):
    """A simulated source is unavailable; another source may be tried."""


def valid_data(tool: str, arguments: dict, data: object) -> bool:
    """Validate this study's small tool contracts, including argument binding."""
    if type(data) is not dict:
        return False
    if tool == "sales":
        return (set(data) == {"region", "revenue_change_pct"}
                and type(data["region"]) is str and bool(data["region"].strip())
                and type(data["revenue_change_pct"]) is int
                and -100 <= data["revenue_change_pct"] < 0)
    if tool == "products":
        return (set(data) == {"region", "product", "sales_change_pct"}
                and data["region"] == arguments["region"]
                and type(data["product"]) is str and bool(data["product"].strip())
                and type(data["sales_change_pct"]) is int
                and -100 <= data["sales_change_pct"] < 0)
    return (set(data) == {"product", "out_of_stock_days"}
            and data["product"] == arguments["product"]
            and type(data["out_of_stock_days"]) is int
            and 0 <= data["out_of_stock_days"] <= 30)


class SyntheticTools:
    """Fictional 30-day snapshot; no database, network, credentials or LLM."""

    def __init__(self, primary_available: bool = False, backup_available: bool = True,
                 region: str = "Southeast", product: str = "Product A",
                 out_of_stock_days: int = 12):
        if type(primary_available) is not bool or type(backup_available) is not bool:
            raise ValueError("Availability flags must be booleans.")
        if any(type(value) is not str or not value.strip() for value in (region, product)):
            raise ValueError("Region and product must be nonempty strings.")
        if type(out_of_stock_days) is not int or not 0 <= out_of_stock_days <= 30:
            raise ValueError("out_of_stock_days must be an integer in [0, 30].")
        self.primary_available = primary_available
        self.backup_available = backup_available
        self.region, self.product = region, product
        self.out_of_stock_days = out_of_stock_days
        self.calls: list[str] = []
        self.registry = {
            "sales": (self.sales, set()),
            "products": (self.products, {"region"}),
            "inventory": (self.inventory, {"product"}),
            "backup_inventory": (self.backup_inventory, {"product"}),
        }

    def sales(self) -> dict:
        return {"region": self.region, "revenue_change_pct": -20}

    def products(self, region: str) -> dict:
        return {"region": region, "product": self.product, "sales_change_pct": -35}

    def inventory(self, product: str) -> dict:
        if not self.primary_available:
            raise ToolUnavailable()
        return {"product": product, "out_of_stock_days": self.out_of_stock_days}

    def backup_inventory(self, product: str) -> dict:
        if not self.backup_available:
            raise ToolUnavailable()
        return {"product": product, "out_of_stock_days": self.out_of_stock_days}

    def execute(self, action: Action) -> Observation:
        if type(action.tool) is not str or action.tool not in self.registry:
            return Observation("unknown_tool", {}, False)
        function, keys = self.registry[action.tool]
        args = action.arguments
        if (type(args) is not dict or set(args) != keys
                or any(type(v) is not str or not v.strip() for v in args.values())):
            return Observation("invalid_arguments", {}, False)
        if (("region" in args and args["region"] != self.region)
                or ("product" in args and args["product"] != self.product)):
            return Observation("invalid_arguments", {}, False)
        self.calls.append(action.tool)
        try:
            data = function(**args)
        except ToolUnavailable:
            return Observation("unavailable", {}, True)
        except Exception:
            # Keep unexpected exceptions distinct from source outages; omit raw details.
            return Observation("tool_error", {}, True)
        if not valid_data(action.tool, args, data):
            return Observation("invalid_observation", {}, True)
        return Observation("ok", deepcopy(data), True)


def evidence(history: tuple[Step, ...]) -> dict[str, dict]:
    return {s.action.tool: s.observation.data for s in history if s.observation.status == "ok"}


def decide(history: tuple[Step, ...]) -> Action | Finish:
    """Handwritten policy: observations, not hidden scenario flags, select the path."""
    seen = evidence(history)
    if history and history[-1].observation.status not in {"ok", "unavailable", "tool_error"}:
        return Finish(abstain=True)
    if "sales" not in seen:
        return Finish(True) if history else Action("sales", {}, "Locate the revenue decline.")
    if "products" not in seen:
        if any(s.action.tool == "products" for s in history):
            return Finish(True)
        return Action("products", {"region": seen["sales"]["region"]}, "Inspect affected products.")
    if "inventory" in seen or "backup_inventory" in seen:
        return Finish()
    args = {"product": seen["products"]["product"]}
    if not any(s.action.tool == "inventory" for s in history):
        return Action("inventory", args, "Check stock availability for the observed product.")
    if not any(s.action.tool == "backup_inventory" for s in history):
        return Action("backup_inventory", args, "Primary failed; consult the alternate source.")
    return Finish(abstain=True)


def fixed_decide(history: tuple[Step, ...]) -> Action | Finish:
    """Deliberately eager baseline: consult both sources even after primary success."""
    seen = evidence(history)
    if len(history) < 2:
        return decide(history)
    if "products" not in seen:
        return Finish(True)
    args = {"product": seen["products"]["product"]}
    if len(history) == 2:
        return Action("inventory", args, "Run the primary inventory stage.")
    if len(history) == 3:
        return Action("backup_inventory", args, "Run the fixed backup stage.")
    return Finish(not ("inventory" in seen or "backup_inventory" in seen))


def grounded_answer(history: tuple[Step, ...]) -> str | None:
    """Application completion gate for this fixture, not a general truth verifier."""
    seen = evidence(history)
    stock = seen.get("inventory", seen.get("backup_inventory"))
    if "sales" not in seen or "products" not in seen or stock is None:
        return None
    sales, products = seen["sales"], seen["products"]
    if products["region"] != sales["region"] or stock["product"] != products["product"]:
        return None
    source = "inventory" if "inventory" in seen else "backup_inventory"
    days = stock["out_of_stock_days"]
    interpretation = ("Stockouts are a candidate contributor; causality is not established."
                      if days else "This snapshot provides no stockout evidence for the decline.")
    return (f"Synthetic snapshot: {sales['region']} revenue {sales['revenue_change_pct']}%; "
            f"{products['product']} sales {products['sales_change_pct']}%; "
            f"{days} out-of-stock days (source: {source}). {interpretation}")


def run_agent(tools: SyntheticTools | None = None, max_tool_calls: int = 4,
              policy: Callable[[tuple[Step, ...]], Action | Finish] = decide) -> Result:
    if type(max_tool_calls) is not int or max_tool_calls < 0:
        raise ValueError("max_tool_calls must be a nonnegative integer.")
    tools = tools if tools is not None else SyntheticTools()
    history: tuple[Step, ...] = ()
    # One final policy decision is allowed after the last action slot, without another tool call.
    for slot in range(max_tool_calls + 1):
        decision = policy(deepcopy(history))
        if isinstance(decision, Finish):
            if decision.abstain:
                return Result("abstained", "Insufficient evidence to complete the investigation.", history)
            answer = grounded_answer(history)
            if answer is None:
                return Result("invalid_finish", "Completion rejected: required evidence is missing.", history)
            return Result("finished", answer, history)
        if not isinstance(decision, Action):
            raise ValueError("Policy must return Action or Finish.")
        if slot == max_tool_calls:
            return Result("budget_exhausted", "Investigation incomplete: action budget exhausted.", history)
        if any(s.action.tool == decision.tool and s.action.arguments == decision.arguments for s in history):
            return Result("repeated_action", "Stopped a repeated action with no new evidence.", history)
        observation = tools.execute(decision)
        history += (Step(deepcopy(decision), observation),)
    raise AssertionError("Unreachable bounded-loop state")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("primary", "fallback", "unavailable", "no_stockout"),
                        default="fallback")
    parser.add_argument("--max-tool-calls", type=int, default=4)
    args = parser.parse_args()
    if args.max_tool_calls < 0:
        parser.error("--max-tool-calls must be nonnegative")
    tools = SyntheticTools(primary_available=args.scenario in {"primary", "no_stockout"},
                           backup_available=args.scenario != "unavailable",
                           out_of_stock_days=0 if args.scenario == "no_stockout" else 12)
    result = run_agent(tools, args.max_tool_calls)
    print(json.dumps({"goal": GOAL, "synthetic": True, **asdict(result),
                      "tool_calls": result.tool_calls}, indent=2))


if __name__ == "__main__":
    main()
