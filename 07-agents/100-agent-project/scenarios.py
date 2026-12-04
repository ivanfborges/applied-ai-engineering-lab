"""Deterministic runtime scenarios shared by exports and dashboard."""

from dataclasses import asdict, dataclass

from example import ACCESS, NOW, lookup_cache, lookup_live
from inventory_agent import InventoryAgent, propose_lookup


@dataclass(frozen=True)
class Scenario:
    name: str
    sku: str
    expected: str
    budget: int = 2
    fault: str = "none"


SCENARIOS = (
    Scenario("Primary success", "SKU-001", "success"),
    Scenario("Timeout recovery", "SKU-002", "degraded"),
    Scenario("Invalid live and stale cache", "SKU-003", "escalated"),
    Scenario("Missing inventory", "SKU-999", "escalated"),
    Scenario("Invalid request", "invalid", "rejected"),
    Scenario("Unauthorized proposal", "SKU-001", "rejected", fault="tool"),
    Scenario("Mismatched argument", "SKU-001", "rejected", fault="sku"),
    Scenario("Malformed response", "SKU-001", "escalated", fault="response"),
    Scenario("Budget exhaustion", "SKU-002", "budget_exhausted", budget=1),
)


def run_scenario(scenario: Scenario, max_age=300, budget=None):
    proposal = propose_lookup(scenario.sku)
    if scenario.fault == "tool":
        proposal["tool"] = "delete_inventory"
    if scenario.fault == "sku":
        proposal["arguments"]["sku"] = "SKU-002"
    live = (lambda _: {"quantity": "untrusted"}) if scenario.fault == "response" else lookup_live
    agent = InventoryAgent(live, lookup_cache, clock=lambda: NOW, max_age_seconds=max_age,
                           max_calls=scenario.budget if budget is None else budget)
    return {
        "scenario": scenario.name, "request": scenario.sku, "proposal": proposal,
        "expected_default_status": scenario.expected,
        "budget": agent.max_calls, "max_age": max_age,
        **asdict(agent.run(scenario.sku, ACCESS, policy=lambda _: proposal)),
    }
