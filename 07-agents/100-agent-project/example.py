"""Deterministic synthetic inventory cases and a cache-age policy diagnostic."""

from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import argparse
import json
import logging
from pathlib import Path

from inventory_agent import AccessContext, InventoryAgent, NotFound


NOW = datetime(2026, 12, 4, 12, tzinfo=timezone.utc)
REQUESTS = ("SKU-001", "SKU-002", "SKU-003", "SKU-999", "invalid")
ACCESS = AccessContext(frozenset(REQUESTS[:-1]))


def lookup_live(sku):
    if sku == "SKU-002":
        raise TimeoutError("synthetic outage")
    quantities = {"SKU-001": 25, "SKU-003": -10}
    if sku not in quantities:
        raise NotFound("synthetic missing record")
    return {"sku": sku, "quantity": quantities[sku], "observed_at": NOW}


def lookup_cache(sku):
    records = {"SKU-002": (12, 60), "SKU-003": (8, 900)}
    if sku not in records:
        raise NotFound("synthetic missing record")
    quantity, age = records[sku]
    return {"sku": sku, "quantity": quantity, "observed_at": NOW - timedelta(seconds=age)}


def run_cases(max_age_seconds=300):
    agent = InventoryAgent(
        lookup_live, lookup_cache, clock=lambda: NOW, max_age_seconds=max_age_seconds
    )
    return [(sku, agent.run(sku, ACCESS)) for sku in REQUESTS]


def freshness_diagnostic():
    rows = []
    for threshold in (30, 60, 300, 1000):
        for sku, outcome in run_cases(threshold):
            rows.append({
                "max_age_seconds": threshold,
                "request": sku,
                "status": outcome.status,
                "calls": outcome.calls,
                "source": outcome.data.source if outcome.data else None,
                "quantity": outcome.data.quantity if outcome.data else None,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freshness-study", action="store_true")
    parser.add_argument("--logs", action="store_true", help="emit JSON events to stderr")
    parser.add_argument("--output", type=Path, help="optional JSON export; prefer outputs/")
    args = parser.parse_args()
    if args.logs:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.freshness_study:
        payload = {"synthetic": True, "rows": freshness_diagnostic()}
    else:
        payload = {
            "synthetic": True,
            "cases": [{"request": sku, **asdict(outcome)} for sku, outcome in run_cases()],
        }
    content = json.dumps(payload, indent=2, default=lambda value: value.isoformat())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)


if __name__ == "__main__":
    main()
