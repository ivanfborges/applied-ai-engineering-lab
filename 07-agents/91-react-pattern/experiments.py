"""Paired deterministic synthetic scenarios; prints a table, saves JSON on request."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

from example import SyntheticTools, decide, fixed_decide, run_agent


def compare() -> list[dict]:
    rows = []
    for scenario, primary, backup, days in (
        ("primary", True, True, 12), ("fallback", False, True, 12),
        ("unavailable", False, False, 12), ("no_stockout", True, True, 0),
    ):
        for budget in (0, 2, 3, 4, 6):
            for name, policy in (("adaptive", decide), ("fixed_eager", fixed_decide)):
                tools = SyntheticTools(primary, backup, out_of_stock_days=days)
                result = run_agent(tools, budget, policy)
                rows.append({"scenario": scenario, "budget": budget, "policy": name,
                             "status": result.status, "tool_calls": result.tool_calls,
                             "trace": asdict(result)["trace"], "answer": result.answer})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new JSON path under an ignored outputs directory.")
    args = parser.parse_args()
    rows = compare()
    record = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "dependencies": "Python standard library only",
        "synthetic": True, "author_review_required": True,
        "hypothesis": "Feedback avoids the eager backup call when primary evidence suffices; limits can prevent completion.",
        "configuration": {"scenarios": 4, "budgets": [0, 2, 3, 4, 6], "policies": 2,
                          "snapshot_days": 30, "seed": "none: no randomness"},
        "rows": rows,
        "interpretation_candidate": "Inspect paired paths; this rule policy can be written as a guarded workflow.",
        "limitations": "Authored cases and policy; no LLM, causal identification, timing, cost or generalization benchmark.",
    }
    serialized = json.dumps(record, indent=2)
    if args.output:
        if "outputs" not in args.output.resolve().parts:
            parser.error("--output must be inside an outputs directory (ignored by repository policy)")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(serialized + "\n")
    for row in rows:
        print(f"{row['scenario']:12} budget={row['budget']} {row['policy']:11} "
              f"{row['status']:17} calls={row['tool_calls']}")
    if args.output:
        print(f"Saved new run: {args.output}")


if __name__ == "__main__":
    main()
