"""Deterministic static/restart/partial-replan diagnostic; no timing benchmark."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import tempfile

from example import State, TOOLS, execute_plan, goal_achieved, load_checkpoint, make_plan
from from_scratch import run_controller


def compare() -> list[dict]:
    rows = []
    for name, primary, backup in (("primary", True, True), ("fallback", False, True),
                                   ("unavailable", False, False)):
        for strategy in ("static", "restart", "partial", "resumed"):
            state = State()
            if strategy in {"static", "restart"}:
                execute_plan(make_plan(primary_available=primary), TOOLS, state)
                calls = state.calls
                if strategy == "restart" and not goal_achieved(state):
                    state = State()
                    execute_plan(make_plan(backup=True, backup_available=backup), TOOLS, state)
                    calls += state.calls
                success = goal_achieved(state)
            else:
                if strategy == "resumed":
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "checkpoint.json"
                        run_controller(state, primary_available=primary, backup_available=backup,
                                       pause_after=1, checkpoint=path)
                        state = load_checkpoint(path)
                result = run_controller(state, primary_available=primary, backup_available=backup)
                calls, success = result["calls"], result["goal_achieved"]
            rows.append({"scenario": name, "strategy": strategy, "calls": calls, "goal_achieved": success})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = {
        "run_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "dependencies": "Python standard library only", "synthetic": True,
        "author_review_required": True,
        "hypothesis": "Partial replanning reuses extraction; a checkpoint preserves the call count after a cooperative pause.",
        "configuration": {"scenarios": 3, "strategies": 4, "max_calls": 12, "max_retries": 1,
                          "max_replans": 1, "pause_after": 1, "seed": "none: deterministic"},
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (Path(__file__), Path(__file__).with_name("example.py"),
                           Path(__file__).with_name("from_scratch.py"))},
        "rows": compare(),
        "interpretation_candidate": "One preserved extraction saves one call in the two authored recovery cases; a conditional workflow can match this policy.",
        "limitations": "Pure tools, cooperative interruption, trusted local JSON; no real crash, external effects, LLM, concurrency, latency or production evidence.",
    }
    if args.output:
        if "outputs" not in args.output.resolve().parts:
            parser.error("--output must be under an ignored outputs directory")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
    for row in record["rows"]:
        print(f"{row['scenario']:12} {row['strategy']:8} calls={row['calls']} goal={row['goal_achieved']}")


if __name__ == "__main__":
    main()
