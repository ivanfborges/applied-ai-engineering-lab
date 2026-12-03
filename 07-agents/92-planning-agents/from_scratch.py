"""One observation-triggered replan; checkpoint the active strategy and counters."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from example import (State, TOOLS, execute_plan, goal_achieved, load_checkpoint,
                     make_plan, natural, save_checkpoint)


def run_controller(state: State | None = None, *, max_calls: int = 12,
                   max_replans: int = 1, max_retries: int = 1,
                   primary_available: bool = False, backup_available: bool = True,
                   fail_first: int = 0, pause_after: int | None = None,
                   checkpoint: Path | None = None) -> dict:
    natural(max_replans, "max_replans")
    if pause_after is not None:
        natural(pause_after, "pause_after")
    state = State() if state is None else state
    if state.replans > 1:
        raise ValueError("this controller supports only one recovery strategy")
    save = None if checkpoint is None else lambda current: save_checkpoint(checkpoint, current)
    started = state.calls
    while True:
        plan = make_plan(backup=state.replans == 1, primary_available=primary_available,
                         backup_available=backup_available, fail_first=fail_first)
        remaining = None if pause_after is None else max(0, pause_after - (state.calls - started))
        execution = execute_plan(plan, TOOLS, state, max_calls=max_calls,
                                 max_retries=max_retries, pause_after=remaining, checkpoint=save)
        if execution in {"paused", "budget_exhausted"}:
            status = execution
            break
        if execution == "completed" and goal_achieved(state):
            status = "succeeded"
            break
        if state.replans >= min(max_replans, 1):
            status = "goal_unsatisfied" if execution == "completed" else execution
            break
        if state.calls >= max_calls:
            status = "budget_exhausted"
            break
        # Retry handles a transient call; this replaces the evidence-source strategy.
        state.replans += 1
        if save:
            save(state)
    if save:
        save(state)
    return {"status": status, "goal_achieved": status == "succeeded", "calls": state.calls,
            "replans": state.replans, "state": asdict(state)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-calls", type=int, default=12)
    parser.add_argument("--max-replans", type=int, default=1)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--pause-after", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--primary-available", action="store_true")
    parser.add_argument("--backup-unavailable", action="store_true")
    parser.add_argument("--fail-first", type=int, default=0)
    args = parser.parse_args()
    if args.resume and args.checkpoint is None:
        parser.error("--resume requires --checkpoint")
    if args.checkpoint is not None:
        if "outputs" not in args.checkpoint.resolve().parts:
            parser.error("checkpoint must be under an ignored outputs directory")
        if args.checkpoint.exists() and not args.resume:
            parser.error("checkpoint exists; use --resume or a new path")
    try:
        state = load_checkpoint(args.checkpoint) if args.resume else None
        result = run_controller(state, max_calls=args.max_calls, max_replans=args.max_replans,
                                max_retries=args.max_retries, pause_after=args.pause_after,
                                checkpoint=args.checkpoint, primary_available=args.primary_available,
                                backup_available=not args.backup_unavailable, fail_first=args.fail_first)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
