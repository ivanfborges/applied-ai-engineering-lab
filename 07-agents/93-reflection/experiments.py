"""Dated deterministic diagnostics; operation counts, not latency or cost."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

from example import INITIAL, SOURCE, STRATEGIES, evaluate, make_reviser
from from_scratch import Feedback, correctness_trajectory, run_controller


def compare() -> list[dict]:
    rows = []
    for initial_name, initial in (("two_defects", INITIAL), ("valid", SOURCE.expected())):
        for controlled in (False, True):
            for strategy in STRATEGIES:
                result = run_controller(
                    initial, evaluate, make_reviser(strategy), max_revisions=5,
                    patience=2 if controlled else None, detect_cycles=controlled,
                )
                rows.append({"initial": initial_name, "controlled": controlled,
                             "strategy": strategy, **result})
    return rows


def weak_gate(candidate) -> Feedback:
    """Deliberately incomplete: arithmetic consistency cannot prove extraction fidelity."""
    ok = candidate["total_cents"] == candidate["quantity"] * candidate["unit_price_cents"]
    return Feedback(float(ok), () if ok else ("total_cents",), ok)


def evaluator_blind_spot() -> list[dict]:
    candidate = {**SOURCE.expected(), "quantity": 99, "total_cents": 1188000}
    rows = []
    for name, gate in (("arithmetic_only", weak_gate), ("source_bound", evaluate)):
        result = run_controller(candidate, gate, make_reviser("guided"), max_revisions=0)
        rows.append({"gate": name, "accepted": result["accepted"],
                     "source_correct": evaluate(candidate).mandatory_ok, **result})
    return rows


def make_record() -> dict:
    root = Path(__file__).resolve().parent
    return {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "dependencies": "Python standard library only", "synthetic": True,
        "author_review_required": True,
        "hypothesis": "Actionable repair can resolve the fixture; cycle controls save repeated work but cannot repair an incomplete acceptance gate.",
        "configuration": {"max_revisions": 5, "controlled_patience": 2,
                          "min_delta": 0.01, "threshold": 1.0,
                          "seed": "none: deterministic", "comparison_rows": 12,
                          "blind_spot_rows": 2, "blind_spot_max_revisions": 0},
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                          for name in ("example.py", "from_scratch.py", "experiments.py")},
        "comparison": compare(), "evaluator_blind_spot": evaluator_blind_spot(),
        "binary_model": {"p0": 0.9, "correction": 0.2, "regression": 0.3,
                         "steps": 5, "probabilities": correctness_trajectory(0.9, 0.2, 0.3, 5)},
        "interpretation_candidate": "Stopping saves revisions in authored failing policies; source verification remains necessary. Forced revision can degrade correctness in the assumed binary model.",
        "limitations": "One known-source synthetic invoice, handwritten repairs and an exact probability recurrence. Audit uses privileged source fields. No LLM, learned critic, held-out tasks, stochastic trials, measured latency, tokens or monetary cost.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        allowed = Path(__file__).resolve().parent / "outputs"
        if not args.output.resolve().is_relative_to(allowed.resolve()):
            parser.error("--output must be inside this topic's ignored outputs directory")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation preserves earlier dated records.
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(make_record(), handle, indent=2, allow_nan=False)
        print(f"Saved synthetic diagnostic: {args.output}")
    else:
        print(json.dumps(make_record(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
