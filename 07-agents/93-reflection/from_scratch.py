"""Educational bounded revision controller for pure JSON candidates."""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import json
import math


Candidate = dict[str, object]


@dataclass(frozen=True)
class Feedback:
    score: float
    defects: tuple[str, ...]
    mandatory_ok: bool

    def __post_init__(self):
        if (type(self.score) not in (int, float) or not math.isfinite(self.score)
                or not 0 <= self.score <= 1):
            raise ValueError("score must be finite and between zero and one")
        if type(self.mandatory_ok) is not bool:
            raise ValueError("mandatory_ok must be a boolean")
        if (not isinstance(self.defects, tuple)
                or any(not isinstance(item, str) or not item for item in self.defects)):
            raise ValueError("defects must be a tuple of nonempty strings")


def fingerprint(candidate: Candidate) -> str:
    """Canonicalize JSON objects, rejecting lossy/non-JSON values."""
    def check(value):
        if value is None or type(value) in (str, bool, int):
            return
        if type(value) is float and math.isfinite(value):
            return
        if type(value) is list:
            for item in value:
                check(item)
            return
        if type(value) is dict and all(type(key) is str for key in value):
            for item in value.values():
                check(item)
            return
        raise ValueError("candidates must contain finite JSON values with string keys")

    if type(candidate) is not dict:
        raise ValueError("candidate must be a JSON object")
    check(candidate)
    return json.dumps(candidate, sort_keys=True, separators=(",", ":"), allow_nan=False)


def run_controller(
    initial: Candidate,
    evaluator: Callable[[Candidate], Feedback],
    reviser: Callable[[Candidate, Feedback], Candidate],
    *,
    max_revisions: int = 5,
    patience: int | None = 2,
    min_delta: float = 0.01,
    threshold: float = 1.0,
    detect_cycles: bool = True,
) -> dict:
    """Evaluate initially, then perform at most max_revisions revisions.

    Callbacks receive copies. Unexpected callback failures propagate rather than
    being converted into acceptance or retried as transient errors.
    """
    if type(max_revisions) is not int or max_revisions < 0:
        raise ValueError("max_revisions must be a nonnegative integer")
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("patience must be a positive integer or None")
    for name, value in (("min_delta", min_delta), ("threshold", threshold)):
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not 0 <= value <= 1):
            raise ValueError(f"{name} must be finite and between zero and one")
    if type(detect_cycles) is not bool:
        raise ValueError("detect_cycles must be a boolean")
    fingerprint(initial)
    candidate = deepcopy(initial)
    best_candidate, best_score = None, -1.0
    seen, history = set(), []
    stagnant = 0

    for revision in range(max_revisions + 1):
        signature = fingerprint(candidate)
        feedback = evaluator(deepcopy(candidate))
        if not isinstance(feedback, Feedback):
            raise ValueError("evaluator must return Feedback")
        previous_best = best_score
        if feedback.score > best_score:
            best_candidate, best_score = deepcopy(candidate), feedback.score
        if revision:
            stagnant = 0 if feedback.score - previous_best > min_delta else stagnant + 1
        accepted = feedback.mandatory_ok and feedback.score >= threshold
        history.append({
            "revision": revision, "candidate": deepcopy(candidate),
            "score": feedback.score, "defects": list(feedback.defects),
            "mandatory_ok": feedback.mandatory_ok,
        })
        # Acceptance precedes stopping rules, including the last allowed revision.
        if accepted:
            status = "accepted"
        elif detect_cycles and signature in seen:
            status = "cycle_detected"
        elif revision == max_revisions:
            status = "revision_budget_exhausted"
        elif patience is not None and stagnant >= patience:
            status = "stagnated"
        else:
            seen.add(signature)
            candidate = deepcopy(reviser(deepcopy(candidate), feedback))
            continue
        return {
            "status": status, "accepted": accepted,
            "accepted_candidate": deepcopy(candidate) if accepted else None,
            "last_candidate": deepcopy(candidate),
            "best_candidate": best_candidate, "best_score": best_score,
            "revisions": revision, "evaluations": len(history), "history": history,
        }
    raise AssertionError("unreachable")


def correctness_trajectory(p0: float, correction: float, regression: float,
                           steps: int) -> list[float]:
    """Exact binary-state model, not an estimate of any LLM's performance."""
    for value in (p0, correction, regression):
        if (type(value) not in (int, float) or not math.isfinite(value)
                or not 0 <= value <= 1):
            raise ValueError("probabilities must be finite and between zero and one")
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    values = [p0]
    for _ in range(steps):
        p = values[-1]
        values.append((1 - p) * correction + p * (1 - regression))
    return values


if __name__ == "__main__":
    from example import run_examples

    print(json.dumps(run_examples(controlled=True), indent=2))
