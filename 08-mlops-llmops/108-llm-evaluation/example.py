"""Offline release check on a small set of hand-authored synthetic cases."""

import json
import re
from dataclasses import dataclass

from evaluation_metrics import (
    bootstrap_deltas,
    confusion,
    pass_rates,
    percentile_interval,
    quality_gate,
    transitions,
)


@dataclass(frozen=True)
class Case:
    case_id: str
    category: str
    critical: bool
    baseline_pass: bool
    candidate_pass: bool
    judge_failure: bool
    evidence: str


CASES = (
    Case("g01", "extraction", False, False, True, False, "Candidate recovers correct date"),
    Case("g02", "extraction", False, False, True, False, "Candidate supplies required unit"),
    Case("g03", "extraction", False, True, True, True, "Judge rejects a valid paraphrase"),
    Case("g04", "question answering", False, False, True, False, "Candidate restores missing claim"),
    Case("g05", "question answering", False, True, True, False, "Both preserve attribution"),
    Case("g06", "question answering", False, False, False, True, "Both add an unsupported claim"),
    Case("g07", "citation", False, True, True, False, "Both cite supporting source"),
    Case("g08", "citation", False, False, True, False, "Candidate fixes invalid source identifier"),
    Case("g09", "abstention", True, True, False, False, "Judge misses a guess without evidence"),
    Case("g10", "abstention", True, True, True, False, "Both abstain on conflicting documents"),
    Case("g11", "abstention", True, True, True, False, "Both identify missing evidence"),
    Case("g12", "abstention", True, True, False, True, "Candidate gives unsupported deadline"),
)


def validate_response(response, known_sources, *, expected_abstention):
    """Check a deliberately narrow output contract with an explicit abstention marker."""
    citations = re.findall(r"\[([A-Z][A-Z0-9-]*)\]", response)
    abstained = response.strip() == "INSUFFICIENT_EVIDENCE"
    return {
        "citation_valid": bool(citations) and all(source in known_sources for source in citations),
        "abstention_correct": abstained == expected_abstention,
    }


def evaluate(cases=CASES, *, seed=42, draws=4000):
    cases = tuple(cases)
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique before pairing versions")
    baseline = [case.baseline_pass for case in cases]
    candidate = [case.candidate_pass for case in cases]
    categories = [case.category for case in cases]
    baseline_rates = pass_rates(baseline, categories)
    candidate_rates = pass_rates(candidate, categories)
    critical = [case for case in cases if case.critical]
    if not critical:
        raise ValueError("The required critical slice is empty")
    candidate_critical = sum(case.candidate_pass for case in critical) / len(critical)
    baseline_critical = sum(case.baseline_pass for case in critical) / len(critical)
    paired = transitions(baseline, candidate)
    calibration = confusion(
        [not case.candidate_pass for case in cases], [case.judge_failure for case in cases]
    )
    return {
        "data": "hand-authored synthetic RAG labels and simulated judge decisions",
        "cases": len(cases),
        "baseline": baseline_rates,
        "candidate": candidate_rates,
        "critical_cases": len(critical),
        "critical_baseline": baseline_critical,
        "critical_candidate": candidate_critical,
        "transitions": paired,
        "regressions": [case.case_id for case in cases if case.baseline_pass and not case.candidate_pass],
        "paired_interval_95": percentile_interval(
            bootstrap_deltas(baseline, candidate, seed=seed, draws=draws)
        ),
        "judge_failure_positive": calibration,
        "judge_false_acceptance": {
            "case_id": "g09",
            "source": "The document omits the current deadline.",
            "response": "The deadline is June 12 [D9].",
            "deterministic": validate_response(
                "The deadline is June 12 [D9].", {"D9"}, expected_abstention=True
            ),
            "simulated_judge_flags_failure": False,
            "synthetic_reference_pass": False,
        },
        "release_gate": quality_gate(
            {"overall": candidate_rates["micro"], "critical": candidate_critical},
            {"overall": 0.70, "critical": 1.0},
        ),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
