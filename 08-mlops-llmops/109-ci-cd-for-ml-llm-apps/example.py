"""Local release checks for a deterministic synthetic document QA fixture."""

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import TypeGuard, TypedDict

MIN_QUALITY = Fraction(9, 10)
REGRESSION_TOLERANCE = Fraction(1, 50)
CANDIDATES = ("healthy", "regressed")


class Response(TypedDict):
    answer: str
    source: str | None


ABSTENTION: Response = {"answer": "Insufficient evidence", "source": None}
KNOWLEDGE_BASE = {
    f"policy-{number:02d}": (f"{number * 10} days", f"doc-{number:02d}")
    for number in range(1, 11)
}
GOLDEN_CASES = {
    **KNOWLEDGE_BASE,
    "unknown-01": (ABSTENTION["answer"], ABSTENTION["source"]),
    "unknown-02": (ABSTENTION["answer"], ABSTENTION["source"]),
}
OVERRIDES: dict[str, dict[str, Response]] = {
    "stable": {"policy-10": {"answer": "90 days", "source": "doc-10"}},
    "healthy": {},
    "regressed": {
        "policy-07": {"answer": "60 days", "source": "doc-07"},
        "policy-08": {"answer": "90 days", "source": "doc-08"},
        "policy-10": {"answer": "90 days", "source": "doc-10"},
        "unknown-01": {"answer": "30 days", "source": "doc-03"},
    },
}


def normalize(answer: str) -> str:
    return " ".join(answer.casefold().split())


def valid_schema(response: object) -> TypeGuard[Response]:
    if not isinstance(response, dict) or response.keys() != {"answer", "source"}:
        return False
    answer, source = response["answer"], response["source"]
    return (
        isinstance(answer, str)
        and bool(answer.strip())
        and (source is None or (isinstance(source, str) and bool(source.strip())))
    )


def generate(question: str, evidence: tuple[str, str] | None, version: str) -> Response:
    override = OVERRIDES[version].get(question)
    if override is not None:
        return override.copy()
    if evidence is None:
        return ABSTENTION.copy()
    answer, source = evidence
    return {"answer": answer, "source": source}


def answer_question(question: str, version: str) -> Response:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if version not in OVERRIDES:
        raise ValueError(f"unknown application version: {version}")
    return generate(question, KNOWLEDGE_BASE.get(question), version)


def functional_checks(version: str) -> dict[str, bool]:
    return {
        "retrieval_generation_integration": answer_question("policy-01", version)
        == {"answer": "10 days", "source": "doc-01"},
        "missing_evidence_integration": answer_question("unknown-02", version) == ABSTENTION,
        "in_process_smoke": valid_schema(answer_question("policy-02", version)),
    }


@dataclass(frozen=True)
class Evaluation:
    case_count: int
    failed_cases: tuple[str, ...]
    invalid_responses: tuple[str, ...]
    critical_failures: tuple[str, ...]

    @property
    def quality(self) -> Fraction:
        return Fraction(self.case_count - len(self.failed_cases), self.case_count)

    def report(self) -> dict[str, object]:
        return {
            "cases": self.case_count,
            "correct": self.case_count - len(self.failed_cases),
            "quality": float(self.quality),
            "failed_cases": self.failed_cases,
            "invalid_responses": self.invalid_responses,
            "critical_failures": self.critical_failures,
        }


def evaluate(version: str) -> Evaluation:
    failed_cases = []
    invalid_responses = []
    critical_failures = []
    for question, (expected_answer, expected_source) in GOLDEN_CASES.items():
        response = answer_question(question, version)
        if valid_schema(response):
            correct = (
                normalize(response["answer"]) == normalize(expected_answer)
                and response["source"] == expected_source
            )
        else:
            invalid_responses.append(question)
            correct = False
        if not correct:
            failed_cases.append(question)
            if expected_source is None:
                critical_failures.append(question)
    return Evaluation(
        len(GOLDEN_CASES), tuple(failed_cases), tuple(invalid_responses), tuple(critical_failures)
    )


def release_gates(baseline: Evaluation, candidate: Evaluation) -> dict[str, bool]:
    return {
        "response_contract": not candidate.invalid_responses,
        "minimum_quality": candidate.quality >= MIN_QUALITY,
        "point_non_regression": candidate.quality - baseline.quality >= -REGRESSION_TOLERANCE,
        "zero_critical_failures": not candidate.critical_failures,
    }


def release_report(candidate: str) -> dict[str, object]:
    if candidate not in CANDIDATES:
        raise ValueError(f"unknown candidate: {candidate}")
    checks = functional_checks(candidate)
    report: dict[str, object] = {
        "synthetic": True,
        "baseline_version": "stable",
        "candidate_version": candidate,
        "functional_checks": checks,
        "eligible": False,
    }
    if not all(checks.values()):
        return report

    baseline = evaluate("stable")
    result = evaluate(candidate)
    gates = release_gates(baseline, result)
    report.update(
        baseline=baseline.report(),
        candidate=result.report(),
        delta=float(result.quality - baseline.quality),
        minimum_quality=float(MIN_QUALITY),
        regression_tolerance=float(REGRESSION_TOLERANCE),
        evaluation_gates=gates,
        eligible=all(gates.values()),
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=CANDIDATES, default="healthy")
    args = parser.parse_args()
    report = release_report(args.candidate)
    print(json.dumps(report, indent=2))
    return 0 if report["eligible"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
