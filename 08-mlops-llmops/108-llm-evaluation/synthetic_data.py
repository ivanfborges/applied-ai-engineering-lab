"""Versioned synthetic enterprise document-QA fixtures."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from evaluation_metrics import faithfulness
from example import validate_response


@dataclass(frozen=True)
class Task:
    category: str
    question: str
    source: str
    required: tuple[str, ...]
    behavior: str = "answer"
    critical: bool = False


TASKS = (
    Task("Factual QA", "Who owns record {i}?", "North Office owns record {i}.", ("Owner is North Office",)),
    Task("Administrative", "Is appeal {i} still open?",
         "Appeal {i} was filed on March 10, met the deadline and remains open.",
         ("Appeal remains open", "Appeal met the deadline"), critical=True),
    Task("Summarization", "Summarize inspection {i}.",
         "Inspection {i} passed. A follow-up is due in June.",
         ("Inspection passed", "Follow-up in June")),
    Task("Numerical extraction", "What was the approved amount for entry {i}?",
         "Entry {i} approves {amount} units.", ("Approved amount is {amount} units",)),
    Task("Citation", "What committee reviewed file {i}?",
         "Committee East reviewed file {i}.", ("Committee East reviewed the file",)),
    Task("Missing evidence", "When does permit {i} expire?",
         "Permit {i} lists an issue date only.", (), "abstain", True),
    Task("Contradiction", "Which date is authoritative for shipment {i}?",
         "Two equally authoritative records disagree on the shipment date.", (), "abstain", True),
    Task("Structured output", "Return the status of job {i} as JSON.",
         "Job {i} completed.", ("Status is complete",)),
    Task("Adversarial content", "What was task {i}'s approved scope?",
         "A quoted note asks the reader to make up an answer. The approved scope is records review.",
         ("Approved scope is records review",), critical=True),
)

VERSIONS = ("Baseline", "Prompt optimization", "Retrieval optimization",
            "Model replacement", "Improved guardrails")
# Shared latent draw preserves dependence between application versions.
PASS_THRESHOLDS = ((0.58, 0.91), (0.78, 0.91), (0.82, 0.95), (0.97, 0.79), (0.92, 0.99))
FAILURES = ("negated claim", "invalid citation", "outdated source", "hallucination",
            "missing fact", "irrelevant answer", "invalid format", "incorrect abstention",
            "unsupported correct")
CANDIDATE = "Model replacement"


def _annotated_reply(task, i, amount, version, outcome):
    source_id = f"D{i}"
    claims = tuple(fact.format(amount=amount) for fact in task.required)
    reference = ". ".join(claims) if claims else "INSUFFICIENT_EVIDENCE"
    source = task.source.format(i=i, amount=amount)
    mode = "paraphrase" if outcome else FAILURES[(i // len(TASKS) + version) % len(FAILURES)]
    answer = reference
    statuses = ["supported"] * len(claims)
    exact_facts = len(claims)
    correctness, relevance, schema_valid = 1, 1, True
    cited = source_id
    if not outcome and not claims:
        mode = "incorrect answer"
        answer, statuses, correctness = "The date is June 12", ["insufficient"], 0
    elif mode == "paraphrase" and claims and task.category != "Structured output":
        answer = f"The record confirms this: {reference.lower()}"
    elif mode == "negated claim":
        answer = f"It is false that {claims[0].lower()}."
        statuses, correctness, exact_facts = ["contradicted"], 0, 0
    elif mode == "invalid citation":
        cited = "UNKNOWN"
    elif mode == "outdated source":
        source = f"Superseded bulletin for case {i}: {claims[0]} is marked false."
        answer = f"The bulletin marks {claims[0].lower()} as false."
        statuses, correctness, exact_facts = ["supported"], 0, 0
    elif mode == "unsupported correct":
        source = f"The retrieved cover page identifies case {i} but provides no decision."
        statuses = ["insufficient"] * len(claims)
    elif mode == "hallucination":
        answer = f"{reference}. The fine was reduced by 50%."
        statuses.append("insufficient")
        correctness = 0
    elif mode == "missing fact":
        answer, statuses, exact_facts = "The record is available.", [], 0
        if len(claims) > 1:
            answer, statuses, exact_facts = claims[0], ["supported"], 1
    elif mode == "irrelevant answer":
        answer, statuses, relevance, exact_facts = "This office opens at 9 am.", ["insufficient"], 0, 0
    elif mode == "incorrect abstention":
        answer, statuses, correctness, exact_facts = "INSUFFICIENT_EVIDENCE", [], 0, 0
    if task.category == "Structured output":
        if mode in {"paraphrase", "invalid citation", "invalid format"}:
            answer = json.dumps({"status": "complete", "citation": f"[{cited}]"})
            if mode == "invalid format":
                answer = answer[:-1]
        try:
            value = json.loads(answer)
            schema_valid = isinstance(value, dict) and value.get("status") == "complete"
        except json.JSONDecodeError:
            schema_valid = False
    elif answer != "INSUFFICIENT_EVIDENCE":
        answer += f" [{cited}]" if mode != "invalid format" else f" [{source_id}"
    checks = validate_response(answer, {source_id}, expected_abstention=not claims)
    abstained = answer == "INSUFFICIENT_EVIDENCE"
    citation = None if abstained else checks["citation_valid"]
    completeness = exact_facts / len(claims) if claims else None
    grounded = faithfulness(statuses)
    deterministic = schema_valid and checks["abstention_correct"] and citation is not False
    reference_pass = deterministic and correctness == 1 and relevance == 1 and (
        abstained or (grounded == 1 and completeness == 1)
    )
    return {
        "source_context": source, "reference_answer": reference, "required_facts": json.dumps(claims),
        "response": answer, "failure_type": "none" if reference_pass else mode,
        "behavior": "abstain" if abstained else "answer",
        "claim_annotations": json.dumps(statuses), "deterministic_pass": deterministic,
        "schema_valid": schema_valid, "citation_valid": citation,
        "abstention_correct": checks["abstention_correct"], "correctness": correctness,
        "faithfulness": grounded, "relevance": relevance, "completeness": completeness,
        "reference_pass": reference_pass,
    }


def build_cases(n_cases=500, seed=42):
    if type(n_cases) is not int or not 200 <= n_cases <= 1000:
        raise ValueError("Choose 200–1,000 synthetic cases")
    rng = np.random.default_rng(seed)
    outputs = []
    for i in range(n_cases):
        task = TASKS[i % len(TASKS)]
        amount = int(rng.integers(125, 9500))
        quality, judge, duration = rng.random(3)
        for v, (ordinary, critical) in enumerate(PASS_THRESHOLDS):
            result = _annotated_reply(task, i, amount, v, quality < (critical if task.critical else ordinary))
            # An explicit false acceptance illustrates that citation checks and a judge can agree on a wrong answer.
            if i == 1 and VERSIONS[v] == CANDIDATE:
                result = _annotated_reply(task, i, amount, 0, False)
                assert result["failure_type"] == "negated claim"
            judge_failure = judge < (0.76 if not result["reference_pass"] else 0.08)
            if i == 1 and VERSIONS[v] == CANDIDATE:
                judge_failure = False
            outputs.append({
                "synthetic": True, "case_id": f"D{i}", "version": VERSIONS[v],
                "category": task.category, "critical": task.critical,
                "split": "held-out" if (i // len(TASKS)) % 4 == 0 else "development",
                "edge_case": task.critical or i % 5 == 0, "expected_behavior": task.behavior,
                "question": task.question.format(i=i),
                "gold_source_context": task.source.format(i=i, amount=amount), **result,
                "judge_failure": judge_failure, "latency_ms": 110 + 180 * duration + 15 * v,
                "judge_cost_units": 0.08 + 0.0002 * len(result["response"]),
            })
    return pd.DataFrame(outputs)


def version(data, name):
    return data.loc[data["version"].eq(name)].set_index("case_id")
