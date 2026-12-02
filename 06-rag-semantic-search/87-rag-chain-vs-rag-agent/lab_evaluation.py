"""Independent synthetic answer keys, scoring, experiment grids and error injection."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import itertools
import json

import numpy as np
import pandas as pd

from simulation import ARCHITECTURES, Backend, Config, corpus, run

# Independently authored evidence annotations; runtime simulation never imports these.
SUPPORT = {"H01": {"vacation_days": "30"}, "H02": {"rollover_days": "5"},
           "H03": {"remote_days": "3"}, "H04": {"reimbursement": "manager"},
           "H05": {"parental_days": "90"}, "H06": {"benefits": "dental"},
           "R11": {"discount_pct": "10"}, "R12": {"revenue_pct": "-8"},
           "R13": {"exception_approver": "director"}, "N02": {"vacation_days": "30"}}
CONFLICTING_SUPPORT = {"C01": {"vacation_days": "20"}}
EVALUATION_POLICY = "all-disputed-requirements-v2"
CASES = (
    {"id": "greeting", "category": "greeting", "question": "Hello!", "facts": {}},
    {"id": "greeting2", "category": "greeting", "question": "Good morning", "facts": {}},
    {"id": "simple", "category": "single", "question": "What is the vacation allowance?", "facts": {"vacation_days": "30"}},
    {"id": "remote", "category": "single", "question": "How many remote work days are allowed?", "facts": {"remote_days": "3"}},
    {"id": "benefits", "category": "single", "question": "What employee benefits are included?", "facts": {"benefits": "dental"}},
    {"id": "multi", "category": "multi", "question": "What are the vacation allowance and rollover limits?",
     "facts": {"vacation_days": "30", "rollover_days": "5"}},
    {"id": "multi2", "category": "multi", "question": "Describe parental leave and expense reimbursement.",
     "facts": {"parental_days": "90", "reimbursement": "manager"}},
    {"id": "multihop", "category": "multihop", "question": "Starting at R11 trace the regional renewals discount, revenue change and exception approval.",
     "facts": {"discount_pct": "10", "revenue_pct": "-8", "exception_approver": "director"}},
    {"id": "multihop2", "category": "multihop", "question": "Starting at R12 trace regional revenue change and exception approval.",
     "facts": {"revenue_pct": "-8", "exception_approver": "director"}},
    {"id": "conflict", "category": "conflict", "question": "Compare both current sources for the disputed vacation allowance.",
     "facts": {"vacation_days": "30"}},
    {"id": "unsupported", "category": "unsupported", "question": "What is the salary policy?", "facts": {"salary": "unknown"}},
    {"id": "mixed", "category": "unsupported", "question": "What are vacation allowance and salary rules?",
     "facts": {"vacation_days": "30", "salary": "unknown"}},
)


def fact_metrics(ids: list[str], facts: dict) -> dict:
    supported = {key for doc_id in set(ids) for key, value in SUPPORT.get(doc_id, {}).items()
                 if facts.get(key) == value}
    relevant = {doc_id for doc_id in set(ids) if any(facts.get(key) == value
                for key, value in SUPPORT.get(doc_id, {}).items())}
    canonical = {"N02": "H01"}
    needed = {canonical.get(doc_id, doc_id) for doc_id, claims in SUPPORT.items()
              if any(facts.get(key) == value for key, value in claims.items())}
    found = {canonical.get(doc_id, doc_id) for doc_id in relevant}
    return {"fact_coverage": len(supported)/len(facts) if facts else None,
            "evidence_recall": len(found)/len(needed) if needed else None,
            "evidence_precision": len(relevant)/len(set(ids)) if ids else None,
            "supported_facts": sorted(supported), "missing_facts": sorted(set(facts)-supported)}


def score(result: dict, case: dict, backend: Backend, conflicts: bool) -> dict:
    metrics = fact_metrics(result["evidence_ids"], case["facts"])
    disputed = {key for doc_id, claims in CONFLICTING_SUPPORT.items()
                if conflicts and doc_id in backend.by_id for key, value in claims.items()
                if key in case["facts"] and case["facts"][key] != value}
    # Evaluate against all independently annotated current sources, not just
    # those a controller happened to retrieve. No labels enter runtime policy.
    must_abstain = case["category"] == "unsupported" or bool(disputed)
    if case["category"] == "greeting":
        success = result["status"] == "greeting"
    elif must_abstain:
        success = result["status"] == "abstain"
    else:
        success = result["status"] == "answer" and metrics["fact_coverage"] == 1
    returned = [doc_id for event in result["trace"] for doc_id in event["retrieved_ids"]]
    contents = [backend.by_id[doc_id].content for doc_id in returned]
    duplicate_rate = (len(contents)-len(set(contents)))/len(contents) if contents else 0
    return {**metrics, "task_success": int(success), "abstention_expected": int(must_abstain),
            "disputed_required_facts": sorted(disputed),
            "appropriate_abstention": int(result["status"] == "abstain") if must_abstain else None,
            "duplicate_rate": duplicate_rate,
            "controller_error_rate": result["controller_errors"]/result["controller_decisions"]
            if result["controller_decisions"] else None,
            "budget_exhaustion": int(result["termination_reason"] in {"retrieval_budget", "step_budget"})}


def experiment(seed=42, quick=False) -> tuple[pd.DataFrame, list[dict]]:
    records, traces = [], []
    variants = [(False, False)] if quick else list(itertools.product((False, True), repeat=2))
    for noise, conflicts in variants:
        backend = Backend(corpus(noise, conflicts))
        for case in CASES:
            for architecture, k, budget in itertools.product(ARCHITECTURES, (1, 2, 4), (1, 2, 4)):
                reliabilities = (1.0, 0.85) if architecture == "Adaptive" else (1.0,)
                for reliability in reliabilities:
                    config = Config(architecture, k, budget, 4, reliability=reliability, seed=seed)
                    result = run(case["question"], backend, config)
                    run_id = f"run_{len(records):05}"
                    traces.append({"run_id": run_id, "case_id": case["id"], **result})
                    row = {"run_id": run_id, "case_id": case["id"], "category": case["category"],
                           **asdict(config), "noise": noise, "conflicts_enabled": conflicts,
                           **score(result, case, backend, conflicts),
                           **{key: result[key] for key in ("status", "termination_reason", "retrieval_calls",
                               "returned_documents", "controller_decisions", "controller_errors", "local_ms", "modeled_ms")}}
                    # Assumptions, not billing or measured production latency.
                    row["modeled_cost"] = 0.0002*result["retrieval_calls"] + 0.002*result["controller_decisions"] + (0.004 if result["status"] == "answer" else 0)
                    row["modeled_risk"] = 1 - reliability**max(1, result["controller_decisions"]) if architecture == "Adaptive" else 0
                    records.append(row)
    return pd.DataFrame(records), traces


def failure_experiment(seed=42, repetitions=60) -> tuple[pd.DataFrame, list[dict]]:
    backend = Backend(corpus())
    rows, traces = [], []
    case = next(case for case in CASES if case["id"] == "multihop")
    for recovery, reliability in itertools.product((False, True), (0.8, 0.9, 0.95, 0.99, 1.0)):
        for rep in range(repetitions):
            config = Config(reliability=reliability, recovery=recovery, seed=seed+rep)
            result = run(case["question"], backend, config)
            metrics = score(result, case, backend, False)
            rows.append({"recovery": recovery, "reliability": reliability, "replicate": rep,
                         "seed": seed+rep, "task_success": metrics["task_success"],
                         "controller_errors": result["controller_errors"],
                         "termination_reason": result["termination_reason"], "local_ms": result["local_ms"]})
            traces.append({"recovery": recovery, "reliability": reliability, "replicate": rep, **result})
    return pd.DataFrame(rows), traces


def deterministic_digest(traces: list[dict]) -> str:
    """Exclude actual clock timings; hash mechanics, including all selected actions."""
    def strip(value):
        if isinstance(value, dict):
            return {key: strip(item) for key, item in value.items() if not key.startswith("local_")}
        if isinstance(value, list):
            return [strip(item) for item in value]
        return value
    return hashlib.sha256(json.dumps(strip(traces), sort_keys=True).encode()).hexdigest()
