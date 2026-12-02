"""Offline orchestration diagnostic; synthetic labels and rules replace an LLM."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from typing import Callable

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class Document:
    id: str
    topic: str
    text: str


DOCUMENTS = (
    Document("D1", "vacation allowance", "Employees receive 30 vacation days annually."),
    Document("D2", "rollover", "Vacation rollover allows up to 5 unused days."),
    Document("D3", "remote work", "Employees may work remotely three days per week."),
    Document("D4", "reimbursement", "Expense reimbursement requires managerial approval."),
)


@dataclass(frozen=True)
class Request:
    id: str
    question: str
    required: tuple[str, ...]
    greeting: bool = False

    def __post_init__(self):
        if not self.id.strip() or not self.question.strip():
            raise ValueError("Request ID and question must be nonempty.")
        if any(not topic.strip() for topic in self.required):
            raise ValueError("Required topics must be nonempty.")
        if len(set(self.required)) != len(self.required):
            raise ValueError("Required topics must be unique.")
        if self.greeting and self.required:
            raise ValueError("A greeting cannot require external facts.")


# These requirements are authored oracle inputs, shared by every strategy.
REQUESTS = (
    Request("greeting", "Hello!", (), True),
    Request("single", "What is the vacation allowance?", ("vacation allowance",)),
    Request("multi", "What is the vacation allowance and rollover policy?",
            ("vacation allowance", "rollover")),
    Request("unsupported", "What is the salary policy?", ("salary",)),
    Request("mixed", "What are the vacation allowance and salary policies?",
            ("vacation allowance", "salary")),
)


def integer_limit(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


class Retriever:
    """Document-fitted, L2-normalized TF-IDF; positive scores only, stable ID ties."""

    def __init__(self, documents: tuple[Document, ...] = DOCUMENTS):
        if not documents or len({doc.id for doc in documents}) != len(documents):
            raise ValueError("Provide documents with unique IDs.")
        if any(not doc.id.strip() or not doc.topic.strip() or not doc.text.strip()
               for doc in documents):
            raise ValueError("Document IDs, topics and texts must be nonempty.")
        self.documents = tuple(sorted(documents, key=lambda doc: doc.id))
        self.vectorizer = TfidfVectorizer(stop_words="english", norm="l2")
        self.matrix = self.vectorizer.fit_transform(
            [f"{doc.topic} {doc.text}" for doc in self.documents]
        )

    def search(self, query: str, k: int = 1) -> tuple[Document, ...]:
        integer_limit(k, "k", 1)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a nonempty string.")
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), self.documents[i].id))
        return tuple(self.documents[i] for i in order[:k] if scores[i] > 0)


@dataclass(frozen=True)
class State:
    evidence: tuple[Document, ...] = ()
    queries: tuple[str, ...] = ()


@dataclass(frozen=True)
class Action:
    kind: str
    query: str = ""


def missing_topics(request: Request, evidence: tuple[Document, ...]) -> tuple[str, ...]:
    covered = {doc.topic for doc in evidence}
    return tuple(topic for topic in request.required if topic not in covered)


def decide(request: Request, state: State) -> Action:
    """Handwritten policy, not model reasoning or a semantic evidence check."""
    if request.greeting:
        return Action("answer")
    if not request.required:
        return Action("abstain")
    missing = missing_topics(request, state.evidence)
    if not missing:
        return Action("answer")
    return Action("search", request.question if not state.queries else missing[0])


def finish(request: Request, state: State, reason: str, trace: list[dict]) -> dict:
    missing = missing_topics(request, state.evidence)
    complete = bool(request.required) and not missing
    status = "greeting" if request.greeting else "covered" if complete else "abstain"
    if reason == "policy_abstain":
        status = "abstain"
    if status == "greeting":
        response = "Hello! Ask a question about the synthetic policies."
    elif status == "covered":
        response = "\n".join(f"[{doc.id}] {doc.text}" for doc in state.evidence
                             if doc.topic in request.required)
    else:
        response = "Abstain: evidence is incomplete, requirements are unknown, or policy declined."
    trace.append({"action": "finish", "status": status, "reason": reason})
    relevant = sum(doc.topic in request.required for doc in state.evidence)
    return {
        "request_id": request.id, "status": status, "reason": reason,
        "required_topics": request.required, "missing_topics": missing,
        "topic_coverage": (len(request.required) - len(missing)) / len(request.required)
        if request.required else None,
        "retrieval_calls": len(state.queries), "unique_documents": len(state.evidence),
        "topic_precision": relevant / len(state.evidence) if state.evidence else None,
        "evidence": [asdict(doc) for doc in state.evidence], "response": response,
        "trace": trace,
    }


def run_chain(request: Request, retriever: Retriever, *, k: int = 1,
              route_greeting: bool = False) -> dict:
    integer_limit(k, "k", 1)
    if route_greeting and request.greeting:
        return finish(request, State(), "fixed_greeting_route", [])
    docs = retriever.search(request.question, k)
    state = State(docs, (request.question,))
    trace = [{"action": "search", "query": request.question, "ids": [d.id for d in docs]}]
    return finish(request, state, "fixed_path_complete", trace)


def run_adaptive(request: Request, retriever: Retriever, *, k: int = 1,
                 max_calls: int = 2,
                 policy: Callable[[Request, State], Action] = decide) -> dict:
    integer_limit(k, "k", 1)
    integer_limit(max_calls, "max_calls")
    state = State()
    trace: list[dict] = []
    # One terminal decision may follow the last permitted retrieval call.
    for _ in range(max_calls + 1):
        action = policy(request, state)
        if not isinstance(action, Action) or action.kind not in {"search", "answer", "abstain"}:
            raise ValueError("Policy must return an Action: search, answer or abstain.")
        if action.kind != "search":
            trace.append({"action": action.kind})
            reason = "policy_abstain" if action.kind == "abstain" else "policy_answer"
            if action.kind == "answer" and not request.greeting and (
                    not request.required or missing_topics(request, state.evidence)):
                reason = "premature_answer_blocked"
            return finish(request, state, reason, trace)
        if not isinstance(action.query, str) or not action.query.strip():
            raise ValueError("Search actions require a nonempty string query.")
        normalized = " ".join(action.query.lower().split())
        if normalized in state.queries:
            return finish(request, state, "repeated_query", trace)
        if len(state.queries) >= max_calls:
            return finish(request, state, "budget_exhausted", trace)
        docs = retriever.search(action.query, k)
        previous_ids = {doc.id for doc in state.evidence}
        new_docs = tuple(doc for doc in docs if doc.id not in previous_ids)
        trace.append({"action": "search", "query": action.query,
                      "ids": [doc.id for doc in docs], "new_ids": [doc.id for doc in new_docs]})
        state = State(state.evidence + new_docs, state.queries + (normalized,))
        if not new_docs:
            return finish(request, state, "no_new_documents", trace)
    raise RuntimeError("Unreachable: every bounded run must terminate.")


def diagnostic() -> dict:
    retriever = Retriever()
    configurations = (
        {"name": "chain_k1", "kind": "chain", "k": 1},
        {"name": "chain_k2", "kind": "chain", "k": 2},
        {"name": "routed_chain_k2", "kind": "chain", "k": 2, "route_greeting": True},
        *({"name": f"adaptive_b{budget}", "kind": "adaptive", "k": 1, "max_calls": budget}
          for budget in (0, 1, 2, 3)),
    )
    rows = []
    for request in REQUESTS:
        for config in configurations:
            options = {key: value for key, value in config.items() if key not in {"name", "kind"}}
            runner = run_chain if config["kind"] == "chain" else run_adaptive
            rows.append({"configuration": config["name"], **runner(request, retriever, **options)})

    conflict = Document("D5", "vacation allowance", "Employees receive 20 vacation days annually.")
    conflicting = Retriever(DOCUMENTS + (conflict,))
    conflict_result = run_chain(REQUESTS[1], conflicting, k=5)
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "hypothesis": "A wider fixed retrieval can match topic coverage without adaptive calls.",
        "configuration": {"synthetic": True, "documents": [asdict(d) for d in DOCUMENTS],
                          "requests": [asdict(q) for q in REQUESTS],
                          "strategies": configurations, "seed": "not needed; no random operations",
                          "retrieval": "document-fitted L2 TF-IDF; positive scores; ID tie break"},
        "rows": rows,
        "conflict_control": {"added_document": asdict(conflict), "k": 5, "result": conflict_result},
        "interpretation_candidate": "Compare wider fixed retrieval and routing before adding autonomy.",
        "review_status": "author review required",
        "limitations": "Authored topic oracles, deterministic policy, extractive quotes; no LLM, "
                       "semantic support check, latency measurement, cost measurement or production evidence. "
                       "Topic coverage does not detect the conflicting vacation values.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Save a new dated JSON under ignored outputs/.")
    args = parser.parse_args()
    report = diagnostic()
    print("Synthetic diagnostic; topic coverage is not answer correctness.")
    for row in report["rows"]:
        coverage = row["topic_coverage"]
        value = "n/a" if coverage is None else f"{coverage:.2f}"
        ids = ",".join(doc["id"] for doc in row["evidence"]) or "-"
        print(f"{row['request_id']:12} {row['configuration']:17} "
              f"coverage={value:4} calls={row['retrieval_calls']} docs={ids:7} "
              f"{row['status']} ({row['reason']})")
    control = report["conflict_control"]["result"]
    print(f"Conflict control: status={control['status']}; incompatible quotes remain:")
    print(control["response"])
    if args.save:
        folder = Path(__file__).resolve().parent / "outputs"
        folder.mkdir(exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        target = folder / f"diagnostic_{stamp}.json"
        with target.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print(f"Saved ignored record: {target}")


if __name__ == "__main__":
    main()
