"""Runtime-only educational RAG simulation. No evaluation labels are imported."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ARCHITECTURES = ("Fixed", "Routed", "Corrective", "Adaptive")
COLORS = {"Fixed": "#2563eb", "Routed": "#0d9488", "Corrective": "#ea8a16",
          "Adaptive": "#8b5cf6", "supported": "#15803d", "missing": "#dc2626",
          "irrelevant": "#808b96", "tool": "#0891b2"}
AS_OF = "2026-12-01"


@dataclass(frozen=True)
class Document:
    id: str
    topic: str
    source: str
    content: str
    version: int = 1
    effective_date: str = "2026-01-01"
    references: tuple[str, ...] = ()
    retired: bool = False


def corpus(noise: bool = False, conflicts: bool = False) -> tuple[Document, ...]:
    docs = [
        Document("H01", "vacation allowance", "HR handbook", "Vacation allowance is 30 days annually.", 2),
        Document("H02", "vacation rollover", "HR handbook", "Vacation rollover is 5 days maximum."),
        Document("H03", "remote work", "Workplace policy", "Remote work is 3 days per week."),
        Document("H04", "expense reimbursement", "Finance policy", "Expense reimbursement requires manager approval."),
        Document("H05", "parental leave", "HR handbook", "Parental leave is 90 days."),
        Document("H06", "employee benefits", "Benefits guide", "Employee benefits include dental coverage."),
        Document("R11", "regional renewals commercial policy", "Sales policy",
                 "Regional renewals discount cap is 10 percent. Revenue change and exception approval "
                 "are explained through reference R12.", references=("R12",)),
        Document("R12", "regional revenue indicator", "Revenue report",
                 "Regional revenue change is -8 percent. Exception approval follows reference R13.",
                 references=("R13",)),
        Document("R13", "regional exception authority", "Approval matrix",
                 "Regional exception approval requires director approval."),
        Document("H00", "historical vacation allowance", "Archived HR handbook",
                 "Vacation allowance is 24 days annually.", effective_date="2024-01-01", retired=True),
        Document("I01", "cafeteria", "Office guide", "The cafeteria opens at noon."),
        Document("I02", "printer", "IT guide", "Printer maintenance is scheduled monthly."),
        Document("I03", "training", "Training guide", "Security training is mandatory annually."),
        Document("I04", "commercial archive", "Sales archive", "Commercial policy workshop agenda."),
    ]
    if noise:
        docs += [Document("N01", "vacation allowance rollover remote work", "Search noise",
                          "Vacation allowance rollover remote work policy discussion with no approved rules."),
                 Document("N02", "vacation allowance", "HR mirror", docs[0].content, 2),
                 Document("N03", "regional renewals discount revenue exception", "Search noise",
                          "Regional renewals discount revenue exception brainstorming notes.")]
    if conflicts:
        docs.append(Document("C01", "disputed vacation allowance", "Parallel HR policy",
                             "Vacation allowance is 20 days annually.", 2))
    return tuple(docs)


class Backend:
    """One shared original-space TF-IDF cosine backend per corpus variant."""
    def __init__(self, documents: tuple[Document, ...]):
        if not documents or len({d.id for d in documents}) != len(documents):
            raise ValueError("Corpus must be nonempty with unique IDs.")
        self.documents = tuple(sorted(documents, key=lambda d: d.id))
        self.by_id = {d.id: d for d in self.documents}
        self.vectorizer = TfidfVectorizer(stop_words="english", norm="l2")
        self.matrix = self.vectorizer.fit_transform(
            [f"{d.id} {d.topic} {d.content}" for d in self.documents])

    def scores(self, query: str) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a nonempty string.")
        return (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if type(k) is not int or k < 1:
            raise ValueError("top_k must be a positive integer.")
        values = self.scores(query)
        order = sorted(range(len(values)), key=lambda i: (-values[i], self.documents[i].id))
        return [(self.documents[i].id, float(values[i])) for i in order[:k] if values[i] > 0]

    def lookup(self, doc_id: str) -> list[tuple[str, float | None]]:
        return [(doc_id, None)] if doc_id in self.by_id else []


# Public, transparent runtime rules. These are not evaluation annotations.
PATTERNS = {
    "vacation_days": r"Vacation allowance is (\d+) days",
    "rollover_days": r"Vacation rollover is (\d+) days",
    "remote_days": r"Remote work is (\d+) days",
    "reimbursement": r"Expense reimbursement requires (\w+) approval",
    "parental_days": r"Parental leave is (\d+) days",
    "benefits": r"Employee benefits include (\w+) coverage",
    "discount_pct": r"discount cap is (\d+) percent",
    "revenue_pct": r"revenue change is (-?\d+) percent",
    "exception_approver": r"exception approval requires (\w+) approval",
}
SEARCH_TERMS = {"vacation_days": "vacation allowance", "rollover_days": "vacation rollover",
                "remote_days": "remote work", "reimbursement": "expense reimbursement",
                "parental_days": "parental leave", "benefits": "employee benefits",
                "discount_pct": "regional renewals discount cap", "revenue_pct": "regional revenue change",
                "exception_approver": "regional exception approval requires", "salary": "salary"}


def infer_requirements(question: str) -> tuple[str, ...]:
    text = question.lower()
    rules = [("vacation_days", "allowance" in text or ("vacation" in text and "rollover" not in text)),
             ("rollover_days", "rollover" in text or "carry forward" in text),
             ("remote_days", "remote" in text), ("reimbursement", "expense" in text or "reimbursement" in text),
             ("parental_days", "parental" in text), ("benefits", "benefit" in text),
             ("discount_pct", "discount" in text), ("revenue_pct", "revenue" in text),
             ("exception_approver", "exception" in text), ("salary", "salary" in text)]
    return tuple(key for key, applies in rules if applies)


def greeting(question: str) -> bool:
    return question.lower().strip(" !?.") in {"hello", "hi", "good morning", "good evening"}


def inspect_evidence(ids: list[str], backend: Backend, required: tuple[str, ...]) -> dict:
    values: dict[str, set[str]] = {}
    pending = []
    for doc_id in ids:
        doc = backend.by_id[doc_id]
        if doc.retired or doc.effective_date > AS_OF:
            continue
        for key, pattern in PATTERNS.items():
            match = re.search(pattern, doc.content, re.IGNORECASE)
            if match:
                values.setdefault(key, set()).add(match.group(1))
        pending.extend(ref for ref in doc.references if ref not in ids)
    conflicts = sorted(key for key in required if len(values.get(key, ())) > 1)
    missing = [key for key in required if key not in values]
    return {"claims": {k: sorted(v) for k, v in values.items()}, "missing": missing,
            "conflicts": conflicts, "pending_references": sorted(set(pending))}


@dataclass(frozen=True)
class Config:
    architecture: str = "Adaptive"
    top_k: int = 1
    max_calls: int = 4
    max_documents: int = 4
    max_steps: int = 40
    reliability: float = 1.0
    error_mode: str = "random"
    recovery: bool = True
    seed: int = 42

    def __post_init__(self):
        if self.architecture not in ARCHITECTURES:
            raise ValueError("Unknown architecture.")
        for name, minimum in (("top_k", 1), ("max_calls", 0), ("max_documents", 0), ("max_steps", 1)):
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if not np.isfinite(self.reliability) or not 0 <= self.reliability <= 1:
            raise ValueError("Reliability must be in [0, 1].")
        if self.error_mode not in {"random", "wrong_tool", "unnecessary", "premature", "poor_query", "missed_gap", "repeat", "topic_only"}:
            raise ValueError("Unknown controller error mode.")


def build_response(status: str, ids: list[str], backend: Backend) -> str:
    if status == "greeting":
        return "Hello! Ask about the fictional enterprise policies."
    if status != "answer":
        return "Abstain: evidence is insufficient, conflicting, or execution was stopped."
    return "\n".join(f"[{doc_id}] {backend.by_id[doc_id].content}" for doc_id in ids
                     if not backend.by_id[doc_id].retired)


def run(question: str, backend: Backend, config: Config) -> dict:
    """Runtime receives text, shared backend and configuration, never answer keys."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be nonempty.")
    start = perf_counter()
    last = start
    rng = np.random.default_rng(config.seed)
    required = infer_requirements(question)
    ids: list[str] = []
    seen_queries: set[str] = set()
    trace: list[dict] = []
    calls = returned = decisions = errors = iterations = 0
    status, reason = "abstain", "step_budget"
    current_query = question
    inspection = inspect_evidence(ids, backend, required)

    def emit(action, *, query="", hits=(), new=(), error="", termination=""):
        nonlocal last
        now = perf_counter()
        trace.append({"step": len(trace), "action": action, "query": query,
                      "retrieved_ids": [h[0] for h in hits], "scores": [h[1] for h in hits],
                      "new_evidence": list(new), "error": error, "termination_reason": termination,
                      "state": {"current_query": current_query, "evidence": ids.copy(),
                                **inspection, "required_inferred": list(required),
                                "previous_actions": [e["action"] for e in trace],
                                "remaining_calls": config.max_calls - calls,
                                "remaining_documents": config.max_documents - returned,
                                "remaining_steps": config.max_steps - iterations},
                      "local_event_ms": (now-last)*1000, "local_cumulative_ms": (now-start)*1000,
                      "modeled_ms": 600 if action == "decide" else 120 if action in {"retrieve", "follow_reference"}
                      else 800 if action == "response" and status == "answer" else 0})
        last = now

    emit("receive")
    emit("initialize")
    if config.architecture in {"Routed", "Corrective"} and greeting(question):
        status, reason = "greeting", "deterministic_route"
        emit("route")
    else:
        for attempt in range(config.max_steps):
            iterations = attempt + 1
            adaptive = config.architecture == "Adaptive"
            action, query, failure = "retrieve", question, ""
            complete = bool(required) and not inspection["missing"]
            if adaptive:
                decisions += 1
                emit("decide")
                if greeting(question):
                    action = "greet"
                elif inspection["conflicts"]:
                    action = "conflict"
                elif complete and not inspection["pending_references"]:
                    action = "answer"
                elif calls and inspection["pending_references"]:
                    action, query = "follow_reference", inspection["pending_references"][0]
                elif calls and inspection["missing"]:
                    query = SEARCH_TERMS[inspection["missing"][0]]
                elif calls:
                    action = "abstain"
                if rng.random() > config.reliability and not (config.error_mode == "topic_only" and calls == 0):
                    errors += 1
                    failure = config.error_mode
                    if failure == "random":
                        failure = str(rng.choice(["wrong_tool", "unnecessary", "premature", "poor_query", "missed_gap"]))
                    if failure == "wrong_tool":
                        emit("reject_tool", error=failure)
                        if config.recovery:
                            continue
                        reason = "invalid_tool"
                        break
                    if failure in {"premature", "missed_gap", "topic_only"}:
                        action = "unsafe_answer"
                    elif failure == "unnecessary":
                        action, query = "retrieve", "printer maintenance"
                    elif failure == "poor_query":
                        action, query = "retrieve", "quasarxyz"
                    elif failure == "repeat":
                        action, query = "retrieve", question
                if action in {"greet", "answer", "unsafe_answer", "abstain", "conflict"}:
                    if action == "greet":
                        status, reason = "greeting", "greeting_policy"
                    elif action == "unsafe_answer":
                        if config.recovery and (not complete or inspection["conflicts"]):
                            emit("reject_answer", error=failure)
                            # A bounded recovery returns to the executor's evidence-derived action.
                            if calls == 0:
                                action, query = "retrieve", question
                            elif inspection["pending_references"]:
                                action, query = "follow_reference", inspection["pending_references"][0]
                            elif inspection["missing"]:
                                action, query = "retrieve", SEARCH_TERMS[inspection["missing"][0]]
                            else:
                                reason = "conflict"
                                break
                        else:
                            status, reason = "answer", "unsafe_policy_stop"
                            emit("unsafe_stop", error=failure)
                            break
                    else:
                        status, reason = ("answer", "sufficient_rules") if action == "answer" else ("abstain", "conflict" if action == "conflict" else "insufficient")
                    if action != "retrieve" and action != "follow_reference":
                        break
            elif calls:
                if greeting(question):
                    status, reason = "greeting", "fixed_path"
                    break
                if inspection["conflicts"]:
                    reason = "conflict"
                    break
                if complete:
                    status, reason = "answer", "sufficient_rules"
                    break
                if config.architecture != "Corrective" or calls >= 2:
                    reason = "fixed_incomplete"
                    break
                emit("validate")
                query = " ".join(SEARCH_TERMS[key] for key in inspection["missing"]) or question
                emit("reformulate", query=query)
            if calls >= config.max_calls or returned >= config.max_documents:
                reason = "retrieval_budget"
                break
            key = f"{action}:" + " ".join(query.lower().split())
            if key in seen_queries:
                reason = "repeated_query"
                break
            seen_queries.add(key)
            if adaptive and calls and action == "retrieve":
                emit("reformulate", query=query)
            current_query = query
            hits = backend.lookup(query) if action == "follow_reference" else backend.search(query, config.top_k)
            hits = hits[:config.max_documents-returned]
            new = [doc_id for doc_id, _ in hits if doc_id not in ids]
            calls += 1
            returned += len(hits)
            ids.extend(new)
            inspection = inspect_evidence(ids, backend, required)
            emit(action, query=query, hits=hits, new=new, error=failure)
            emit("inspect")
            if adaptive and not new:
                reason = "no_new_evidence"
                break
        else:
            reason = "step_budget"
    emit("assemble")
    emit("answer" if status in {"answer", "greeting"} else "abstain", termination=reason)
    response = build_response(status, ids, backend)
    emit("response", termination=reason)
    return {"question": question, "config": asdict(config), "evidence_ids": ids,
            "status": status, "termination_reason": reason, "response": response, "trace": trace,
            "inferred_requirements": list(required), "inspection": inspection,
            "retrieval_calls": calls, "returned_documents": returned, "controller_decisions": decisions,
            "controller_errors": errors, "local_ms": (perf_counter()-start)*1000,
            "modeled_ms": sum(event["modeled_ms"] for event in trace)}


def latency_model(retrieval_calls=2, decisions=3, retrieval_ms=120, controller_ms=600,
                  generation_ms=800, max_steps=6, parallel=False, router=False) -> dict:
    for value in (retrieval_calls, decisions, max_steps):
        if type(value) is not int or value < 0:
            raise ValueError("Counts must be nonnegative integers.")
    if any(not np.isfinite(v) or v < 0 for v in (retrieval_ms, controller_ms, generation_ms)):
        raise ValueError("Latencies must be nonnegative and finite.")
    count = min(retrieval_calls, max_steps)
    choices = 0 if router else max(1, decisions)
    tool = (1 if count and parallel else count) * retrieval_ms
    stages = [("controller", choices*controller_ms), ("retrieval", tool), ("generation", generation_ms)]
    total = sum(value for _, value in stages)
    chain = retrieval_ms + generation_ms
    return {"stages": stages, "total": total, "ratio": total/chain if chain else None,
            "calls_executed": count, "budget_exhausted": retrieval_calls > max_steps}


def utility(quality, cost, latency, risk, weights=(1.0, 0.2, 0.3)):
    """Cost in illustrative dollars, latency in seconds; weights convert to quality units."""
    return quality - weights[0]*cost - weights[1]*latency - weights[2]*risk


def pareto_mask(cost, latency, quality) -> np.ndarray:
    points = np.column_stack((cost, latency, -np.asarray(quality)))
    if not np.isfinite(points).all():
        raise ValueError("Pareto inputs must be finite.")
    return np.array([not np.any(np.all(points <= point, axis=1) & np.any(points < point, axis=1))
                     for point in points])
