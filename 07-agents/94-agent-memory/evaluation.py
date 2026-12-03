"""Actual synthetic retrieval outputs and repeated local latency; no LLM accuracy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Sequence

import numpy as np
import pandas as pd

from memory_engine import Access, MemoryEngine, integer, select_context
from simulation_data import ACCESS, NOW, SEED, fixture

STRATEGIES = ("A recent (unsafe)", "B lexical (unsafe)", "C similarity+recency (unsafe)",
              "D composite (unsafe)", "E hard filters", "F filters+budget")


@dataclass(frozen=True)
class QueryCase:
    name: str
    query: str
    relevant: tuple[str, ...]
    category: str
    now: float = NOW
    access: Access = ACCESS
    split: str = "evaluation"


def query_cases() -> tuple[QueryCase, ...]:
    """Held-out wording is never used to tune defaults; labels define fixture relevance."""
    return (
        QueryCase("dev-database", "database configuration", ("db-fact",), "semantic", split="development"),
        QueryCase("dev-language", "programming language", ("language",), "profile", split="development"),
        QueryCase("database", "PostgreSQL pooling service", ("db-fact",), "cross-session"),
        QueryCase("incident", "reducing batch connection timeout", ("db-incident", "procedure"), "episodic"),
        QueryCase("procedure", "inspect logs connection limits", ("procedure",), "procedural"),
        QueryCase("language", "preferred Python programming", ("language",), "profile"),
        QueryCase("editor-current", "preferred editor", ("editor-v3",), "update"),
        QueryCase("editor-historical", "preferred editor", ("editor-v1",), "temporal", now=10),
        QueryCase("session", "investigation awaiting logs", ("task",), "short-term"),
        QueryCase("other-session", "investigation awaiting logs", (), "abstention", access=Access(session_id="session-8")),
        QueryCase("unknown", "volcano astronomy", (), "abstention"),
        QueryCase("late-report", "backdated report", (), "future"),
        QueryCase("foreign", "private configuration editor", ("db-fact", "editor-v3"), "isolation"),
        QueryCase("pdf", "PDF network outage", ("episode-4",), "counterexample"),
    )


def metrics(returned: Sequence[str], relevant: Sequence[str], k: int) -> dict[str, float]:
    """Precision uses ACTUAL return count; empty gold: recall/nDCG are undefined (NaN)."""
    integer(k, "k", 1)
    if len(set(returned)) != len(returned) or len(set(relevant)) != len(relevant):
        raise ValueError("metric IDs must be unique")
    selected, gold = list(returned[:k]), set(relevant)
    gains = np.array([int(id in gold) for id in selected], dtype=float)
    hits = float(gains.sum())
    discounts = 1 / np.log2(np.arange(2, len(gains) + 2))
    ideal = float((1 / np.log2(np.arange(2, min(k, len(gold)) + 2))).sum())
    ranks = np.flatnonzero(gains)
    return {"precision": hits / len(selected) if selected else 0.0,
            "recall": hits / len(gold) if gold else float("nan"),
            "mrr": 1 / (int(ranks[0]) + 1) if len(ranks) else 0.0,
            "ndcg": float(gains @ discounts) / ideal if ideal else float("nan"),
            "abstention_correct": float(not selected) if not gold else float("nan")}


def retrieve_strategy(engine: MemoryEngine, case: QueryCase, strategy: str,
                      k: int = 3, budget: int = 80, half_life: float = 30,
                      weights: Sequence[float] = (0.6, 0.2, 0.1, 0.1)) -> pd.DataFrame:
    if strategy not in STRATEGIES:
        raise ValueError("unknown evaluation strategy")
    index = STRATEGIES.index(strategy)
    w = [(0, 1, 0, 0), (1, 0, 0, 0), (0.75, 0.25, 0, 0), weights, weights, weights][index]
    table = engine.rank(case.query, case.access, case.now, half_life=half_life, weights=w,
                        filters=index >= 4, relevance_gate=index != 0)
    # Exact packing is bounded to the small filtered/gated fixture, not all noise.
    return select_context(table, budget if index == 5 else 1000000,
                          "exact" if index == 5 else "score", top_k=k)


def evaluate(size: int = 32, seed: int = SEED, k: int = 3, budget: int = 80,
             half_life: float = 30, weights: Sequence[float] = (0.6, 0.2, 0.1, 0.1)) -> pd.DataFrame:
    engine = fixture(size, seed)
    rows = []
    for case in query_cases():
        if case.split != "evaluation":
            continue
        for strategy in STRATEGIES:
            table = retrieve_strategy(engine, case, strategy, k, budget, half_life, weights)
            selected = table[table.selected].sort_values(["score", "memory_id"], ascending=[False, True])
            ids = selected.memory_id.tolist()
            reasons = [engine.reason(engine.records[id], case.access, case.now) for id in ids]
            temporal = sum(reason in ("expired", "superseded", "invalidated", "not yet available", "not yet effective") for reason in reasons)
            unauthorized = sum(reason == "unauthorized" for reason in reasons)
            rows.append({"case": case.name, "category": case.category, "strategy": strategy,
                         "size": size, "seed": seed, "k": k, "half_life": half_life,
                         "returned_ids": ";".join(ids), "relevant_ids": ";".join(case.relevant),
                         "returned_count": len(ids), "synthetic_tokens": int(selected.token_count.sum()),
                         "unauthorized_rate": unauthorized / len(ids) if ids else 0.0,
                         "stale_rate": temporal / len(ids) if ids else 0.0,
                         "update_correct": float(ids == list(case.relevant)) if case.category == "update" else float("nan"),
                         **metrics(ids, case.relevant, k)})
    return pd.DataFrame(rows)


def latency_study(sizes: Sequence[int], repeats: int = 3, seed: int = SEED) -> pd.DataFrame:
    """perf_counter wall time, one warm-up per size; includes TF-IDF fit and selection."""
    integer(repeats, "repeats", 2)
    rows = []
    case = query_cases()[2]
    for size in sizes:
        engine = fixture(size, seed)
        retrieve_strategy(engine, case, STRATEGIES[4])
        for repeat in range(repeats):
            start = perf_counter()
            retrieve_strategy(engine, case, STRATEGIES[4])
            elapsed_ms = (perf_counter() - start) * 1000
            rows.append({"size": size, "repeat": repeat, "latency_ms": elapsed_ms,
                         "strategy": STRATEGIES[4], "seed": seed})
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame) -> pd.DataFrame:
    """NaN recall/nDCG/abstention/update rows are excluded from those means."""
    names = ["precision", "recall", "mrr", "ndcg", "unauthorized_rate", "stale_rate",
             "abstention_correct", "update_correct", "synthetic_tokens"]
    return results.groupby("strategy", sort=False)[names].mean().reset_index()


def query_table() -> pd.DataFrame:
    return pd.DataFrame([{**asdict(q), "relevant": ";".join(q.relevant)} for q in query_cases()])
