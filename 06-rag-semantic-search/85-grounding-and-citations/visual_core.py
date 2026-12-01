"""Calculated diagnostics for the visual lab; no rendering or network access."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date
from typing import Sequence

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from from_scratch import Claim, Judgment, Source, evaluate_grounding, make_reference
from synthetic_data import (
    ALL_CLAIMS, ALL_JUDGMENTS, ALL_SOURCES, ASSOCIATED_SOURCE, BASE_CLAIMS,
    BASE_JUDGMENTS, BASE_SOURCES, PIPELINE_STAGES, POLICIES, PolicyVersion,
)


def relation(claim_id: str, source_id: str) -> str:
    """Manual relation lookup, never inferred from the representation."""
    judgment = ALL_JUDGMENTS[claim_id]
    if source_id in judgment.supporting:
        return "entailment"
    if source_id in judgment.contradicting:
        return "contradiction"
    return "neutral"


def representation_data(embeddings: np.ndarray | None = None) -> dict:
    """Fit sparse vocabulary on sources; project actual vectors without jitter."""
    if embeddings is None:
        vectorizer = TfidfVectorizer()
        sources = vectorizer.fit_transform([s.text for s in ALL_SOURCES])
        claims = vectorizer.transform([c.text for c in ALL_CLAIMS])
        from scipy.sparse import vstack
        vectors = vstack((sources, claims))
        reducer = TruncatedSVD(n_components=3, random_state=85)
        projection = reducer.fit_transform(vectors)
        method = "TF-IDF / TruncatedSVD"
    else:
        vectors = np.asarray(embeddings, dtype=float)
        if (vectors.ndim != 2 or vectors.shape[0] != len(ALL_SOURCES) + len(ALL_CLAIMS)
                or vectors.shape[1] < 3 or not np.isfinite(vectors).all()
                or np.any(np.linalg.norm(vectors, axis=1) == 0)):
            raise ValueError("Embeddings require one finite nonzero vector per source/claim")
        sources, claims = vectors[:len(ALL_SOURCES)], vectors[len(ALL_SOURCES):]
        reducer = PCA(n_components=3, svd_solver="full")
        projection = reducer.fit_transform(vectors)
        method = "Local sentence embeddings / PCA"
    scores = cosine_similarity(claims, sources)
    labels = [[relation(c.claim_id, s.source_id) for s in ALL_SOURCES] for c in ALL_CLAIMS]
    source_ids = [s.source_id for s in ALL_SOURCES]
    associated_scores = [float(scores[i, source_ids.index(ASSOCIATED_SOURCE[c.claim_id])])
                         for i, c in enumerate(ALL_CLAIMS)]
    return {"method": method, "projection": projection.tolist(), "cosine": scores.tolist(),
            "labels": labels, "associated_scores": associated_scores,
            "explained_variance_ratio": reducer.explained_variance_ratio_.tolist()}


def weighted_faithfulness(supported: Sequence[bool], weights: Sequence[float]) -> float | None:
    support = np.asarray(supported)
    values = np.asarray(weights, dtype=float)
    if support.ndim != 1 or values.shape != support.shape or support.dtype.kind != "b":
        raise ValueError("Support must be a boolean vector aligned with weights")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Weights must be finite and nonnegative")
    if len(support) == 0 or values.sum() == 0:
        return None
    return float(values @ support / values.sum())


def metric_snapshot(name: str, claims=BASE_CLAIMS, sources=BASE_SOURCES,
                    judgments=BASE_JUDGMENTS, note: str = "") -> dict:
    active_judgments = {c.claim_id: judgments[c.claim_id] for c in claims}
    report = evaluate_grounding(claims, sources, active_judgments)
    flags = [row["supported_by_context"] for row in report["claims"]]
    weights = [2.0 if c.claim_id == "C2" else 1.0 for c in claims]
    report["metrics"]["risk_weighted_faithfulness"] = weighted_faithfulness(
        np.asarray(flags, dtype=bool), weights,
    )
    report["weighted_counts"] = {"supported_weight": sum(w for w, f in zip(weights, flags) if f),
                                  "total_weight": sum(weights)}
    return {"name": name, "note": note, "claims": [asdict(c) for c in claims],
            "source_ids": [s.source_id for s in sources], "report": report,
            "answer_coverage": len({c.claim_id for c in claims} & {c.claim_id for c in BASE_CLAIMS}) / len(BASE_CLAIMS)}


def metric_scenarios() -> list[dict]:
    repaired = tuple(replace(c, citations=("S2",)) if c.claim_id == "C3" else c for c in BASE_CLAIMS)
    irrelevant = tuple(replace(c, citations=(*c.citations, "S2")) if c.claim_id == "C1" else c for c in BASE_CLAIMS)
    fabricated = tuple(replace(c, citations=(*c.citations, "S-missing")) if c.claim_id == "C1" else c for c in BASE_CLAIMS)
    added = (*BASE_CLAIMS, Claim("C-new", "The probation period is 900 days.", ("S2",)))
    extra_labels = {**BASE_JUDGMENTS, "C-new": Judgment(contradicting=frozenset({"S2"}))}
    corrected = tuple(replace(c, text=BASE_SOURCES[0].text) if c.claim_id == "C2" else c for c in BASE_CLAIMS)
    corrected_labels = {**BASE_JUDGMENTS, "C2": Judgment(frozenset({"S1"}))}
    withheld = tuple(c for c in BASE_CLAIMS if c.claim_id != "C2")
    return [
        metric_snapshot("Baseline", note="C2 unsupported; C3 uncited; S9 nonexistent."),
        metric_snapshot("Add correct citation", repaired, note="C3 now cites S2; support is unchanged."),
        metric_snapshot("Add irrelevant citation", irrelevant, note="Extra S2 on C1 dilutes link precision."),
        metric_snapshot("Add fabricated citation", fabricated, note="An unknown ID counts in link denominators."),
        metric_snapshot("Remove evidence S2", sources=(BASE_SOURCES[0], BASE_SOURCES[2]),
                        note="C3 loses support; C4's S2 citation becomes unavailable."),
        metric_snapshot("Introduce contradiction", added, judgments=extra_labels,
                        note="A fifth unsupported claim expands the claim denominator."),
        metric_snapshot("Correct C2", corrected, judgments=corrected_labels,
                        note="Scripted correction and revised manual annotation."),
        metric_snapshot("Withhold C2", withheld, note="Faithfulness rises; only 3/4 original claims remain."),
        metric_snapshot("No citations", tuple(replace(c, citations=()) for c in BASE_CLAIMS),
                        note="Precision/validity are N/A, not perfect scores."),
        metric_snapshot("Empty answer", (), note="All grounding scores are N/A; answer coverage is zero."),
    ]


def attribution_states() -> list[dict]:
    names = ("Introduce claims", "Introduce evidence", "Attach generated citations",
             "Check referential integrity", "Evaluate annotated support", "Identify unsupported C2",
             "Remove incorrect citations", "Repair missing citation C3", "Withhold C2",
             "Present corrected traceable answer")
    descriptions = (
        "Four scripted candidate claims; positions stay fixed.",
        "S1/S2/S3 exist; S9 is an absent-source placeholder.",
        "A marker links a claim to an ID; its support is not established yet.",
        "S9 fails ID resolution; S2 exists but is irrelevant to C4.",
        "Manual relations reveal that S1 contradicts C2.",
        "C2 has no supporting evidence in this context.",
        "Remove C2→S1, C4→S2 and C4→S9; do not rewrite evidence.",
        "C3 gains S2, an annotated individually sufficient source.",
        "C2 is withheld explicitly; answer coverage falls to 3/4.",
        "C1/S1, C3/S2, C4/S3 remain with exact snapshot references.",
    )
    output = []
    for step, (name, note) in enumerate(zip(names, descriptions)):
        claims = BASE_CLAIMS
        if step >= 6:
            claims = tuple(replace(c, citations=tuple(s for s in c.citations
                           if s in BASE_JUDGMENTS[c.claim_id].supporting)) for c in claims)
        if step >= 7:
            claims = tuple(replace(c, citations=("S2",)) if c.claim_id == "C3" else c for c in claims)
        if step >= 8:
            claims = tuple(c for c in claims if c.claim_id != "C2")
        output.append({"step": step, **metric_snapshot(name, claims, note=note)})
    output[-1]["references"] = [asdict(make_reference(s, 0, len(s.text))) for s in BASE_SOURCES]
    return output


def verifier_fixture(seed: int = 85, size: int = 160) -> dict:
    if type(size) is not int or size < 8:
        raise ValueError("Verifier fixture requires at least eight examples")
    rng = np.random.default_rng(seed)
    supported = np.arange(size) % 2 == 0
    scores = np.where(supported, rng.beta(5, 2, size), rng.beta(2, 4, size))
    # Designed overconfident error and ambiguous examples make failure visible.
    scores[:8] = [0.97, 0.99, 0.82, 0.78, 0.51, 0.52, 0.49, 0.48]
    split = np.where(np.arange(size) % 4 < 2, "validation", "test")
    return {"seed": seed, "candidate_ids": [f"V{i+1:03d}" for i in range(size)],
            "scores": scores.tolist(), "supported": supported.tolist(),
            "split": split.tolist(), "score_origin": "synthetically simulated, not NLI inference"}


def threshold_metrics(scores: Sequence[float], supported: Sequence[bool], threshold: float) -> dict:
    values = np.asarray(scores, dtype=float)
    labels = np.asarray(supported)
    if (values.ndim != 1 or labels.shape != values.shape or labels.dtype.kind != "b"
            or not np.isfinite(values).all() or np.any((values < 0) | (values > 1))
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Scores/threshold must lie in [0,1] with aligned boolean labels")
    accepted = values >= threshold
    tp = int(np.sum(accepted & labels))
    fp = int(np.sum(accepted & ~labels))
    tn = int(np.sum(~accepted & ~labels))
    fn = int(np.sum(~accepted & labels))
    n, a, negatives = len(values), tp + fp, fp + tn
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "candidates": n, "accepted": a,
            "coverage": a / n if n else None, "acceptance_rate": a / n if n else None,
            "abstention_rate": (n - a) / n if n else None,
            "selective_risk": fp / a if a else None,
            "precision": tp / a if a else None,
            "false_acceptance_rate": fp / negatives if negatives else None}


def three_class_decisions(probabilities: Sequence[Sequence[float]], entailment: float = .75,
                          contradiction: float = .75) -> list[str]:
    probs = np.asarray(probabilities, dtype=float)
    if (probs.ndim != 2 or probs.shape[1] != 3 or not np.isfinite(probs).all()
            or np.any((probs < 0) | (probs > 1)) or not np.allclose(probs.sum(axis=1), 1)
            or not .5 < entailment <= 1 or not .5 < contradiction <= 1):
        raise ValueError("Require normalized [entailment, contradiction, neutral] and thresholds > 0.5")
    return ["accept" if p[0] >= entailment else "reject" if p[1] >= contradiction else "abstain"
            for p in probs]


def temporal_resolution(reference_date: str, scope: str = "global",
                        policies: Sequence[PolicyVersion] = POLICIES) -> dict:
    """Half-open validity; authority then revision, no silent tie-breaking of conflicts."""
    when = date.fromisoformat(reference_date)
    applicable = [p for p in policies if date.fromisoformat(p.effective) <= when
                  and (p.until is None or when < date.fromisoformat(p.until))
                  and p.scope in ("all", scope)]
    if not applicable:
        return {"eligible": [], "selected": [], "decision": "abstain: no applicable evidence", "days": None}
    best = max((p.authority, p.revision) for p in applicable)
    winners = [p for p in applicable if (p.authority, p.revision) == best]
    values = {p.carryover_days for p in winners}
    return {"eligible": [p.source_id for p in applicable],
            "selected": [p.source_id for p in winners],
            "decision": "accept metadata-selected version" if len(values) == 1 else "abstain: unresolved authority/version tie",
            "days": next(iter(values)) if len(values) == 1 else None}


def temporal_similarity() -> list[dict]:
    vectorizer = TfidfVectorizer()
    docs = vectorizer.fit_transform([p.text for p in POLICIES])
    query = vectorizer.transform(["Employees may carry over a maximum of fifteen unused vacation days."])
    scores = cosine_similarity(query, docs)[0]
    return [{"source_id": POLICIES[i].source_id, "cosine": float(scores[i])}
            for i in sorted(range(len(POLICIES)), key=lambda i: (-scores[i], i))]


def removal_scenarios() -> list[dict]:
    """Authoritative KB stays fixed; scripted recovery can consult it again."""
    output = []
    authoritative = {s.source_id: s for s in BASE_SOURCES}
    required = set().union(*(j.supporting for j in BASE_JUDGMENTS.values()))
    for retained in (("S1", "S2", "S3"), ("S1", "S3"), ("S1",), ()):
        retrieved = tuple(authoritative[s] for s in retained)
        for policy in ("always answer", "sufficient evidence only", "retrieve again then abstain"):
            available = retrieved
            if policy == "retrieve again then abstain":
                # Explicit oracle recovery from the unchanged synthetic authoritative KB.
                available = BASE_SOURCES
            available_ids = {s.source_id for s in available}
            claims = BASE_CLAIMS if policy == "always answer" else tuple(
                c for c in BASE_CLAIMS if BASE_JUDGMENTS[c.claim_id].supporting & available_ids)
            snapshot = metric_snapshot(policy, claims, available)
            corpus_report = evaluate_grounding(claims, BASE_SOURCES,
                                                {c.claim_id: BASE_JUDGMENTS[c.claim_id] for c in claims})
            output.append({**snapshot, "initial_context": list(retained),
                           "retrieval_recall": len(required & set(retained)) / len(required),
                           "final_retrieval_recall": len(required & available_ids) / len(required),
                           "corpus_citation_validity": corpus_report["metrics"]["citation_validity"],
                           "unsupported_claims": snapshot["report"]["counts"]["claims"]
                           - snapshot["report"]["counts"]["supported_claims"]})
    return output


def pipeline_scenarios() -> list[dict]:
    cases = (
        ("Success", (), "accept", "C1: maximum five days [S1]", ("C1",), BASE_SOURCES),
        ("Missing evidence", (1, 4, 9), "abstain", "C3: probation is 90 days; S2 missing", ("C3",), (BASE_SOURCES[0],)),
        ("Incorrect citations", (7,), "revise", "C4 cites S2/S9; repair to S3", ("C4",), BASE_SOURCES),
        ("Contradictory evidence", (9,), "reject", "C2: fifteen days contradicts S1", ("C2",), BASE_SOURCES),
        ("Outdated evidence", (2,), "revise", "S1-old excluded for a 2026 question", ("C1",), BASE_SOURCES),
        ("Unsupported number", (8, 9), "reject", "C7: 400 dollars vs S4's 40", ("C7",), ALL_SOURCES),
        ("Insufficient confidence", (9, 10), "abstain", "Synthetic entailment score 0.52 < 0.75", ("C12",), BASE_SOURCES),
    )
    lookup = {c.claim_id: c for c in ALL_CLAIMS}
    output = []
    for name, failures, decision, note, ids, context in cases:
        claims = tuple(lookup[i] for i in ids)
        if name == "Success":
            final = claims
        elif name == "Incorrect citations":
            final = (replace(claims[0], citations=("S3",)),)
        elif name == "Outdated evidence":
            final = claims  # Deterministic metadata replacement supplies S1-new's five-day rule.
        else:
            final = ()
        refs = [asdict(make_reference(s, 0, len(s.text))) for s in context
                if any(s.source_id in c.citations for c in final)]
        output.append({"name": name, "failures": list(failures), "decision": decision, "note": note,
                       "stages": list(PIPELINE_STAGES), "final_claims": [asdict(c) for c in final],
                       "references": refs, "origin": "scripted architecture simulation, not executed LLM RAG"})
    return output
