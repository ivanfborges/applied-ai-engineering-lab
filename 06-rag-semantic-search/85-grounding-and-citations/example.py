"""Offline synthetic attribution diagnostics; no LLM or semantic verifier."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from from_scratch import (
    Claim, Judgment, Source, audit_reference, evaluate_grounding, make_reference,
)


SOURCES = (
    Source("S1", "fictional-hr-policy", "2026-01", "carryover",
           "Employees may carry over a maximum of five unused vacation days."),
    Source("S2", "fictional-hr-policy", "2026-01", "probation",
           "The employee probation period is 90 days."),
    Source("S3", "fictional-hr-policy", "2026-01", "remote-work",
           "Employees may work remotely two days per week."),
)
CLAIMS = (
    Claim("C1", SOURCES[0].text, ("S1",)),
    Claim("C2", SOURCES[0].text.replace("five", "fifteen"), ("S1",)),
    Claim("C3", "The employee probation period is 90 days."),
    Claim("C4", "Employees may work remotely two days per week.",
          ("S3", "S1", "S404")),
)
# Labels are an evaluation sidecar. Retrieval never receives these annotations.
JUDGMENTS = {
    "C1": Judgment(frozenset({"S1"})),
    "C2": Judgment(contradicting=frozenset({"S1"})),
    "C3": Judgment(frozenset({"S2"})),
    "C4": Judgment(frozenset({"S3"})),
}


def rank_evidence(claims: tuple[Claim, ...], sources: tuple[Source, ...]) -> list[dict]:
    """Score claims against source-only TF-IDF; ties follow source order."""
    ids = [source.source_id for source in sources]
    if not sources or len(set(ids)) != len(ids):
        raise ValueError("Retrieval requires nonempty sources with unique IDs")
    if not claims:
        return []
    vectorizer = TfidfVectorizer()
    documents = vectorizer.fit_transform([source.text for source in sources])
    scores = cosine_similarity(
        vectorizer.transform([claim.text for claim in claims]), documents,
    )
    return [
        {"claim_id": claim.claim_id, "ranking": [
            {"source_id": sources[j].source_id, "cosine": float(row[j])}
            for j in sorted(range(len(sources)), key=lambda j: (-row[j], j))
        ]}
        for claim, row in zip(claims, scores)
    ]


def serialize_inputs(claims, sources, judgments) -> dict:
    return {
        "sources": [asdict(source) for source in sources],
        "claims": [asdict(claim) for claim in claims],
        "judgments": {key: {"supporting": sorted(value.supporting),
                            "contradicting": sorted(value.contradicting)}
                      for key, value in judgments.items()},
    }


def run_diagnostics() -> dict:
    inflated = (replace(CLAIMS[0], citations=("S1", "S2", "S3", "S404")), *CLAIMS[1:])
    configurations = (
        ("baseline", CLAIMS, SOURCES,
         "Existing citation IDs can still accompany unsupported claims."),
        ("citation_inflation", inflated, SOURCES,
         "Adding irrelevant or unavailable IDs reduces precision without changing support."),
        ("remove_S2", CLAIMS, (SOURCES[0], SOURCES[2]),
         "Removing the probation source reduces available support for unchanged claims."),
    )
    scenarios = []
    for name, claims, sources, hypothesis in configurations:
        result = evaluate_grounding(claims, sources, JUDGMENTS)
        scenarios.append({
            "name": name, "hypothesis": hypothesis,
            "configuration": serialize_inputs(claims, sources, JUDGMENTS),
            "result": result,
            "interpretation_candidate": {
                "baseline": "ID resolution alone overstates support on this fixture.",
                "citation_inflation": "Extra citations dilute useful links on this fixture.",
                "remove_S2": "Available context changes grounding without changing claim text.",
            }[name],
            "limitation": "Metrics aggregate AI-assisted synthetic labels, not inferred truth.",
            "interpretation_status": "author review required",
        })

    queries = (*CLAIMS[:2], Claim("C-neutral", "Employees receive a bonus for unused vacation days."))
    similarity = {
        "hypothesis": "Lexical similarity can rank a contradicting source first.",
        "configuration": {"queries": [asdict(claim) for claim in queries],
                          "fit": "source texts only; default sklearn TfidfVectorizer",
                          "tie_policy": "source input order"},
        "result": rank_evidence(queries, SOURCES),
        "annotation_sidecar": {"C1": "S1 supports", "C2": "S1 contradicts",
                               "C-neutral": "No source establishes a bonus"},
        "interpretation_candidate": "High lexical overlap can coexist with contradiction or missing evidence.",
        "interpretation_status": "author review required",
        "limitation": "Three designed queries; no NLI, embedding or real LLM evaluation.",
    }
    references = [make_reference(source, 0, len(source.text)) for source in SOURCES]
    forged = replace(references[0], quote=CLAIMS[1].text)
    provenance = {
        "hypothesis": "Exact span checks can detect quote tampering without semantic inference.",
        "configuration": {"references": [asdict(ref) for ref in references],
                          "tampered_reference": asdict(forged)},
        "result": {"original_issues": [audit_reference(ref, SOURCES) for ref in references],
                   "tampered_issues": audit_reference(forged, SOURCES)},
        "interpretation_candidate": "Integrity checks detect altered quotations but do not establish support.",
        "interpretation_status": "author review required",
        "limitation": "Hashes bind the supplied snapshot, not source authenticity or authority.",
    }
    fixture = serialize_inputs(CLAIMS, SOURCES, JUDGMENTS)
    fingerprint = hashlib.sha256(json.dumps(fixture, sort_keys=True).encode()).hexdigest()
    return {
        "schema_version": 1, "data_kind": "synthetic fictional HR policy",
        "fixture_sha256": fingerprint, "fixture": fixture,
        "versions": {"python": platform.python_version(), "scikit-learn": version("scikit-learn"),
                     "numpy": version("numpy")},
        "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ("example.py", "from_scratch.py")},
        "randomness": "none", "scenarios": scenarios,
        "similarity_diagnostic": similarity, "provenance_diagnostic": provenance,
        "interpretation_status": "author review required",
    }


def write_record(record: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    path = output_dir / f"grounding-{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    payload = {**record, "executed_at_utc": now.isoformat()}
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs")
    args = parser.parse_args()
    record = run_diagnostics()
    for scenario in record["scenarios"]:
        print(scenario["name"], json.dumps(scenario["result"]["metrics"], sort_keys=True))
    for row in record["similarity_diagnostic"]["result"]:
        print("similarity", row["claim_id"], row["ranking"][0])
    print("provenance", record["provenance_diagnostic"]["result"])
    print("Record:", write_record(record, args.output_dir))
    print("Synthetic annotations and interpretations: author review required.")


if __name__ == "__main__":
    main()
