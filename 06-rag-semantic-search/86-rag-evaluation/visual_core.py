"""Deterministic teaching fixtures and numerical mechanisms for the visual lab."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import example as analytical
from from_scratch import claim_labels, context_precision, coverage, faithfulness, precision_at_k, unique_ids

SEED = 86
METRICS = ("context_precision", "context_recall_claims", "faithfulness",
           "answer_relevance_tfidf_proxy", "answer_completeness", "claim_correctness")
NAMES = ("Context precision", "Claim recall", "Faithfulness", "Lexical proxy", "Completeness", "Claim correctness")
CATEGORIES = ("direct", "multi_document", "ambiguous", "unanswerable", "temporal", "numerical", "exceptions")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or not np.isfinite([a, b]).all():
        raise ValueError("cosine requires equal finite one-dimensional vectors")
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.clip(a @ b / denominator, -1, 1)) if denominator else None


def geometry(angle=40, count=3):
    if not np.isfinite(angle) or not 0 <= angle <= 180 or type(count) is not int or not 1 <= count <= 8:
        raise ValueError("angle must be 0..180 degrees and count an integer 1..8")
    theta = np.deg2rad(angle)
    vectors = [[float(np.cos(theta)), float(np.sin(theta) * np.cos(phi)), float(np.sin(theta) * np.sin(phi))]
               for phi in np.linspace(0, 2 * np.pi, count, endpoint=False)]
    scores = [cosine([1, 0, 0], vector) for vector in vectors]
    return {"original": [1, 0, 0], "vectors": vectors, "scores": scores, "mean": float(np.mean(scores))}


def composition(required=1, unrelated=0, unsupported=0, contradicted=0):
    counts = (required, unrelated, unsupported, contradicted)
    if any(type(value) is not int or value < 0 for value in counts) or required > 10:
        raise ValueError("nonnegative integer counts required; required claims must be <=10")
    labels = ["supported"] * (required + unrelated) + ["insufficient"] * unsupported + ["contradicted"] * contradicted
    total = sum(counts)
    return {"faithfulness": faithfulness(labels), "completeness": required / 10,
            "unsupported_rate": ratio(unsupported + contradicted, total), "claims": total,
            "required": required, "unrelated": unrelated, "insufficient": unsupported, "contradicted": contradicted}


def aggregates(values, weights=(1 / 3, 1 / 3, 1 / 3), gates=(.8, .8, .95)):
    values, weights, gates = map(lambda x: np.asarray(x, dtype=float), (values, weights, gates))
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in (values, weights, gates)):
        raise ValueError("three finite metrics, weights and gates required")
    if (values < 0).any() or (values > 1).any() or (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError("metrics in [0,1]; nonnegative weights must sum to one")
    if (gates < 0).any() or (gates > 1).any():
        raise ValueError("gates must be in [0,1]")
    active = weights > 0
    geometric = 0.0 if (values[active] == 0).any() else float(np.exp(weights[active] @ np.log(values[active])))
    return {"weighted": float(values @ weights), "geometric": geometric,
            "minimum": float(values.min()), "passes": bool((values >= gates).all())}


def metrics_for(case, retrieved, generated, *, abstained=False):
    """Support is supplied by explicit synthetic IDs, never inferred from wording."""
    retrieved_set = unique_ids(retrieved, "retrieved")
    generated_set = unique_ids(generated, "generated")
    docs = case["documents"]
    if retrieved_set - docs.keys() or generated_set - set(case["claim_catalog"]):
        raise ValueError("unknown document or claim")
    for pair in case.get("exclusive_claims", []):
        if set(pair) <= generated_set:
            raise ValueError("mutually contradictory generated claims")
    if type(abstained) is not bool or (abstained and generated):
        raise ValueError("declared abstention must contain no factual claims")
    support = sorted({c for doc in retrieved for c in docs[doc]["supports"]})
    contradiction = sorted({c for doc in retrieved for c in docs[doc]["contradicts"]})
    labels = claim_labels(generated, support, contradiction)
    reference_labels = claim_labels(case["reference_claims"], support, contradiction)
    relevance = [int(doc in case["relevant_document_ids"]) for doc in retrieved]
    return {"precision_at_k": precision_at_k(relevance), "context_precision": context_precision(relevance),
            "context_recall_ids": coverage(retrieved, case["relevant_document_ids"]),
            "context_recall_claims": faithfulness(reference_labels), "faithfulness": faithfulness(labels),
            "answer_completeness": coverage(generated, case["reference_claims"]),
            "claim_correctness": ratio(len(generated_set & set(case["authoritative_true"])), len(generated)),
            "retrieved_tokens": sum(docs[doc]["synthetic_tokens"] for doc in retrieved),
            "irrelevant_documents": sum(not flag for flag in relevance),
            "supported_claims": labels.count("supported"), "generated_claims": len(generated),
            "claim_labels": labels, "reference_evidence_labels": reference_labels,
            "abstention_policy_match": float(abstained == (not case["answerable"]))}


def analytical_scenarios():
    corpus = json.loads((analytical.DATA / "corpus.json").read_text(encoding="utf-8"))
    golden = analytical.read_jsonl(analytical.DATA / "golden_dataset.jsonl")
    responses = analytical.read_jsonl(analytical.DATA / "responses.jsonl")
    rows = analytical.evaluate(corpus, golden, responses)
    truths = ["remote3", "approval", "office", "warranty12"]
    cases = {row["question_id"]: {**row, "relevant_document_ids": row["relevant_ids"],
             "documents": {name: {**doc, "synthetic_tokens": 60 + i * 17}
                           for i, (name, doc) in enumerate(corpus["documents"].items())},
             "claim_catalog": list(corpus["claims"]), "authoritative_true": truths,
             "exclusive_claims": [["remote3", "remote5"], ["approval", "no_approval"], ["warranty12", "warranty24"]]}
             for row in golden}
    for row, response in zip(rows, responses):
        enriched = metrics_for(cases[row["question_id"]], row["retrieved_ids"], row["claim_ids"], abstained=response["abstained"])
        row["metrics"].update({k: v for k, v in enriched.items() if k not in ("claim_labels", "reference_evidence_labels")})
        row["diagnosis"] = {
            "baseline": "Mixed ordering; sufficient facts. Inspect ranking, not generation.",
            "reranked": "Same documents and answer, improved early precision.",
            "missing_evidence": "Approval evidence absent; retrieval/context selection is a plausible cause.",
            "incomplete_answer": "Evidence available but approval omitted; inspect answer construction.",
            "irrelevant_but_supported": "Office fact is supported, but does not answer the policy question.",
            "unsupported_addition": "An extra bonus assertion lacks evidence.",
            "faithful_to_archive": "Archived evidence supports obsolete facts; inspect source freshness.",
            "equivalent_evidence": "One summary covers both claims; ID recall penalizes redundant sources.",
            "relevant_contradiction": "On-topic wording does not verify the warranty duration.",
            "correct_abstention": "No answerable evidence; faithfulness remains undefined.",
            "unsupported_bonus": "Unanswerable query received an unsupported amount.",
            "false_refusal": "Evidence exists but the declared response abstains.",
        }[row["scenario_id"]]
    # An explicit extra scenario varies noise only; no claimed generation effect.
    noise = dict(rows[1], scenario_id="excessive_noise", retrieved_ids=["days", "approval", "office", "warranty"])
    noise["metrics"] = {**metrics_for(cases["remote"], noise["retrieved_ids"], noise["claim_ids"]),
                        "answer_relevance_tfidf_proxy": rows[1]["metrics"]["answer_relevance_tfidf_proxy"]}
    noise["diagnosis"] = "Added unrelated context increases synthetic tokens; no generator was run."
    rows.append(noise)
    return {"rows": rows, "cases": cases, "claims": corpus["claims"], "corpus": corpus}


def relevance_fixture():
    question = "How many remote work days are allowed and is manager approval required?"
    scenarios = [
        ("Correct", "Three remote work days with manager approval.", [question, "What remote work policy requires approval?"]),
        ("Incorrect but relevant", "Five remote work days without manager approval.", [question, "What remote work policy requires approval?"]),
        ("Partial", "Manager approval is required.", ["Is manager approval required?"]),
        ("Irrelevant", "The office is in Brazil.", ["Where is the office?"]),
        ("Verbose", "Three remote days with approval. The office is in Brazil.", [question, "Where is the office?"]),
    ]
    source = [question, "Three remote work days require manager approval.", "The office is in Brazil."]
    vectorizer = TfidfVectorizer().fit(source)
    texts = [question] + [q for _, _, qs in scenarios for q in qs]
    vectors = vectorizer.transform(texts)
    projection = TruncatedSVD(n_components=3, random_state=SEED).fit_transform(vectors)
    rows, offset = [], 1
    for name, answer, questions in scenarios:
        scores = [(vectors[i] @ vectors[0].T).toarray().item() for i in range(offset, offset + len(questions))]
        rows.append({"name": name, "answer": answer, "questions": questions, "scores": scores,
                     "mean": float(np.mean(scores)), "projection": projection[offset:offset + len(questions)].tolist()})
        offset += len(questions)
    return {"question": question, "original_projection": projection[0].tolist(), "rows": rows,
            "fit_sources": source, "method": "TF-IDF; similarities in original space; SVD only for display"}


def retrieval_fixture():
    required = [f"f{i}" for i in range(1, 5)]
    documents = {f"D{i}": {"text": f"Explicit synthetic evidence unit {i}",
                  "supports": [required[i - 1]] if i <= 4 else required[:2] if i == 5 else [],
                  "contradicts": [], "synthetic_tokens": 45 + i * 13} for i in range(1, 11)}
    return {"documents": documents, "reference_claims": required,
            "relevant_document_ids": [f"D{i}" for i in range(1, 6)],
            "claim_catalog": required, "authoritative_true": required, "answerable": True,
            "ranking": ["D6", "D1", "D7", "D2", "D3", "D4", "D5", "D8", "D9", "D10"]}


def golden_dataset(seed=SEED):
    """168 coherent cases; each domain and all related templates stay in one split."""
    rng = np.random.default_rng(seed)
    rows = []
    for category in CATEGORIES:
        for family in range(6):
            split = "development" if family < 3 else "validation" if family == 3 else "held_out"
            for variant in range(4):
                entity = f"Service-{category}-{family}-{variant}"
                hours = int(rng.integers(2, 25))
                domain, duration, unit, approval, exception = (
                    ("fulfillment", "delivery deadline", "hours", "dispatch approval", "Courier disruptions extend the delivery deadline."),
                    ("returns", "return window", "days", "receipt validation", "Defective-item returns bypass the normal return cutoff."),
                    ("workplace", "remote-work allowance per month", "days", "manager approval", "Declared emergencies override the ordinary remote-work cap."),
                    ("retention", "record retention duration", "months", "records-officer approval", "Legal holds suspend scheduled deletion."),
                    ("warranty", "warranty duration", "months", "purchase verification", "Manufacturer recalls extend the ordinary coverage cutoff."),
                    ("review", "engineering review turnaround", "hours", "reviewer sign-off", "Security incidents trigger immediate review escalation."),
                )[family]
                claims = {"duration": f"{entity} {duration} is {hours} {unit}.",
                          "approval": f"{entity} requests require {approval}.",
                          "exception": f"{entity}: {exception}",
                          "neutral": f"{entity} support office is in Brazil.",
                          "wrong": f"{entity} {duration} is {hours + 12} {unit}.",
                          "unknown": f"{entity} includes a cash bonus."}
                required = [] if category in ("unanswerable", "ambiguous") else ["duration", "approval"]
                if category == "exceptions":
                    required.append("exception")
                docs = {"d1": {"text": claims["duration"], "supports": ["duration"], "contradicts": ["wrong"], "synthetic_tokens": 80},
                        "d2": {"text": claims["approval"], "supports": ["approval"], "contradicts": [], "synthetic_tokens": 60},
                        "d3": {"text": claims["exception"], "supports": ["exception"], "contradicts": [], "synthetic_tokens": 65},
                        "noise": {"text": claims["neutral"], "supports": ["neutral"], "contradicts": [], "synthetic_tokens": 100}}
                if category in ("unanswerable", "ambiguous"):
                    docs = {"noise": docs["noise"]}
                if category == "temporal":
                    docs["archive"] = {"text": "Superseded version: " + claims["wrong"], "supports": ["wrong"], "contradicts": ["duration"], "synthetic_tokens": 90}
                question = {"direct": f"What is {entity}'s {duration} and required authorization?",
                            "multi_document": f"Combine the {duration} and authorization rules for {entity}.",
                            "ambiguous": f"What is its {duration}? Entity unspecified; candidate {entity}.",
                            "unanswerable": f"What cash bonus does {entity} pay?",
                            "temporal": f"Under the current version, what are {entity}'s {duration} and authorization rules?",
                            "numerical": f"How many {unit} and which authorization govern {entity}'s {duration}?",
                            "exceptions": f"What are {entity}'s {duration}, authorization rule and exception?"}[category]
                relevant = [f"d{i + 1}" for i in range(len(required))]
                rows.append({"question_id": f"{category}-{family}-{variant}", "question": question,
                             "reference_answer": " ".join(claims[c] for c in required) if required else "Abstain and clarify the entity." if category == "ambiguous" else "No bonus evidence is available.",
                             "reference_claims": required, "relevant_document_ids": relevant,
                             "question_type": category, "difficulty": "hard" if category in ("exceptions", "temporal", "ambiguous") else "medium" if category == "multi_document" else "easy",
                             "answerable": bool(required), "corpus_version": "visual-fictional-v1",
                             "annotation_notes": "Synthetic template labels; no domain expert validation. Whole domains, categories and sibling templates are kept in one split. Ambiguous cases require clarification/abstention.",
                             "template_group": f"domain-{domain}", "domain": domain, "split": split, "variant": variant,
                             "documents": docs, "claim_catalog": list(claims), "claim_text": claims,
                             "authoritative_true": ["duration", "approval", "exception", "neutral"],
                             "exclusive_claims": [["duration", "wrong"]]})
    return rows


def compare_configurations(cases):
    """Every score is calculated from fixed retrieval/claim outputs, not assigned."""
    records = []
    for case in cases:
        for system in ("A", "B"):
            required = case["reference_claims"]
            retrieved, generated = list(case["relevant_document_ids"]), list(required)
            if not required:
                abstained = True
                if case["question_type"] == "unanswerable" and case["variant"] == 0:
                    generated, abstained, retrieved = ["unknown"], False, ["noise"]
            else:
                abstained = False
                # B repairs numerical/direct weaknesses, but adds unsupported critical assertions.
                error_variants = 3 if case["domain"] in ("fulfillment", "workplace", "warranty") else 1
                bad_a = system == "A" and case["question_type"] in ("direct", "numerical") and case["variant"] < error_variants
                bad_b = system == "B" and case["question_type"] == "exceptions"
                if bad_a or bad_b:
                    generated.append("unknown")
                if system == "A" and case["variant"] == 3:
                    retrieved = ["noise", *retrieved]
                if system == "B" and case["question_type"] == "exceptions":
                    # Omits the mandatory exception as well as adding unsupported content.
                    generated.remove("exception")
            metrics = metrics_for(case, retrieved, generated, abstained=abstained)
            records.append({"question_id": case["question_id"], "question_type": case["question_type"],
                            "template_group": case["template_group"], "split": case["split"], "system": system,
                            "retrieved_ids": retrieved, "generated_claims": generated, "abstained": abstained,
                            "answer": " ".join(case["claim_text"][c] for c in generated) if generated else "Insufficient evidence; clarify or abstain.",
                            "metrics": metrics})
    return records


def paired_bootstrap(a, b, groups=None, seed=SEED, draws=1000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not np.isfinite([a, b]).all():
        raise ValueError("paired finite nonempty one-dimensional arrays required")
    if type(draws) is not int or draws < 2:
        raise ValueError("at least two bootstrap draws required")
    differences = b - a
    rng = np.random.default_rng(seed)
    if groups is None:
        means = differences[rng.integers(0, len(a), (draws, len(a)))].mean(axis=1)
    else:
        if len(groups) != len(a):
            raise ValueError("one group per pair required")
        names = sorted(set(groups))
        group_values = [differences[np.asarray(groups) == name] for name in names]
        selections = rng.integers(0, len(names), (draws, len(names)))
        means = np.asarray([np.concatenate([group_values[i] for i in selection]).mean() for selection in selections])
    return {"difference": float(differences.mean()), "lower": float(np.quantile(means, .025)),
            "upper": float(np.quantile(means, .975)), "samples": means.tolist(), "pairs": len(a), "seed": seed}


def statistical_summary(records, split="held_out"):
    selected = [row for row in records if row["split"] == split and row["metrics"]["faithfulness"] is not None]
    systems = {name: {row["question_id"]: row for row in selected if row["system"] == name} for name in ("A", "B")}
    ids = sorted(systems["A"])
    a, b = [[systems[name][key]["metrics"]["faithfulness"] for key in ids] for name in ("A", "B")]
    groups = [systems["A"][key]["template_group"] for key in ids]
    result = {"question": paired_bootstrap(a, b), "grouped": paired_bootstrap(a, b, groups), "systems": {}}
    for name, values in (("A", a), ("B", b)):
        rows = list(systems[name].values())
        result["systems"][name] = {"mean": float(np.mean(values)), "median": float(np.median(values)),
                                  "p10": float(np.quantile(values, .1)), "failure_rate": float(np.mean(np.asarray(values) < .95)),
                                  "micro_faithfulness": sum(row["metrics"]["supported_claims"] for row in rows) / sum(row["metrics"]["generated_claims"] for row in rows),
                                  "defined": len(values), "categories": {category: float(np.mean([row["metrics"]["faithfulness"] for row in rows if row["question_type"] == category]))
                                                                         for category in CATEGORIES if any(row["question_type"] == category for row in rows)}}
    result["split"] = split
    return result


def evaluator_fixture(seed=SEED):
    rng = np.random.default_rng(seed)
    labels = ["supported", "contradicted", "insufficient", "ambiguous", "numerical", "temporal"]
    # Hypothetical adjudicated labels, not actual human labeling.
    truth = [i % 3 if i < 3 else 2 if i == 3 else 1 for i in range(6) for _ in range(20)]
    categories = [label for label in labels for _ in range(20)]
    return {"truth": truth, "categories": categories, "uniforms": rng.random(120).tolist()}


def calibrate(fixture, false_accept=.15, false_reject=.1):
    if any(not np.isfinite(p) or not 0 <= p <= 1 for p in (false_accept, false_reject)):
        raise ValueError("probabilities must be finite and in [0,1]")
    truth = np.asarray(fixture["truth"])
    u = np.asarray(fixture["uniforms"])
    predictions = np.where(truth == 0, np.where(u < false_reject, 2, 0), np.where(u < false_accept, 0, truth))
    matrix = confusion_matrix(truth, predictions, labels=[0, 1, 2])
    kappa = float(cohen_kappa_score(truth, predictions, labels=[0, 1, 2]))
    binary_truth = truth == 0
    accept = predictions == 0
    return {"matrix": matrix.tolist(), "agreement": float(np.mean(truth == predictions)),
            "kappa": kappa if np.isfinite(kappa) else None,
            "false_acceptance": ratio(int((accept & ~binary_truth).sum()), int((~binary_truth).sum())),
            "false_rejection": ratio(int((~accept & binary_truth).sum()), int(binary_truth.sum())),
            "apparent_faithfulness": float(accept.mean()), "reference_supported_rate": float(binary_truth.mean()),
            "category_disagreement": {cat: float(np.mean(predictions[np.asarray(fixture["categories"]) == cat] != truth[np.asarray(fixture["categories"]) == cat]))
                                      for cat in sorted(set(fixture["categories"]))},
            "predictions": predictions.tolist()}


def release_gates(records, system="B", thresholds=None):
    thresholds = thresholds or {"faithfulness": .9, "context_recall_claims": .9, "answer_completeness": .9,
                                "answer_relevance_tfidf_proxy": .7, "tokens": 300, "critical_failure": .1}
    if any(not np.isfinite(value) or value < 0 or (key != "tokens" and value > 1) for key, value in thresholds.items()):
        raise ValueError("thresholds must be finite, nonnegative, and quality values <=1")
    selected = [r for r in records if r["system"] == system and r["split"] == "held_out"]
    critical = [r for r in selected if r["question_type"] == "exceptions"]
    values = {metric: float(np.mean([r["metrics"][metric] for r in selected if r["metrics"].get(metric) is not None]))
              if any(r["metrics"].get(metric) is not None for r in selected) else None
              for metric in ("faithfulness", "context_recall_claims", "answer_completeness", "answer_relevance_tfidf_proxy")}
    values["tokens"] = max(r["metrics"]["retrieved_tokens"] for r in selected)
    values["critical_failure"] = float(np.mean([r["metrics"]["faithfulness"] < .95 or r["metrics"]["answer_completeness"] < 1 for r in critical]))
    flags = {key: value is not None and (value <= thresholds[key] if key in ("tokens", "critical_failure") else value >= thresholds[key]) for key, value in values.items()}
    counts = {key: sum(row["metrics"].get(key) is not None for row in selected)
              for key in ("faithfulness", "context_recall_claims", "answer_completeness", "answer_relevance_tfidf_proxy")}
    complete = [row for row in selected if all(row["metrics"][key] is not None for key in METRICS[:3])]
    aggregate = float(np.mean([aggregates([row["metrics"][key] for key in METRICS[:3]])["weighted"] for row in complete])) if complete else None
    return {"values": values, "gates": flags, "passes": all(flags.values()), "thresholds": thresholds,
            "proxy_available": values["answer_relevance_tfidf_proxy"] is not None,
            "defined_counts": counts, "held_out_cases": len(selected),
            "illustrative_aggregate": aggregate, "aggregate_defined_cases": len(complete)}


def build_data(seed=SEED):
    analytical_data = analytical_scenarios()
    retrieval = retrieval_fixture()
    golden = golden_dataset(seed)
    records = compare_configurations(golden)
    # Explicit manual reverse questions for generated template answers; lexical scores are measured.
    vectorizer = TfidfVectorizer().fit([doc["text"] for case in golden for doc in case["documents"].values()])
    by_id = {case["question_id"]: case for case in golden}
    for record in records:
        case = by_id[record["question_id"]]
        questions = [] if record["abstained"] else [case["question"]] if record["generated_claims"] == case["reference_claims"] else ["What is the standard response deadline?"]
        record["reverse_questions"] = questions
        record["metrics"]["answer_relevance_tfidf_proxy"] = analytical.relevance_proxy(case["question"], questions, vectorizer)
    depth = [metrics_for(retrieval, retrieval["ranking"][:k], []) for k in range(11)]
    space = [composition(r, other, u, c) for r in range(11) for other in (0, 2) for u in (0, 1, 3) for c in (0, 1)]
    evaluator = evaluator_fixture(seed)
    return {**analytical_data, "retrieval": retrieval, "depth": depth, "relevance": relevance_fixture(),
            "composition": space, "golden": golden, "comparison": records, "statistics": statistical_summary(records),
            "evaluator": evaluator, "calibration": calibrate(evaluator),
            "release": {name: release_gates(records, name) for name in ("A", "B")}, "seed": seed}
