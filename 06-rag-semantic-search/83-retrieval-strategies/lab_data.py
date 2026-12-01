"""Fixed fictional retrieval units and score-independent assistant-authored qrels."""

from __future__ import annotations


# Each pair describes one intent using different vocabulary. Identifiers are fictional.
DOMAINS = [
    ("environmental-regulations", "REG-F83 ART-12", "The fictional regulation REG-F83 ART-12 requires a habitat inspection before issuing a site permit.", "Survey the wildlife area before approving a development license."),
    ("administrative-penalties", "PEN-203", "Penalty notice PEN-203 allows the recipient to submit mitigating circumstances for review.", "A sanctioned party may present reasons for reducing the imposed fine."),
    ("legal-appeals", "APL-118", "File an administrative appeal against an environmental fine using the fictional APL-118 review form.", "Challenge the ecological sanction by sending a formal objection to the review board."),
    ("judicial-procedures", "COURT-51", "The fictional court filing COURT-51 requires a signed witness statement and a hearing request.", "Ask the tribunal to hear the case and attach sworn testimony."),
    ("software-engineering", "MIG-90", "Before a database schema migration MIG-90, take a backup and test restoration.", "Preserve a recoverable copy of stored records before changing table definitions."),
    ("technical-documentation", "NET-208", "For NET-208 connection timeout, inspect the network route and retry the request with backoff.", "When a remote connection expires, check connectivity and wait longer between attempts."),
    ("product-identifiers", "SKU-Z83", "Product SKU-Z83 is a blue optical scanner with a duplex feeder. SKU-Z84 is a different red model.", "The blue two-sided image capture device can feed both sides of a page."),
    ("document-processing-ocr", "ERR-417", "ERR-417 indicates an OCR input encoding failure. Convert the file to UTF-8 before rerunning recognition.", "Repair the character format of a scanned document before extracting its printed text."),
    ("financial-administration", "INV-610", "Reconcile invoice INV-610 by matching its total to the purchase order and payment ledger.", "Check that the supplier bill agrees with the order amount and recorded disbursement."),
    ("environmental-conservation", "BIO-72", "Conservation plan BIO-72 protects biodiversity by restoring wildlife habitats and ecological corridors.", "Reconnect damaged ecosystems so native species can recover and move safely."),
]


def make_corpus() -> list[dict]:
    documents = []
    for domain_index, (topic, identifier, canonical, paraphrase) in enumerate(DOMAINS):
        texts = [canonical, paraphrase,
                 f"Keyword frequency inventory for {topic}: {' / '.join(reversed(canonical.split()))} No procedural passage is stored in this word-count entry.",
                 canonical + " Follow the documented verification checklist.",
                 canonical + (" Background record: archive inventory lists document owners and revision history." * 7),
                 canonical + " " + (identifier + " ") * 18,
                 canonical + " Copy retained for review.", canonical, canonical, canonical]
        for variant, text in enumerate(texts):
            documents.append({
                "document_id": f"D{domain_index * 10 + variant + 1:03d}", "text": text,
                "topic": topic, "jurisdiction": "region-b" if variant == 9 else "region-a",
                "tenant_id": "beta" if variant == 7 else "alpha",
                "document_type": "manual" if domain_index in (4, 5, 6, 7) else "policy",
                "year": 2020 + variant, "status": "inactive" if variant == 8 else "active",
                "variant": ["canonical", "paraphrase", "keyword-trap", "short", "long",
                            "repeated", "near-duplicate", "other-tenant", "inactive", "other-region"][variant],
            })
    return documents


def make_queries() -> list[dict]:
    # Fixed split by query ID, specified before any embeddings or retrieval results.
    definitions = [
        ("Q01", "paraphrase", "How can I challenge an ecological sanction?", [2], "development"),
        ("Q02", "identifier", "ERR-417", [7], "development"),
        ("Q03", "keyword", "database migration backup restoration", [4], "development"),
        ("Q04", "conceptual", "How do native species recover in damaged ecosystems?", [9], "development"),
        ("Q05", "ambiguous", "What should be reviewed before approval?", [0, 1], "development"),
        ("Q06", "metadata", "How can I reduce an administrative fine?", [1], "development"),
        ("Q07", "identifier", "SKU-Z83", [6], "held-out"),
        ("Q08", "identifier", "REG-F83 ART-12 habitat permit", [0], "held-out"),
        ("Q09", "keyword", "OCR input encoding failure UTF-8", [7], "held-out"),
        ("Q10", "paraphrase", "How do I check a supplier bill against recorded payments?", [8], "held-out"),
        ("Q11", "metadata", "How do I request a court hearing with witness testimony?", [3], "held-out"),
        ("Q12", "unsupported", "What is the orbital period of Neptune?", [], "held-out"),
    ]
    queries = []
    for query_id, kind, text, domains, split in definitions:
        qrels = {}
        for domain in domains:
            for variant in range(10):
                # Trap text contains a quoted instruction, but is judged only weakly
                # topical. Identifier queries exclude the identifier-free paraphrase.
                grade = 0 if variant == 2 or (kind == "identifier" and variant == 1) else (1 if variant == 6 else 2)
                if grade:
                    qrels[f"D{domain * 10 + variant + 1:03d}"] = grade
        queries.append({"query_id": query_id, "kind": kind, "text": text,
                        "split": split, "qrels": qrels,
                        "constraints": {"document_type": "policy"} if kind == "metadata" else {}})
    return queries


DEFAULT_FILTERS = {"tenant_id": "alpha", "jurisdiction": "region-a",
                   "status": "active", "document_type": "all", "year_min": 2020, "year_max": 2029}
