"""Authored synthetic scenarios, not vendor specifications or legal advice."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    category: str
    text: str
    version: str = "2026-12"

    @property
    def source(self):
        return f"synthetic://rag-lab/{self.document_id}/{self.version}"


CORPUS = (
    Document("cloud-01", "Shared cloud capacity", "Cloud", "The synthetic platform pools compute capacity across projects. Operators monitor utilization and set spending limits. Scaling resources does not remove application errors."),
    Document("run-01", "Cloud Run deployment scenario", "Serverless", "In this fictional Cloud Run exercise, containers serve HTTP requests. Revision CR-417 receives production traffic only after a health check. Operators configure concurrency separately from request timeout."),
    Document("run-02", "Serverless retry policy", "Serverless", "A synthetic serverless worker retries failed deliveries. Requests carrying key JOB-42 are idempotent. Duplicate deliveries with that key must not create a second invoice.\n\nA timeout alone does not prove that the first delivery failed."),
    Document("vertex-01", "Vertex AI training scenario", "ML", "In this fictional Vertex AI exercise, training jobs consume labeled examples. Dataset DS-81 is frozen before evaluation. The held out split must not be used to select hyperparameters."),
    Document("vertex-02", "Model release checks", "ML", "Model release ML-208 compares predictions against a labeled validation set. Training loss alone does not establish deployment quality. Operators inspect drift after release."),
    Document("bq-01", "BigQuery reporting scenario", "Analytics", "In this fictional BigQuery exercise, analytical SQL aggregates warehouse tables. Partition filters restrict the records scanned. Monthly reporting uses event timestamps rather than ingestion timestamps."),
    Document("bq-02", "Warehouse cost ambiguity", "Analytics", "Query cost in the synthetic warehouse depends on the configured billing model. A small returned result does not imply a small scan. SQL statement BQ-512 filters partitions before aggregation."),
    Document("ocr-01", "Document AI ingestion scenario", "OCR", "In this fictional Document AI exercise, OCR extracts text from scanned pages. Page identifiers and reading order remain attached to extracted text. The parser flags uncertain characters rather than silently repairing identifiers."),
    Document("ocr-02", "Table extraction exception", "OCR", "Table extraction preserves column headings and row identifiers. Removing repeated headings may detach units from numerical values. Code ART-17 must remain unchanged even when OCR reports uncertainty."),
    Document("vec-01", "Vector index contract", "Vectors", "The synthetic vector index stores chunk vectors with source metadata. Query and document encoders must occupy a compatible space. Equal vector dimensions alone do not establish compatibility."),
    Document("vec-02", "Sparse versus dense retrieval", "Vectors", "Sparse lexical retrieval preserves exact identifiers such as JOB-42. Dense retrieval can connect paraphrases without shared words. Both representations require relevance evaluation on the target questions."),
    Document("fin-01", "Financial reporting window", "Finance", "The synthetic financial report closes on day 5 of each month. Late adjustments require approval from the reporting owner. This reporting rule does not apply to model deployment."),
    Document("fin-02", "Invoice retry audit", "Finance", "The invoice audit records every delivery attempt and idempotency key. A repeated payment request must be checked against the ledger. The audit does not define the worker retry policy."),
    Document("legal-01", "Fictional article applicability", "Legal", "Fictional article ART-17 applies only to records created after the revision date. Earlier records follow the archived procedure. These invented rules are not legislation or legal guidance."),
    Document("legal-02", "Fictional document access", "Legal", "Restricted legal documents require a case membership check before retrieval. Similarity scores do not grant access. Case CASE-81 is a synthetic identifier without personal information."),
    Document("cloud-02", "Cloud cost versus finance close", "Cloud", "Cloud cost reports summarize infrastructure spending. Financial closing schedules are maintained separately by the reporting owner. A shared word such as report does not establish matching evidence."),
)


@dataclass(frozen=True)
class Question:
    query_id: str
    kind: str
    text: str
    evidence: tuple[tuple[str, str], ...]


QUESTIONS = (
    Question("Q01", "keyword", "What happens before revision CR-417 receives traffic?", (("run-01", "Revision CR-417 receives production traffic only after a health check."),)),
    Question("Q02", "paraphrase", "How do we stop processing a retried job from billing twice?", (("run-02", "Requests carrying key JOB-42 are idempotent. Duplicate deliveries with that key must not create a second invoice."),)),
    Question("Q03", "identifier", "What is the rule for JOB-42 duplicate deliveries?", (("run-02", "Requests carrying key JOB-42 are idempotent. Duplicate deliveries with that key must not create a second invoice."),)),
    Question("Q04", "keyword", "How does analytical SQL reduce records scanned?", (("bq-01", "Partition filters restrict the records scanned."),)),
    Question("Q05", "paraphrase", "How should a parser handle dubious letters in a scanned identifier?", (("ocr-01", "The parser flags uncertain characters rather than silently repairing identifiers."),)),
    Question("Q06", "ambiguous", "When does the report close and who approves late adjustments?", (("fin-01", "The synthetic financial report closes on day 5 of each month. Late adjustments require approval from the reporting owner."),)),
    Question("Q07", "multi-evidence", "How should we validate ML-208 and avoid tuning on held out data?", (("vertex-02", "Model release ML-208 compares predictions against a labeled validation set."), ("vertex-01", "The held out split must not be used to select hyperparameters."))),
    Question("Q08", "multi-evidence", "What must survive OCR and how is ART-17 applied to older records?", (("ocr-02", "Code ART-17 must remain unchanged even when OCR reports uncertainty."), ("legal-01", "Fictional article ART-17 applies only to records created after the revision date. Earlier records follow the archived procedure."))),
    Question("Q09", "keyword", "Do equal vector dimensions establish encoder compatibility?", (("vec-01", "Query and document encoders must occupy a compatible space. Equal vector dimensions alone do not establish compatibility."),)),
    Question("Q10", "keyword", "What check is required before retrieving restricted legal documents?", (("legal-02", "Restricted legal documents require a case membership check before retrieval."),)),
    Question("Q11", "out-of-domain", "zebras migrate across savannahs", ()),
    Question("Q12", "unanswerable", "What is the approved Cloud Run price for contract PRICE-999?", ()),
)

NOISY_SOURCE = """SYNTHETIC SCAN — Training copy
Page 1 of 2
SECTION: Extraction checks
  Code   ART-17 must remain unchanged even when OCR reports uncertainty.
The scan reads ART-I7 in this line; its intended spelling is unknown.
The table heading is Amount USD. Row R-81 contains 120.
CONFIDENTIALITY: fictional exercise only
Page 2 of 2
SYNTHETIC SCAN — Training copy
SECTION: Extraction checks
  Code   ART-17 must remain unchanged even when OCR reports uncertainty.
CONFIDENTIALITY: fictional exercise only"""
