"""Fixed fictional procedures, explicit fixture labels and illustrative geometry."""

from dataclasses import asdict, dataclass
import numpy as np

from from_scratch import unit_rows


@dataclass(frozen=True)
class LabDocument:
    id: str
    text: str
    category: str
    role: str
    vector: tuple[float, float, float]


def documents() -> list[LabDocument]:
    # All deadlines, entities and regulations are invented for this fixture.
    rows = [
        ("appeal", "Appeal rule A dated 2026: an administrative appeal against an environmental fine must be filed within 20 days of notification. The registry stores photographs.", "deadline", "direct", (1, .12, .05)),
        ("copy", "An administrative appeal against an environmental fine must be filed within 20 days of notification. The rule applies to agency A under regulation A dated 2026.", "deadline", "duplicate", (1, .13, .06)),
        ("payment", "Environmental fine payment deadline: pay within 30 days of notification. Payment does not constitute filing an administrative appeal.", "payment", "hard negative", (1, .02, 0)),
        ("outage", "The appeal filing deadline may be extended if a documented portal outage prevents submission. This exception requires an outage certificate. Approval is not automatic. The registry archives daily logs.", "exception", "complementary", (.7, .7, .1)),
        ("forms", "An administrative appeal requires a signed form and supporting documents identifying the fine. A representative must attach a signed authorization. The appeal deadline is specified in regulation A.", "documentation", "direct", (.7, -.4, .4)),
        ("old", "Outdated regulation Z dated 2018 stated an administrative appeal filing deadline of 45 days. It was replaced by regulation A dated 2026 and is not applicable to current filings.", "outdated", "hard negative", (.98, .05, .03)),
        ("ban", "Under regulation A, an appeal cannot be filed after the deadline unless the documented outage exception is approved. An extension is not automatic.", "exception", "complementary", (.6, .7, .3)),
        ("permit", "A withdrawn draft states that an appeal may always be filed after the deadline without approval. This draft is not the effective regulation.", "contradiction", "hard negative", (.97, -.03, .06)),
        ("agency-b", "Agency B administrative appeals follow a 10 day filing deadline. Agency B is a separate entity; its rule does not apply to agency A environmental fines.", "wrong entity", "hard negative", (.99, .04, -.02)),
        ("inspection", "Environmental inspection procedures require field reports, calibrated instruments and a signed site checklist. Inspectors record violation severity; this is not an appeal procedure.", "inspection", "irrelevant", (.1, -.8, .6)),
        ("notice", "Agency A notification of an environmental fine is sent to the registered contact. The notification date starts the appeal filing period.", "notification", "complementary", (.8, .2, -.4)),
        ("archive", "The public archive opens on weekdays. Records are sorted by office and year. The archive does not decide appeal deadlines.", "archive", "irrelevant", (-.7, -.5, .1)),
    ]
    result = [LabDocument(doc_id, text, category, role, vector) for doc_id, text, category, role, vector in rows]
    categories = ("inspection", "archive", "procurement", "training", "inventory", "payments")
    for index in range(48):
        category = categories[index % len(categories)]
        result.append(LabDocument(f"memo-{index:02d}",
            f"Internal {category} memorandum {index:02d}. Administrative staff maintain environmental office records and review monthly {category} procedures. This memorandum does not set an appeal filing rule.",
            category, "distractor", (-.4 + (index % 5) * .08, -.7, .2 + (index % 7) * .1)))
    return result


QUERIES = [
    {"id": "deadline", "text": "What is the current agency A administrative appeal filing deadline for an environmental fine, including exceptions?",
     "positive": {"appeal": 3, "copy": 3, "outage": 2, "ban": 2, "notice": 1, "forms": 1},
     "pairs": [("appeal", "payment"), ("appeal", "old"), ("appeal", "agency-b")],
     "facts": [("appeal", 0), ("outage", 0), ("outage", 1), ("outage", 2)]},
    {"id": "documents", "text": "Which signed form, supporting documents and representative authorization are required for an administrative appeal?",
     "positive": {"forms": 3, "appeal": 1, "outage": 1},
     "pairs": [("forms", "inspection"), ("forms", "payment")], "facts": [("forms", 0), ("forms", 1)]},
    {"id": "exception", "text": "Is filing an appeal after the deadline always permitted, or does the outage exception require approval?",
     "positive": {"outage": 3, "ban": 3, "appeal": 1},
     "pairs": [("ban", "permit"), ("outage", "old")],
     "facts": [("outage", 0), ("outage", 1), ("outage", 2), ("ban", 0)]},
    {"id": "payment", "text": "What is the environmental fine payment deadline, and does paying the fine file an appeal?",
     "positive": {"payment": 3, "appeal": 1, "copy": 1},
     "pairs": [("payment", "appeal"), ("payment", "agency-b")], "facts": [("payment", 0), ("payment", 1)]},
]


def fixture(seed: int = 84) -> dict:
    docs = documents()
    rng = np.random.default_rng(seed)
    vectors = unit_rows(np.array([doc.vector for doc in docs]))
    query_vectors = unit_rows(np.array([[1, 0, 0], [.7, -.4, .5], [.65, .75, .2], [1, -.1, 0]]))
    grades = np.array([[query["positive"].get(doc.id, 0) for doc in docs] for query in QUERIES])
    # These are explicitly synthetic fixture scores, not trained predictions.
    synthetic_scores = grades * 2.0 + rng.normal(0, .18, grades.shape)
    synthetic_scores[:, 2] += .9
    return {"documents": [asdict(doc) for doc in docs], "queries": QUERIES,
            "vectors": vectors, "query_vectors": query_vectors, "grades": grades,
            "synthetic_scores": synthetic_scores, "geometry_similarity": query_vectors @ vectors.T}
