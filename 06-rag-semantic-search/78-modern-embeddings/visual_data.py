"""Synthetic text fixtures and explicit, provisional judgments for the visual lab."""

CATEGORY_TEXTS = {
    "Cloud computing": [
        "Deploy containerized applications using Cloud Run.",
        "A virtual machine provides isolated computing resources.",
        "Cloud storage keeps encrypted document backups.",
        "Configure a Kubernetes cluster to run container workloads.",
        "The bank stores encrypted backups in a cloud region.",
        "A network firewall restricts inbound connections.",
    ],
    "Cost optimization": [
        "Reduce cloud infrastructure expenses through resource optimization.",
        "Lower the cost of cloud computing by reducing wasted resources.",
        "Optimize BigQuery queries to lower processing costs.",
        "Shut down unused virtual machines to reduce infrastructure spending.",
        "Reserved capacity can lower predictable compute expenditure.",
        "Increase cloud infrastructure capacity during peak demand.",
    ],
    "Machine learning": [
        "Embeddings represent objects as learned dense numerical vectors.",
        "A vector database stores and retrieves numerical embeddings.",
        "Principal component analysis projects data onto variance-preserving directions.",
        "Gradient descent updates parameters to minimize a loss function.",
        "Machine learning models learn patterns from training examples.",
        "An image classifier predicts categories from pixel inputs.",
    ],
    "Generative AI": [
        "A language model generates text by predicting subsequent tokens.",
        "Retrieval augmented generation provides documents as evidence to a language model.",
        "A Transformer uses attention to combine contextual information.",
        "A generative model can produce plausible but incorrect statements.",
        "An instruction prompt asks a language model to summarize a report.",
        "The model on the runway wore a blue jacket.",
    ],
    "Legal documents": [
        "The appeal was filed within the deadline.",
        "The appeal was not filed within the deadline.",
        "The appeal was submitted before the deadline.",
        "The violation is classified under Article 112.",
        "The violation is classified under Article 113.",
        "The lawyer organized the contract documents by case identifier.",
    ],
    "Healthcare": [
        "Regular physical exercise improves cardiovascular health.",
        "A clinician checks blood pressure during a routine examination.",
        "A hospital stores patient records in a protected database.",
        "Adequate sleep supports recovery after physical activity.",
        "The laboratory measures glucose concentration in a blood sample.",
        "The patient did not receive the prescribed medication.",
    ],
    "Sports": [
        "The runner trains for a marathon with a structured weekly plan.",
        "The football team scored two goals in the final match.",
        "Swimming practice develops endurance and breathing technique.",
        "The tennis player returned the serve across the net.",
        "Cycling uphill requires sustained effort.",
        "The coach increased training volume rather than reducing it.",
    ],
    "Cooking": [
        "The recipe requires two cups of flour.",
        "Bake the bread until its crust becomes golden.",
        "Chop fresh vegetables before adding them to the soup.",
        "Reduce the sauce over low heat to concentrate its flavor.",
        "Add salt after tasting the cooked pasta.",
        "The recipe requires three cups of flour, not two.",
    ],
}
CORPUS = [
    {"id": f"D{i + 1:02}", "text": text, "category": category}
    for i, (category, text) in enumerate(
        (category, text) for category, texts in CATEGORY_TEXTS.items() for text in texts
    )
]
PROBES = [
    ("Paraphrase", "Reduce cloud infrastructure expenses."),
    ("Paraphrase", "Lower the cost of cloud computing."),
    ("Paraphrase", "Optimize infrastructure expenditure."),
    ("Negation", "The appeal was filed within the deadline."),
    ("Negation", "The appeal was not filed within the deadline."),
    ("Negation", "The appeal was submitted before the deadline."),
    ("Polysemy", "I deposited money at the bank."),
    ("Polysemy", "I sat near the river bank."),
    ("Identifier", "The violation is classified under Article 112."),
    ("Identifier", "The violation is classified under Article 113."),
    ("Unrelated", "Regular exercise improves cardiovascular health."),
    ("Unrelated", "The recipe requires two cups of flour."),
]
# Binary relevance is authored for this controlled demonstration, not approved by the author.
JUDGED_QUERIES = [
    {"text": "How can I spend less money on cloud computing?", "kind": "paraphrase",
     "relevant": ["D07", "D08", "D09", "D10", "D11"]},
    {"text": "Where can I store semantic vectors?", "kind": "lexical mismatch", "relevant": ["D14"]},
    {"text": "Article 112", "kind": "identifier", "relevant": ["D28"]},
    {"text": "The appeal was not filed within the deadline.", "kind": "negation", "relevant": ["D26"]},
    {"text": "BigQuery processing costs", "kind": "domain terms", "relevant": ["D09"]},
    {"text": "two cups of flour", "kind": "numeric constraint", "relevant": ["D43"]},
    {"text": "vector database", "kind": "exact keywords", "relevant": ["D14"]},
    {"text": "Which model walked down the runway?", "kind": "ambiguity", "relevant": ["D24"]},
]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#6D5A85", "#555555"]
CATEGORY_COLORS = dict(zip(CATEGORY_TEXTS, COLORS))
