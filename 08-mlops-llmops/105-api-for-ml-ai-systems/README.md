# Day 105 — APIs for ML and AI Systems

An inference API gives clients a stable way to request a prediction, interpret
the result and react to failures. This study uses FastAPI and Pydantic to make
that contract executable over HTTP. The model is a fixed-coefficient scoring
function with hand-authored synthetic inputs. A bounded score is neither
calibration evidence nor a basis for credit decisions.

| Endpoint | Contract |
|---|---|
| `POST /v1/predict` | Validates JSON features and returns a label, score, model version and request ID |
| `GET /health/live` | Confirms the application can answer |
| `GET /health/ready` | Reports whether a predictor is configured for this app instance |
| `GET /openapi.json` | Publishes JSON schemas and the documented status codes |

The prediction endpoint returns `400 INVALID_JSON` for malformed JSON,
`422 INVALID_INPUT` for invalid features, `503 MODEL_UNAVAILABLE` when the
predictor is absent, and `500 INTERNAL_ERROR` when execution or response
validation fails. Error bodies carry a stable code, a generic message, a request
ID and a retryability hint. Internal diagnostics and input values stay out of
these responses. Framework-managed routes such as an unknown path use FastAPI's
own error format.

## Run locally

From the repository root in an isolated Python 3.11+ environment:

```powershell
python -m pip install -e ".[dev,mlops]"
python -m uvicorn example:app --app-dir 08-mlops-llmops/105-api-for-ml-ai-systems --host 127.0.0.1 --port 8000
```

Use the same environment in a second shell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/predict -Method Post -ContentType 'application/json' -Body '{"monthly_income":8000,"debt_ratio":0.35,"credit_score":720}' -TimeoutSec 5
python scripts/validate_repo.py tests --scope 08-mlops-llmops/105-api-for-ml-ai-systems
```

- [FastAPI application](example.py) defines the scoring rule, routes and error envelope.
- [Contract tests](tests/test_api.py) use the in-process ASGI transport and exercise success, rejection before inference, readiness and invalid model output.
- [Technical notes](notes.md) explain units, compatibility, gRPC, retries, serving trade-offs and the dated local run.

## Explore the visual lab

The [visual guide](VISUAL_LAB.md) covers request and failure animations,
measured I/O scheduling, M/M/1 and Little's Law, latency tails, retry bursts,
gRPC message patterns, a scoring surface, job lifecycles and an offline
capacity dashboard. It documents the equations, simulation assumptions,
catalog and local observations.

From the repository root with the same dependencies:

```powershell
python 08-mlops-llmops/105-api-for-ml-ai-systems/visualizations.py --all --quick --seed 42
```

[Generator](visualizations.py) · [Visual tests](tests/test_visualizations.py)

Open the locally generated HTML or use `--show` to open a gallery of links.
Each run saves GIFs, PNGs, offline HTML and CSV data in its own ignored
directory. Preview selection and interpretation remain subject to author review.

Keep the API contract version and model version independent. A valid JSON
response establishes contract conformance for that case. Assess semantic
compatibility and model quality separately. The demo verifies local behavior
with a synthetic model and statically configured readiness. It has no
authentication, quota enforcement, durable jobs, gRPC server or performance
benchmark. Interpretation review is pending.
