"""Exercise the published request, response, error and OpenAPI contracts."""

import asyncio
import sys
from pathlib import Path
from uuid import UUID

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from example import MODEL_VERSION, app, create_app


VALID = {"monthly_income": 8000, "debt_ratio": 0.35, "credit_score": 720}


def send(method, path, *, api=app, raise_app_exceptions=True, **kwargs):
    async def exchange():
        transport = httpx.ASGITransport(app=api, raise_app_exceptions=raise_app_exceptions)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(exchange())


def assert_error(response, status, code, *, retryable=False):
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "request_id", "retryable"}
    assert error["code"] == code
    assert error["message"]
    assert error["retryable"] is retryable
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert UUID(hex=error["request_id"]).version == 4


@pytest.mark.parametrize(
    ("payload", "expected_score", "prediction"),
    [
        (VALID, 0.2728917836588705, "low_risk"),
        ({"monthly_income": 10_000, "debt_ratio": 0.5, "credit_score": 600}, 0.5, "high_risk"),
        ({"monthly_income": 1000, "debt_ratio": 1, "credit_score": 300}, 0.9746672967731284, "high_risk"),
    ],
)
def test_prediction_returns_versioned_output(payload, expected_score, prediction):
    response = send("POST", "/v1/predict", json=payload, headers={"X-Request-ID": "client-value"})
    repeated = send("POST", "/v1/predict", json=payload)

    assert response.status_code == repeated.status_code == 200
    body = response.json()
    request_id = body.pop("request_id")
    assert request_id == response.headers["X-Request-ID"]
    assert UUID(hex=request_id).version == 4
    assert repeated.headers["X-Request-ID"] != request_id
    assert body == {
        "prediction": prediction,
        "risk_score": pytest.approx(expected_score),
        "model_version": MODEL_VERSION,
    }
    assert repeated.json() == {**body, "request_id": repeated.headers["X-Request-ID"]}


@pytest.mark.parametrize(
    "payload",
    [
        {**VALID, "monthly_income": 0},
        {**VALID, "monthly_income": 1_000_001},
        {**VALID, "debt_ratio": 1.5},
        {**VALID, "credit_score": 299},
        {**VALID, "credit_score": 851},
        {**VALID, "credit_score": "720"},
        {**VALID, "credit_score": 720.0},
        {**VALID, "debt_ratio": True},
        {**VALID, "debt_ratio": None},
        {**VALID, "custom_private_marker": "synthetic-private-value"},
        {"monthly_income": 8000, "debt_ratio": 0.35},
        [VALID],
    ],
)
def test_input_rejected_before_inference(payload):
    def unexpected_call(_features):
        pytest.fail("Invalid input reached the predictor")

    response = send("POST", "/v1/predict", api=create_app(unexpected_call), json=payload)

    assert_error(response, 422, "INVALID_INPUT")
    assert "synthetic-private-value" not in response.text
    assert "custom_private_marker" not in response.text


@pytest.mark.parametrize("body", [b'{"private_marker":', b'{"private_marker":"\xff"}'])
def test_unreadable_json_has_stable_error(body):
    response = send("POST", "/v1/predict", content=body, headers={"Content-Type": "application/json"})

    assert_error(response, 400, "INVALID_JSON")
    assert "private_marker" not in response.text


def test_json_number_overflow_is_rejected():
    response = send(
        "POST",
        "/v1/predict",
        content='{"monthly_income":8000,"debt_ratio":1e999,"credit_score":720}',
        headers={"Content-Type": "application/json"},
    )

    assert_error(response, 422, "INVALID_INPUT")


def test_liveness_and_readiness_distinguish_missing_model():
    missing_model = create_app(None)
    ready = send("GET", "/health/ready")
    alive = send("GET", "/health/live", api=missing_model)
    unavailable = send("GET", "/health/ready", api=missing_model)
    valid = send("POST", "/v1/predict", api=missing_model, json=VALID)
    invalid = send("POST", "/v1/predict", api=missing_model, json={})

    assert ready.status_code == alive.status_code == 200
    assert ready.json() == {"status": "ready"}
    assert alive.json() == {"status": "alive"}
    assert_error(unavailable, 503, "MODEL_UNAVAILABLE", retryable=True)
    assert_error(valid, 503, "MODEL_UNAVAILABLE", retryable=True)
    assert_error(invalid, 422, "INVALID_INPUT")


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_model_output_is_a_server_error(score):
    response = send(
        "POST", "/v1/predict", api=create_app(lambda _: score), raise_app_exceptions=False, json=VALID
    )

    assert_error(response, 500, "INTERNAL_ERROR")


def test_predictor_exception_does_not_echo_internal_details():
    def fail(_features):
        raise RuntimeError("synthetic internal diagnostic")

    response = send(
        "POST", "/v1/predict", api=create_app(fail), raise_app_exceptions=False, json=VALID
    )

    assert_error(response, 500, "INTERNAL_ERROR")
    assert "synthetic internal diagnostic" not in response.text


def test_openapi_documents_the_live_contract():
    response = send("GET", "/openapi.json")

    assert response.status_code == 200
    spec = response.json()
    predict = spec["paths"]["/v1/predict"]["post"]
    assert predict["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/PredictRequest"
    }
    schemas = spec["components"]["schemas"]
    assert schemas["PredictRequest"]["additionalProperties"] is False
    assert set(schemas["PredictRequest"]["required"]) == set(VALID)
    assert schemas["PredictRequest"]["properties"]["debt_ratio"]["maximum"] == 1
    assert set(predict["responses"]) == {"200", "400", "422", "500", "503"}
    for status, contract in predict["responses"].items():
        model = "PredictResponse" if status == "200" else "ErrorResponse"
        assert contract["content"]["application/json"]["schema"] == {"$ref": f"#/components/schemas/{model}"}
        assert contract["headers"]["X-Request-ID"]["schema"] == {"type": "string"}
