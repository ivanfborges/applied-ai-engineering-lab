"""FastAPI contract for a deterministic, synthetic inference function."""

from collections.abc import Callable
from math import exp
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException


MODEL_VERSION = "synthetic-risk-1.0.0"
REQUEST_ID_HEADER = "X-Request-ID"


class PredictRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    monthly_income: float = Field(gt=0, le=1_000_000, description="Monthly income in BRL")
    debt_ratio: float = Field(ge=0, le=1, description="Debt ratio as a fraction")
    credit_score: int = Field(ge=300, le=850, description="Integer credit score")


class PredictResponse(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    prediction: Literal["low_risk", "high_risk"]
    risk_score: float = Field(ge=0, le=1, description="Synthetic score, higher means greater modeled risk")
    model_version: str
    request_id: str


class HealthResponse(BaseModel):
    status: Literal["alive", "ready"]


ErrorCode = Literal["INVALID_JSON", "INVALID_INPUT", "MODEL_UNAVAILABLE", "INTERNAL_ERROR"]


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
    request_id: str
    retryable: bool


class ErrorResponse(BaseModel):
    error: ErrorDetail


CORRELATION_HEADER = {
    REQUEST_ID_HEADER: {
        "description": "Server-generated correlation ID for this request",
        "schema": {"type": "string"},
    }
}


def error_response(
    request: Request,
    status_code: int,
    code: ErrorCode,
    message: str,
    *,
    retryable: bool = False,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = request.state.request_id
    body = ErrorResponse(
        error=ErrorDetail(code=code, message=message, request_id=request_id, retryable=retryable)
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(),
        headers={**(headers or {}), REQUEST_ID_HEADER: request_id},
    )


def synthetic_score(features: PredictRequest) -> float:
    logit = (
        -1.5
        + 4 * features.debt_ratio
        - 0.004 * (features.credit_score - 600)
        - 0.00005 * features.monthly_income
    )
    return 1 / (1 + exp(-logit))


def create_app(
    predictor: Callable[[PredictRequest], float] | None = synthetic_score,
) -> FastAPI:
    """Bind a process-local predictor. Use None to exercise an unavailable model."""
    app = FastAPI(title="Synthetic Risk Scoring API", version="1.0.0")

    @app.middleware("http")
    async def correlate(request: Request, call_next: Callable) -> Response:
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request.state.request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        if any(issue["type"] == "json_invalid" for issue in exc.errors()):
            return error_response(request, 400, "INVALID_JSON", "The request body contains invalid JSON.")
        return error_response(request, 422, "INVALID_INPUT", "The request body violates the prediction contract.")

    @app.exception_handler(400)
    async def unreadable_body(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        # FastAPI can raise HTTP 400 directly when it cannot decode a request body.
        return error_response(
            request, 400, "INVALID_JSON", "The request body contains invalid JSON.", headers=exc.headers
        )

    @app.exception_handler(Exception)
    async def unexpected_failure(request: Request, exc: Exception) -> JSONResponse:
        return error_response(request, 500, "INTERNAL_ERROR", "The service could not complete the request.")

    def model_unavailable(request: Request) -> JSONResponse:
        return error_response(
            request, 503, "MODEL_UNAVAILABLE", "The model is temporarily unavailable.", retryable=True
        )

    success = {"headers": CORRELATION_HEADER}
    unavailable = {"model": ErrorResponse, "headers": CORRELATION_HEADER, "description": "Model unavailable"}

    @app.get("/health/live", response_model=HealthResponse, responses={200: success})
    def liveness() -> dict[str, str]:
        return {"status": "alive"}

    @app.get(
        "/health/ready", response_model=HealthResponse, responses={200: success, 503: unavailable}
    )
    def readiness(request: Request) -> dict[str, str] | JSONResponse:
        if predictor is None:
            return model_unavailable(request)
        return {"status": "ready"}

    @app.post(
        "/v1/predict",
        response_model=PredictResponse,
        responses={
            200: success,
            400: {"model": ErrorResponse, "headers": CORRELATION_HEADER, "description": "Invalid JSON"},
            422: {"model": ErrorResponse, "headers": CORRELATION_HEADER, "description": "Invalid input"},
            500: {"model": ErrorResponse, "headers": CORRELATION_HEADER, "description": "Inference or response failure"},
            503: unavailable,
        },
    )
    def predict(features: PredictRequest, request: Request) -> dict[str, str | float] | JSONResponse:
        if predictor is None:
            return model_unavailable(request)
        score = predictor(features)
        return {
            "prediction": "high_risk" if score >= 0.5 else "low_risk",
            "risk_score": score,
            "model_version": MODEL_VERSION,
            "request_id": request.state.request_id,
        }

    return app


app = create_app()
