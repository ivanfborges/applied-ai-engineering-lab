"""Controlled tool dispatch with fictional process data and offline HTTP transport."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ToolCall(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    call_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=64)
    arguments: dict[str, object]


class ProcessArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    process_id: int = Field(gt=0, le=999999, description="Fictional process identifier")


class ProcessResult(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    process_id: int = Field(gt=0, le=999999)
    status: Literal["pending", "completed"]


TOOL_NAME = "get_process_status"
TOOL_SCHEMA = {
    "name": TOOL_NAME,
    "description": "Read the status of a fictional process the user may access.",
    "parameters": ProcessArgs.model_json_schema(),
}


@dataclass(frozen=True)
class AccessContext:
    """Trusted application policy; never populated from model-generated arguments."""

    allowed_tools: frozenset[str]
    process_ids: frozenset[int]


def get_process_status(client: httpx.Client, args: ProcessArgs) -> httpx.Response:
    # Destination and method belong to the application, not to model arguments.
    return client.get(
        f"https://process-api.invalid/processes/{args.process_id}",
        timeout=1.0,
        follow_redirects=False,
    )


TOOLS = {TOOL_NAME: get_process_status}


def execute_call(
    raw: object,
    context: AccessContext,
    client: httpx.Client,
    *,
    max_attempts: int = 2,
) -> dict:
    """Validate, authorize and execute one normalized call with a bounded GET retry."""
    if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be an integer from 1 to 5")
    try:
        call = ToolCall.model_validate(raw)
    except ValidationError:
        return {"call_id": None, "error": "invalid_call", "attempts": 0}

    def failure(code: str, attempts: int = 0) -> dict:
        # Do not echo validation input, downstream bodies or internal exceptions.
        return {"call_id": call.call_id, "error": code, "attempts": attempts}

    if call.name not in TOOLS:
        return failure("unknown_tool")
    try:
        args = ProcessArgs.model_validate(call.arguments)
    except ValidationError:
        return failure("invalid_arguments")
    if call.name not in context.allowed_tools or args.process_id not in context.process_ids:
        return failure("forbidden")

    for attempt in range(1, max_attempts + 1):
        try:
            response = TOOLS[call.name](client, args)
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt == max_attempts:
                return failure("retry_exhausted", attempt)
            continue
        except httpx.TransportError:
            return failure("transport_error", attempt)

        if response.status_code in {502, 503, 504}:
            if attempt == max_attempts:
                return failure("retry_exhausted", attempt)
            continue
        if response.status_code != 200:
            code = {403: "upstream_forbidden", 404: "not_found", 429: "rate_limited"}
            return failure(code.get(response.status_code, "http_error"), attempt)
        try:
            result = ProcessResult.model_validate(response.json())
        except (ValueError, ValidationError):
            return failure("invalid_output", attempt)
        if result.process_id != args.process_id:
            return failure("invalid_output", attempt)
        return {"call_id": call.call_id, "result": result.model_dump(), "attempts": attempt}
    raise AssertionError("validated attempt budget must terminate inside the loop")


class SyntheticAPI:
    """Stateful fixture: fail a fixed number of times, then serve fictional records."""

    def __init__(self, failures: int = 1):
        if type(failures) is not int or failures < 0:
            raise ValueError("failures must be a nonnegative integer")
        self.failures = failures
        self.requests: list[int] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        process_id = int(request.url.path.rsplit("/", 1)[-1])
        self.requests.append(process_id)
        if len(self.requests) <= self.failures:
            return httpx.Response(503, json={"error": "synthetic_unavailable"})
        records = {12345: "pending", 67890: "completed"}
        if process_id not in records:
            return httpx.Response(404, json={"error": "synthetic_missing"})
        return httpx.Response(200, json={"process_id": process_id, "status": records[process_id]})


def proposal(call_id: str = "demo-1", process_id: int = 12345) -> dict:
    return {"call_id": call_id, "name": TOOL_NAME, "arguments": {"process_id": process_id}}


def demo() -> None:
    api = SyntheticAPI()
    context = AccessContext(frozenset({TOOL_NAME}), frozenset({12345}))
    calls = [
        proposal(),
        {**proposal("demo-2"), "arguments": {"process_id": "12345"}},
        proposal("demo-3", 67890),
        {**proposal("demo-4"), "name": "delete_process"},
    ]
    with httpx.Client(transport=httpx.MockTransport(api), trust_env=False) as client:
        for call in calls:
            print(json.dumps(execute_call(call, context, client), sort_keys=True))
    print(json.dumps({"synthetic_api_requests": api.requests}, sort_keys=True))


def experiment() -> None:
    """Paired deterministic retry-budget intervention; no latency measurement."""
    context = AccessContext(frozenset({TOOL_NAME}), frozenset({12345}))
    for failures in range(4):
        for budget in (2, 3):
            api = SyntheticAPI(failures)
            with httpx.Client(transport=httpx.MockTransport(api), trust_env=False) as client:
                result = execute_call(proposal(), context, client, max_attempts=budget)
            print(json.dumps({"failures_before_recovery": failures, "max_attempts": budget,
                              "outcome": result.get("error", "success"),
                              "api_requests": len(api.requests)}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--schema", action="store_true", help="Print the provider-neutral tool contract")
    mode.add_argument("--experiment", action="store_true", help="Run the synthetic retry-budget sweep")
    options = parser.parse_args()
    if options.schema:
        print(json.dumps(TOOL_SCHEMA, indent=2, sort_keys=True))
    elif options.experiment:
        experiment()
    else:
        demo()
