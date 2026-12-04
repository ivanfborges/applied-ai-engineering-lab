"""Educational read-only controller; all supplied tool responses are untrusted."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import logging
import re
from time import perf_counter
from typing import Callable
from uuid import uuid4


LOGGER = logging.getLogger(__name__)
LIVE = "lookup_live"
CACHE = "lookup_cache"
SKU_PATTERN = re.compile(r"SKU-[0-9]{3}")


class InvalidResult(ValueError):
    """A response fails structural or task-level acceptance."""


class NotFound(LookupError):
    """The source has no record; absence does not mean zero inventory."""


class ServiceUnavailable(RuntimeError):
    """An explicitly recoverable source failure."""


@dataclass(frozen=True)
class AccessContext:
    """Trusted application fixture, never populated from a tool proposal."""

    allowed_skus: frozenset[str]
    allowed_tools: frozenset[str] = frozenset({LIVE, CACHE})


@dataclass(frozen=True)
class Inventory:
    sku: str
    quantity: int
    source: str
    observed_at: datetime
    age_seconds: float


@dataclass(frozen=True)
class Event:
    trace_id: str
    sequence: int
    event: str
    attempt: int
    tool: str | None = None
    reason: str | None = None
    status: str | None = None
    span_id: str = ""
    parent_span_id: str | None = None
    elapsed_seconds: float = 0.0
    state: str = "START"
    budget_remaining: int = 0


@dataclass(frozen=True)
class Span:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    operation: str
    start_seconds: float
    end_seconds: float
    status: str

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class Outcome:
    trace_id: str
    status: str
    reason: str
    data: Inventory | None
    calls: int
    events: tuple[Event, ...]
    spans: tuple[Span, ...] = ()


def valid_sku(value: object) -> bool:
    return type(value) is str and SKU_PATTERN.fullmatch(value) is not None


def propose_lookup(sku: str) -> dict:
    """Deterministic policy seam; no language model is called."""
    return {"tool": LIVE, "arguments": {"sku": sku}}


def validate_proposal(proposal: object, requested_sku: str) -> bool:
    if type(proposal) is not dict or set(proposal) != {"tool", "arguments"}:
        return False
    arguments = proposal["arguments"]
    return (
        type(proposal["tool"]) is str
        and proposal["tool"] == LIVE
        and type(arguments) is dict
        and set(arguments) == {"sku"}
        and valid_sku(arguments["sku"])
        and arguments["sku"] == requested_sku
    )


def require_aware(value: object) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("timestamp must be a timezone-aware datetime")
    return value


def validate_inventory(
    raw: object, sku: str, source: str, now: datetime, max_age_seconds: int
) -> Inventory:
    require_aware(now)
    if type(max_age_seconds) is not int or max_age_seconds < 0:
        raise ValueError("max_age_seconds must be a non-negative integer")
    if source not in {LIVE, CACHE} or not valid_sku(sku):
        raise ValueError("invalid source or requested SKU")
    if type(raw) is not dict or set(raw) != {"sku", "quantity", "observed_at"}:
        raise InvalidResult("invalid_fields")
    if not valid_sku(raw["sku"]) or raw["sku"] != sku:
        raise InvalidResult("wrong_sku")
    if type(raw["quantity"]) is not int or raw["quantity"] < 0:
        raise InvalidResult("invalid_quantity")
    try:
        observed_at = require_aware(raw["observed_at"])
    except ValueError as error:
        raise InvalidResult("invalid_timestamp") from error
    age = (now - observed_at).total_seconds()
    if age < 0 or age > max_age_seconds:
        raise InvalidResult("unacceptable_age")
    # Provenance comes from the dispatched adapter, not a response's source claim.
    return Inventory(sku, raw["quantity"], source, observed_at, age)


class InventoryAgent:
    """One primary read and, when eligible, one authorized fallback read."""

    def __init__(
        self,
        live: Callable[[str], object],
        cache: Callable[[str], object],
        *,
        max_calls: int = 2,
        max_age_seconds: int = 300,
        clock: Callable[[], datetime],
        timer: Callable[[], float] = perf_counter,
    ) -> None:
        if type(max_calls) is not int or not 0 <= max_calls <= 2:
            raise ValueError("max_calls must be an integer between 0 and 2")
        if type(max_age_seconds) is not int or max_age_seconds < 0:
            raise ValueError("max_age_seconds must be a non-negative integer")
        if not all(callable(item) for item in (live, cache, clock, timer)):
            raise TypeError("tools and clock must be callable")
        self._tools = {LIVE: live, CACHE: cache}
        self.max_calls = max_calls
        self.max_age_seconds = max_age_seconds
        self.clock = clock
        self.timer = timer

    def run(
        self,
        sku: object,
        access: AccessContext,
        *,
        policy: Callable[[str], object] = propose_lookup,
    ) -> Outcome:
        if not isinstance(access, AccessContext):
            raise TypeError("access must be an application-supplied AccessContext")
        trace_id = str(uuid4())
        root_id = str(uuid4())
        started = self.timer()
        active_span = root_id
        events: list[Event] = []
        spans: list[Span] = []
        calls = 0
        state = "START"

        def elapsed():
            return self.timer() - started

        @contextmanager
        def measure(operation):
            nonlocal active_span
            parent = active_span
            span_id = str(uuid4())
            active_span = span_id
            begin = elapsed()
            detail = {"status": "success"}
            try:
                yield detail
            except BaseException:
                detail["status"] = "failed"
                raise
            finally:
                spans.append(Span(trace_id, span_id, parent, operation, begin, elapsed(), detail["status"]))
                active_span = parent

        def emit(event, *, tool=None, reason=None, status=None, next_state=None):
            nonlocal state
            if next_state is not None:
                state = next_state
            record = Event(
                trace_id, len(events) + 1, event, calls, tool, reason, status,
                active_span, None if active_span == root_id else root_id,
                elapsed(), state, self.max_calls - calls,
            )
            events.append(record)
            LOGGER.info(json.dumps(asdict(record), sort_keys=True))

        def finish(status, reason, data=None):
            with measure("termination"):
                emit("task_finished", reason=reason, status=status, next_state=status.upper())
            spans.append(Span(trace_id, root_id, None, "task", 0.0, elapsed(), status))
            return Outcome(trace_id, status, reason, data, calls, tuple(events), tuple(spans))

        emit("task_started")
        try:
            with measure("request_validation") as check:
                valid_request = valid_sku(sku)
                check["status"] = "success" if valid_request else "rejected"
            if not valid_request:
                return finish("rejected", "invalid_request")
            with measure("decision_policy"):
                emit("policy_started", next_state="PROPOSING_ACTION")
                proposal = policy(sku)
                emit("proposal_created", next_state="VALIDATING_ACTION")
            with measure("argument_validation") as check:
                emit("action_validation_started", next_state="VALIDATING_ACTION")
                valid_action = validate_proposal(proposal, sku)
                check["status"] = "success" if valid_action else "rejected"
            if not valid_action:
                return finish("rejected", "invalid_proposal")
            emit("proposal_validated")
            for tool in (LIVE, CACHE):
                # Each path is checked independently; cache cannot bypass permission.
                with measure("authorization") as check:
                    authorized = sku in access.allowed_skus and tool in access.allowed_tools
                    check["status"] = "success" if authorized else "rejected"
                if not authorized:
                    return finish("rejected", "not_authorized")
                if calls >= self.max_calls:
                    return finish("budget_exhausted", "call_limit")
                calls += 1
                try:
                    with measure("primary_tool" if tool == LIVE else "fallback_tool"):
                        emit("tool_started", tool=tool, next_state="EXECUTING_PRIMARY" if tool == LIVE else "EXECUTING_FALLBACK")
                        try:
                            raw = self._tools[tool](sku)
                        except PermissionError:
                            emit("tool_rejected", tool=tool, reason="permission_denied")
                            raise
                        except (TimeoutError, ServiceUnavailable, NotFound) as error:
                            emit("tool_failed", tool=tool, reason=type(error).__name__)
                            raise
                        else:
                            emit("tool_returned", tool=tool)
                except PermissionError:
                    return finish("rejected", "permission_denied")
                except (TimeoutError, ServiceUnavailable, NotFound):
                    pass
                else:
                    try:
                        with measure("result_validation" if tool == LIVE else "fallback_validation"):
                            emit("result_validation_started", tool=tool, next_state="VALIDATING_RESULT" if tool == LIVE else "VALIDATING_FALLBACK")
                            try:
                                data = validate_inventory(
                                    raw, sku, tool, self.clock(), self.max_age_seconds
                                )
                            except InvalidResult as error:
                                emit("result_rejected", tool=tool, reason=str(error))
                                raise
                            else:
                                emit("result_accepted", tool=tool)
                    except InvalidResult:
                        pass
                    else:
                        return finish(
                            "success" if tool == LIVE else "degraded",
                            "validated_evidence", data,
                        )
                if tool == LIVE:
                    emit("fallback_selected", tool=CACHE)
            return finish("escalated", "no_acceptable_evidence")
        except Exception:
            # Keep a terminal audit event, but let programming/configuration errors surface.
            emit("task_finished", reason="unexpected_exception", status="failed", next_state="FAILED")
            raise
