"""Deterministic synthetic agent telemetry, with one retry and no external calls."""

from dataclasses import asdict, dataclass
import json

from from_scratch import SyntheticClock, Tracer
from observability import Pricing, nonnegative_integer, summarize


class ToolUnavailable(RuntimeError):
    pass


class ModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Scenario:
    name: str
    tool_failures: int = 0
    semantic_pass: bool = True
    generation_error: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("scenario name must be nonempty")
        nonnegative_integer(self.tool_failures, "tool_failures")
        if type(self.semantic_pass) is not bool or type(self.generation_error) is not bool:
            raise ValueError("scenario outcome flags must be boolean")


SCENARIOS = (
    Scenario("clean"),
    Scenario("recovered", tool_failures=1),
    Scenario("exhausted", tool_failures=2),
    Scenario("semantic_failure", semantic_pass=False),
    Scenario("model_failure", generation_error=True),
)


def run_task(tracer: Tracer, clock: SyntheticClock, scenario: Scenario,
             pricing: Pricing = Pricing(), max_retries: int = 1) -> None:
    nonnegative_integer(max_retries, "max_retries")

    def model_call(name, inputs, outputs, milliseconds, fail=False):
        with tracer.span(name, "model") as span:
            # This fixture assumes usage is known even on the failed model call.
            span.input_tokens = inputs
            span.output_tokens = outputs
            span.cost_usd = pricing.model_cost(inputs, outputs)
            clock.advance_ms(milliseconds)
            if fail:
                raise ModelUnavailable("scripted generation failure")

    try:
        with tracer.span(f"task.{scenario.name}", "task") as task:
            task.task_success = False
            model_call("model.plan", 1000, 200, 20)
            for attempt in range(max_retries + 1):
                try:
                    with tracer.span("tool.lookup", "tool") as tool:
                        tool.cost_usd = pricing.tool_attempt
                        failed = attempt < scenario.tool_failures
                        clock.advance_ms(30 if failed else 10)
                        if failed:
                            raise TimeoutError("scripted tool timeout")
                    break
                except TimeoutError:
                    if attempt == max_retries:
                        raise ToolUnavailable("retry budget exhausted") from None
                    task.events.append("retry.scheduled")
                    with tracer.span("retry.backoff"):
                        clock.advance_ms(5)
            model_call("model.generate", 2000, 100 if scenario.generation_error else 500,
                       15 if scenario.generation_error else 40, scenario.generation_error)
            # A scripted evaluator label is independent of exception-free execution.
            task.task_success = scenario.semantic_pass
            task.events.append("evaluation.pass" if scenario.semantic_pass else "evaluation.fail")
    except (ToolUnavailable, ModelUnavailable):
        # The context manager has already retained the failed root and its children.
        # Continue the fixture batch; a real service needs its own error response.
        pass


def run_demo() -> dict:
    clock = SyntheticClock()
    tracer = Tracer(clock)
    for scenario in SCENARIOS:
        run_task(tracer, clock, scenario)
    return {
        "data_source": "five constructed scenarios; no dataset or model provider",
        "duration_source": "synthetic logical clock, not measured performance",
        "pricing_source": "hypothetical USD 2/8 per million input/output tokens; 0.002 per tool attempt",
        "configuration": {"max_retries": 1, "scenarios": [asdict(s) for s in SCENARIOS]},
        "summary": summarize(tracer.spans),
        "tasks": [
            {"name": root.name, "operational_status": root.status,
             "task_success": root.task_success,
             "latency_ms": root.duration_ns / 1_000_000,
             "cost_usd": summarize([s for s in tracer.spans if s.trace_id == root.trace_id])["cost_usd"]}
            for root in tracer.spans if root.kind == "task"
        ],
        "spans": [asdict(s) for s in sorted(tracer.spans, key=lambda s: s.span_id)],
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, default=str))
