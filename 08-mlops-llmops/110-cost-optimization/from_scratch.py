"""Token billing and cascade arithmetic using fictional rates."""

from dataclasses import dataclass
from math import isfinite

NANOS_PER_USD = 1_000_000_000


def require_nonnegative_int(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class Rates:
    """Integer nanodollars per token. 1,000 equals USD 1 per million tokens."""

    input: int
    cached_input: int
    output: int

    def __post_init__(self) -> None:
        for name in ("input", "cached_input", "output"):
            require_nonnegative_int(getattr(self, name), name)
        if self.cached_input > self.input:
            raise ValueError("cached input cannot cost more than uncached input")

    def charge(self, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> int:
        require_nonnegative_int(input_tokens, "input_tokens")
        require_nonnegative_int(output_tokens, "output_tokens")
        require_nonnegative_int(cached_tokens, "cached_tokens")
        if cached_tokens > input_tokens:
            raise ValueError("cached_tokens cannot exceed input_tokens")
        return (
            (input_tokens - cached_tokens) * self.input
            + cached_tokens * self.cached_input
            + output_tokens * self.output
        )


def expected_cascade_cost(
    small_cost: float,
    validation_cost: float,
    premium_cost: float,
    fallback_probability: float,
) -> float:
    """Expected spend in a common currency unit, with a fixed cost per stage."""
    if any(not isfinite(cost) or cost < 0 for cost in (small_cost, validation_cost, premium_cost)):
        raise ValueError("costs must be finite and nonnegative")
    if not 0 <= fallback_probability <= 1:
        raise ValueError("fallback_probability must be between zero and one")
    return small_cost + validation_cost + fallback_probability * premium_cost


def main() -> None:
    small, validation, premium = 0.004, 0.001, 0.020
    break_even = 1 - (small + validation) / premium
    print(f"Fictional prices | price-only break-even fallback rate: {break_even:.0%}")
    for probability in (0.25, 0.75, 1.00):
        cascade = expected_cascade_cost(small, validation, premium, probability)
        print(f"fallback={probability:.0%}  cascade=${cascade:.3f}  direct=${premium:.3f}")


if __name__ == "__main__":
    main()
