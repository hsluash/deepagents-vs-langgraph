"""Cost estimate from recorded per-call token usage. Prices come from settings, never typed here.

Each model call is priced on its own, because some models (Claude Haiku 5.5) bill the whole call
at a higher rate once that call's prompt passes a threshold. Cached prompt tokens are cheaper to
read and slightly dearer to write than ordinary input, so they are priced separately.
"""

from collections.abc import Iterable
from typing import NamedTuple

from pydantic import BaseModel

from agentbench.metrics import CallUsage


class CostSteps(NamedTuple):
    """The same usage priced in three steps, to show where a cost difference comes from."""

    flat: float  # every token at the base price, no cache discount
    tiered: float  # + the higher long-prompt rate on calls above the threshold
    actual: float  # + cache read/write pricing (the figure reported as the estimate)


class Pricing(BaseModel):
    input: float
    output: float
    input_long: float
    output_long: float
    long_threshold: int
    cache_read_multiplier: float = 0.10
    cache_write_multiplier: float = 1.25

    @classmethod
    def from_settings(cls, s) -> "Pricing":  # noqa: ANN001
        return cls(
            input=s.price_input,
            output=s.price_output,
            input_long=s.price_input_long,
            output_long=s.price_output_long,
            long_threshold=s.long_prompt_threshold,
            cache_read_multiplier=s.cache_read_multiplier,
            cache_write_multiplier=s.cache_write_multiplier,
        )

    def call_cost(self, call: CallUsage) -> float:
        long = call.input_tokens > self.long_threshold
        price_in = self.input_long if long else self.input
        price_out = self.output_long if long else self.output
        fresh = max(call.input_tokens - call.cache_read - call.cache_write, 0)
        dollars = (
            fresh * price_in
            + call.cache_read * price_in * self.cache_read_multiplier
            + call.cache_write * price_in * self.cache_write_multiplier
            + call.output_tokens * price_out
        )
        return dollars / 1_000_000

    def run_cost(self, calls: Iterable[CallUsage]) -> float:
        return sum(self.call_cost(c) for c in calls)

    def run_steps(self, calls: Iterable[CallUsage]) -> CostSteps:
        """Price one run three ways: flat, with the long-prompt tier, and with caching."""
        calls = list(calls)
        flat = sum(c.input_tokens * self.input + c.output_tokens * self.output for c in calls)
        uncached = [c.model_copy(update={"cache_read": 0, "cache_write": 0}) for c in calls]
        return CostSteps(flat / 1_000_000, self.run_cost(uncached), self.run_cost(calls))
