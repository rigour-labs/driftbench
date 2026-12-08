"""A second hard stop for paid entrants, in the provider's billed dollars (OpenRouter only).

The run's Budget counts each review's reported cost, which is Claude Code's
list-price estimate. For a model Claude Code doesn't price, that estimate can
be far from the bill (on Haiku 5.5 through OpenRouter it was about 40 times
the bill per head), so a cap in estimated dollars says little about money
spent. This guard reads the key's cumulative billed usage before every paid
review and allows it only while

    usage now - usage at the run's start + per-head bound <= cap

`start_usd` is read once for the whole run (run.yml's start job), so jobs
running at the same time share one cap. It fails closed: when the usage can't
be read, nothing more paid runs.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Callable

from bench.labels.openrouter import OpenRouterError, key_usage


@dataclasses.dataclass
class BilledGuard:
    max_usd: float          # the cap on billed dollars across the whole run
    start_usd: float        # the key's cumulative usage when the run began
    bound_usd: float        # the most one paid review may bill
    read_usage: Callable[[], float] = key_usage
    last_usage: float | None = None
    stop_reason: str = ""

    def allows(self) -> bool:
        """Whether one more paid review fits under the billed cap; False for good once it doesn't."""
        if self.stop_reason:
            return False
        try:
            self.last_usage = self.read_usage()
        except OpenRouterError as exc:
            self.stop_reason = f"budget: billed usage unreadable ({exc}); stopped, fail closed"
            return False
        billed = self.last_usage - self.start_usd
        if billed + self.bound_usd > self.max_usd:
            self.stop_reason = (f"budget: ${billed:.2f} billed of ${self.max_usd:.2f}; "
                                f"this review could bill up to ${self.bound_usd:.2f}")
            return False
        return True

    def as_record(self) -> dict:
        billed = None if self.last_usage is None else round(self.last_usage - self.start_usd, 6)
        return {"max_usd": self.max_usd, "start_usd": self.start_usd, "bound_usd": self.bound_usd,
                "billed_usd_at_last_check": billed, "stopped": self.stop_reason or None}
