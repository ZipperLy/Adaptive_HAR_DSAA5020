"""Estimated model MACs; never inferred from wall-clock latency."""

from dataclasses import dataclass
from typing import Mapping


COMPONENTS = frozenset({"stage1", "head1", "stage2", "head2", "stage3"})


@dataclass(frozen=True)
class CostEstimate:
    estimated_macs: int | None
    known_macs_subtotal: int
    coverage: str
    source: str
    excluded_operations: str


@dataclass(frozen=True)
class CostProfile:
    """stage3 includes B3+H3. Omitted/None entries mean unknown, not zero."""

    macs: Mapping[str, int | None]
    source: str
    excluded_operations: str = "Non-MAC operations; quality and router measured separately"

    def __post_init__(self):
        if set(self.macs) - COMPONENTS:
            raise ValueError("Unknown component in MAC profile")
        if not self.source:
            raise ValueError("MAC estimation source is required")
        for value in self.macs.values():
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("MAC estimates must be nonnegative integers or None")

    def estimate(self, executed: list[str]) -> CostEstimate:
        values = [self.macs.get(name) for name in executed]
        known = [value for value in values if value is not None]
        complete = len(known) == len(values)
        return CostEstimate(sum(known) if complete else None, sum(known),
                            "complete" if complete else ("partial" if known else "unknown"),
                            self.source, self.excluded_operations)
