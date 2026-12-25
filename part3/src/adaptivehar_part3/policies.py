"""Deterministic, configurable policies. Example thresholds are not calibrated."""

from dataclasses import dataclass
from enum import Enum
import math

from .contracts import PredictionStats
from .quality import QualityFeatures


class Policy(str, Enum):
    FULL = "full"
    CONFIDENCE = "confidence_only"
    QUALITY = "quality_aware"


@dataclass(frozen=True)
class PolicyConfig:
    policy: Policy
    confidence_thresholds: tuple[float, float] = (1.0, 1.0)
    max_missing_ratio: float = 0.0
    max_group_missing_ratio: float = 0.0
    max_fluctuation_rms: float | None = None
    max_noise_proxy_rms: float | None = None
    max_normalized_entropy: float | None = None
    block_suspected_failure: bool = True
    signal_only: bool = False
    max_zero_group_fraction: float | None = None
    max_low_variance_groups: int | None = None
    max_stuck_groups: int | None = None
    max_unchanged_group_fraction: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "policy", Policy(self.policy))
        object.__setattr__(self, "confidence_thresholds", tuple(self.confidence_thresholds))
        if len(self.confidence_thresholds) != 2:
            raise ValueError("Need thresholds for Exit 1 and Exit 2")
        probabilities = [*self.confidence_thresholds, self.max_missing_ratio, self.max_group_missing_ratio]
        if self.max_normalized_entropy is not None:
            probabilities.append(self.max_normalized_entropy)
        probabilities.extend(v for v in (self.max_zero_group_fraction,self.max_unchanged_group_fraction) if v is not None)
        if any(v is not None and (type(v) is not int or v<0) for v in (self.max_low_variance_groups,self.max_stuck_groups)):
            raise ValueError("Group count caps must be nonnegative integers")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in probabilities):
            raise ValueError("Probability/ratio thresholds must be finite and in [0,1]")
        for v in (self.max_fluctuation_rms, self.max_noise_proxy_rms):
            if v is not None and (not math.isfinite(v) or v < 0):
                raise ValueError("Variation thresholds must be finite nonnegative or None")


@dataclass(frozen=True)
class Decision:
    exit_now: bool
    reason: str


def decide(config: PolicyConfig, exit_id: int, stats: PredictionStats,
           quality: QualityFeatures | None) -> Decision:
    if exit_id not in (1, 2, 3):
        raise ValueError("exit_id must be 1, 2 or 3")
    if exit_id == 3:
        return Decision(True, "final_exit")
    if config.policy == Policy.FULL:
        return Decision(False, "full_requires_exit3")
    if stats.confidence < config.confidence_thresholds[exit_id - 1]:
        return Decision(False, "low_confidence")
    if config.policy == Policy.CONFIDENCE:
        return Decision(True, "confidence_pass")
    if quality is None:
        return Decision(False, "quality_unavailable")
    if config.signal_only != quality.signal_only:
        return Decision(False,"quality_mode_mismatch")
    if not config.signal_only and quality.missing_ratio > config.max_missing_ratio:
        return Decision(False, "overall_missing")
    if not config.signal_only and any(g.missing_ratio > config.max_group_missing_ratio for g in quality.groups.values()):
        return Decision(False, "group_missing")
    if not config.signal_only and config.block_suspected_failure and any(g.suspected_failure for g in quality.groups.values()):
        return Decision(False, "suspected_group_failure")
    if config.signal_only:
        for field,limit in (("zero_fraction",config.max_zero_group_fraction),("unchanged_fraction",config.max_unchanged_group_fraction)):
            if limit is not None and any(getattr(g,field) is None or getattr(g,field)>limit for g in quality.groups.values()):
                return Decision(False,"high_group_"+field)
        for field,limit in (("low_variance",config.max_low_variance_groups),("stuck",config.max_stuck_groups)):
            if limit is not None and sum(bool(getattr(g,field)) for g in quality.groups.values())>limit:
                return Decision(False,"too_many_"+field+"_groups")
    for name, limit in (("fluctuation_rms", config.max_fluctuation_rms),
                        ("noise_proxy_rms", config.max_noise_proxy_rms)):
        if limit is not None:
            value = getattr(quality, name)
            if value is None:
                return Decision(False, f"{name}_unavailable")
            if value > limit:
                return Decision(False, f"high_{name}")
    if config.max_normalized_entropy is not None and stats.normalized_entropy > config.max_normalized_entropy:
        return Decision(False, "high_entropy")
    return Decision(True, "quality_and_confidence_pass")
