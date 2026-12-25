"""Observable sensor quality only. No labels or corruption truth are accepted."""

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class QualityConfig:
    groups: Mapping[str, tuple[int, ...]]
    suspected_failure_missing_ratio: float
    channel_scales: tuple[float, ...] | None = None
    signal_only: bool = False
    zero_epsilon: float = 1e-6
    low_variance_std: float = 1e-3
    stuck_epsilon: float = 1e-6

    def __post_init__(self):
        if any(not np.isfinite(v) or v < 0 for v in (self.zero_epsilon,self.low_variance_std,self.stuck_epsilon)):
            raise ValueError("Signal proxy definitions require finite nonnegative cutoffs")
        if not 0 < self.suspected_failure_missing_ratio <= 1:
            raise ValueError("suspected_failure_missing_ratio must be in (0,1]")
        if not self.groups or any(not name or not cols for name, cols in self.groups.items()):
            raise ValueError("Named nonempty sensor groups are required")
        indices = [i for cols in self.groups.values() for i in cols]
        if any(not isinstance(i, int) or i < 0 for i in indices):
            raise ValueError("Channel indices must be nonnegative integers")
        if len(set(indices)) != len(indices) or sorted(indices) != list(range(len(indices))):
            raise ValueError("Groups must partition all channels exactly once")
        if self.channel_scales is not None:
            scales = np.asarray(self.channel_scales, dtype=float)
            if scales.shape != (len(indices),) or not np.isfinite(scales).all() or (scales <= 0).any():
                raise ValueError("channel_scales must be finite positive per-channel values")


@dataclass(frozen=True)
class GroupQuality:
    missing_ratio: float | None
    suspected_failure: bool | None
    fluctuation_rms: float | None
    noise_proxy_rms: float | None
    valid_pairs: int
    valid_triples: int
    zero_fraction: float | None = None
    low_variance: bool | None = None
    stuck: bool | None = None
    unchanged_fraction: float | None = None


@dataclass(frozen=True)
class QualityFeatures:
    missing_ratio: float | None
    groups: dict[str, GroupQuality]
    fluctuation_rms: float | None
    noise_proxy_rms: float | None
    units: str
    signal_only: bool = False


def _variation(x: np.ndarray, valid: np.ndarray) -> tuple:
    pair_mask = valid[:-1] & valid[1:]
    triple_mask = valid[:-2] & valid[1:-1] & valid[2:]
    # Invalid entries are replaced only for arithmetic; masks exclude them.
    safe = np.where(valid, x, 0)
    try:
        with np.errstate(over="raise", invalid="raise"):
            first = np.diff(safe, axis=0)[pair_mask]
            second = np.diff(safe, n=2, axis=0)[triple_mask]
            fluctuation = float(np.sqrt(np.mean(first ** 2))) if first.size else None
            noise = float(np.sqrt(np.mean(second ** 2) / 6)) if second.size else None
    except FloatingPointError as exc:
        raise ValueError("Observation magnitudes overflow quality arithmetic; check units/scales") from exc
    return fluctuation, noise, int(first.size), int(second.size)


class QualityExtractor:
    def __init__(self, config: QualityConfig):
        self.config = config
        self.channels = sum(len(v) for v in config.groups.values())

    def extract(self, observed: np.ndarray, valid_mask: np.ndarray | None = None) -> QualityFeatures:
        x = np.asarray(observed, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != self.channels:
            raise ValueError("Observed window must have shape [T,C] matching sensor groups")
        valid = np.isfinite(x)
        if self.config.signal_only and (valid_mask is not None or not valid.all()):
            raise ValueError("Signal-only quality accepts finite observed signal and NO mask")
        if valid_mask is not None:
            mask = np.asarray(valid_mask)
            if mask.dtype != np.bool_ or mask.shape != x.shape:
                raise ValueError("valid_mask must be bool with the same shape as observed")
            valid &= mask
        if self.config.channel_scales is not None:
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    x = np.where(valid, x, 0) / np.asarray(self.config.channel_scales)
            except FloatingPointError as exc:
                raise ValueError("Observation scaling overflow; check channel_scales") from exc
        groups = {}
        for name, channels in self.config.groups.items():
            cols = list(channels)
            missing = float(1 - valid[:, cols].mean())
            variation, noise, pairs, triples = _variation(x[:, cols], valid[:, cols])
            groups[name] = GroupQuality(
                None if self.config.signal_only else missing,
                None if self.config.signal_only else missing >= self.config.suspected_failure_missing_ratio,
                variation, noise, pairs, triples,
                float(np.mean(np.abs(x[:,cols])<=self.config.zero_epsilon)) if self.config.signal_only else None,
                bool(np.max(np.std(x[:,cols],axis=0))<=self.config.low_variance_std) if self.config.signal_only else None,
                bool(np.max(np.ptp(x[:,cols],axis=0))<=self.config.stuck_epsilon) if self.config.signal_only else None,
                float(np.mean(np.abs(np.diff(x[:,cols],axis=0))<=self.config.stuck_epsilon)) if self.config.signal_only and len(x)>1 else None,
            )
        variation, noise, _, _ = _variation(x, valid)
        return QualityFeatures(None if self.config.signal_only else float(1 - valid.mean()), groups, variation, noise,
                               "scaled_observation" if self.config.channel_scales else "observation_units",self.config.signal_only)
