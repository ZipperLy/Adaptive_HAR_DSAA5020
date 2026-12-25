"""Inference contracts. Features may be opaque tensors from any backend."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class StagedModel(Protocol):
    input_shape: tuple[int, int]
    num_classes: int

    def inference_context(self) -> AbstractContextManager: ...
    def synchronize(self) -> None: ...
    def to_numpy(self, tensor: Any) -> np.ndarray: ...
    def stage1(self, model_input: np.ndarray) -> Any: ...
    def head1(self, features: Any) -> Any: ...
    def stage2(self, features: Any) -> Any: ...
    def head2(self, features: Any) -> Any: ...
    def stage3(self, features: Any) -> Any: ...


@dataclass(frozen=True)
class PredictionStats:
    prediction: int
    confidence: float
    entropy: float
    normalized_entropy: float


def prediction_stats(probabilities: np.ndarray, num_classes: int) -> PredictionStats:
    """Accept only categorical probabilities, never silently softmax logits."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape == (1, num_classes):
        p = p[0]
    if p.shape != (num_classes,) or num_classes < 2:
        raise ValueError("Expected one probability vector of length num_classes >= 2")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.isclose(p.sum(), 1, atol=1e-5, rtol=0):
        raise ValueError("Probabilities must sum to one; convert logits in the adapter")
    positive = p[p > 0]
    entropy = float(-np.sum(positive * np.log(positive)))
    return PredictionStats(int(p.argmax()), float(p.max()), entropy,
                           float(np.clip(entropy / np.log(num_classes), 0, 1)))


def validate_window(window: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    x = np.asarray(window)
    if x.shape != shape or x.dtype.kind not in "fiu":
        raise ValueError(f"Expected numeric model input shape {shape}")
    if not np.isfinite(x).all():
        raise ValueError("Model input must be finite; supply separately preprocessed X")
    with np.errstate(over="ignore"):
        x = x.astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Model input overflows float32")
    return x[None, ...]
