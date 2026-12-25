"""Synthetic, untrained NumPy reference model for FUNCTIONAL TESTS ONLY."""

from collections import Counter
from contextlib import nullcontext

import numpy as np

from .budget import CostProfile


class MockStagedModel:
    """One parameter set with pooled feature reuse and three softmax heads.

    This is not LiteAttCNN or a trained HAR model. all_exits_reference is a
    monolithic reference using the very same weights, for numerical parity.
    """

    def __init__(self, seed: int = 42, input_shape: tuple[int, int] = (16, 6),
                 num_classes: int = 3):
        if input_shape[0] < 4 or input_shape[0] % 4:
            raise ValueError("Mock time length must be a positive multiple of 4")
        self.input_shape = input_shape
        self.num_classes = num_classes
        rng = np.random.default_rng(seed)
        self.widths = (6, 8, 10)
        dims = (input_shape[1], *self.widths)
        self.backbones = [rng.normal(0, .2, (a, b)) for a, b in zip(dims[:-1], dims[1:])]
        self.heads = [rng.normal(0, .2, (d, num_classes)) for d in self.widths]
        self.calls = Counter()
        self.stage_inputs = {}
        self.stage_outputs = {}

    inference_context = staticmethod(nullcontext)
    synchronize = staticmethod(lambda: None)
    to_numpy = staticmethod(np.asarray)

    def reset_trace(self):
        self.calls.clear()
        self.stage_inputs.clear()
        self.stage_outputs.clear()

    def _block(self, x, index):
        h = np.maximum(x @ self.backbones[index], 0)
        if index < 2:
            # Matches the two downsampling boundaries, NOT LiteAttCNN math.
            h = h.reshape(h.shape[0], h.shape[1] // 2, 2, h.shape[2]).max(axis=2)
        return h

    def _head(self, features, index):
        logits = features.mean(axis=1) @ self.heads[index]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def _stage(self, x, index):
        self.calls[f"stage{index + 1}"] += 1
        self.stage_inputs[index + 1] = x
        result = self._block(x, index)
        self.stage_outputs[index + 1] = result
        return result

    def stage1(self, x):
        return self._stage(x, 0)

    def head1(self, f):
        self.calls["head1"] += 1
        return self._head(f, 0)

    def stage2(self, f):
        return self._stage(f, 1)

    def head2(self, f):
        self.calls["head2"] += 1
        return self._head(f, 1)

    def stage3(self, f):
        f = self._stage(f, 2)
        self.calls["head3"] += 1
        return self._head(f, 2)

    def all_exits_reference(self, batch):
        f1 = self._block(batch, 0)
        f2 = self._block(f1, 1)
        f3 = self._block(f2, 2)
        return [self._head(f, i) for i, f in enumerate((f1, f2, f3))]

    def cost_profile(self):
        t, c = self.input_shape
        a, b, d = self.widths
        return CostProfile({
            "stage1": t * c * a, "head1": a * self.num_classes,
            "stage2": (t // 2) * a * b, "head2": b * self.num_classes,
            "stage3": (t // 4) * b * d + d * self.num_classes,
        }, "analytic_dense_matmul_count_of_untrained_numpy_mock_only",
           "ReLU, max/mean pooling, softmax, quality, router and memory operations")
