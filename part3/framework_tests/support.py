"""Real-framework acceptance helpers, not training or a production model loader."""

import ast
from collections import Counter
from contextlib import contextmanager
from functools import wraps
import hashlib
from pathlib import Path
from typing import List, Tuple

import keras
import numpy as np
import torch

from adaptivehar_part3.adapters import bind_keras_liteattcnn
from adaptivehar_part3.budget import CostProfile


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261223


def build_original_function():
    path = ROOT / "vendor/efficienthar-lite/src/models/liteattcnn.py"
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "build_liteattcnn_multi_exit")
    source = ast.get_source_segment(text, function)
    def none_only(attention_type, *args, **kwargs):
        if attention_type != "none":
            raise ValueError("Acceptance bridge only supports upstream attention_type=none")
        return None
    namespace = {"Tuple": Tuple, "List": List, "Model": keras.Model,
                 "layers": keras.layers, "get_attention_layer": none_only}
    # Only import/type/attention bindings are replaced; original function AST
    # is executed unchanged. No upstream import or file write is performed.
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function.name], {
        "source_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "function_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "bridge": "unchanged_upstream_function_AST_with_keras3_bindings_none_attention_only",
    }


def make_model():
    keras.utils.set_random_seed(SEED)
    build, provenance = build_original_function()
    model = build(input_shape=(128, 18), num_classes=12, attention_type="none")
    model.eval()
    views = {}
    def factory(**kwargs):
        view = keras.Model(**kwargs)
        view.eval()
        views[kwargs["name"].removeprefix("part3_")] = view
        return view
    adapter = bind_keras_liteattcnn(model, model_factory=factory,
                                  to_numpy=keras.ops.convert_to_numpy,
                                  inference_context=torch.inference_mode)
    x = np.random.default_rng(SEED).normal(0, .1, (128, 18)).astype(np.float32)
    return model, adapter, views, x, provenance


def component(name):
    for prefix, part in (("block1_", "stage1"), ("block2_", "stage2"),
                         ("block3_", "stage3"), ("exit1", "head1"),
                         ("exit2", "head2"), ("exit3", "stage3")):
        if name.startswith(prefix):
            return part
    raise AssertionError(f"Unclassified layer {name}")


def layer_macs(layer, output):
    positions = int(np.prod(tuple(output.shape)[:-1]))
    if isinstance(layer, (keras.layers.Conv1D, keras.layers.Dense)):
        return positions * int(np.prod(tuple(layer.kernel.shape)))
    if isinstance(layer, keras.layers.SeparableConv1D):
        return positions * (int(np.prod(tuple(layer.depthwise_kernel.shape)))
                            + int(np.prod(tuple(layer.pointwise_kernel.shape))))
    allowed = (keras.layers.BatchNormalization, keras.layers.ReLU, keras.layers.Add,
               keras.layers.MaxPooling1D, keras.layers.GlobalAveragePooling1D, keras.layers.Dropout)
    assert isinstance(layer, allowed), f"Unknown cost operation {type(layer)}"
    return 0  # explicitly excluded non-MAC operations, never an unknown layer


class LayerObserver:
    """Wrap real eager layer.call; never rely on the router's execution log."""
    def __init__(self, model):
        self.model = model
        self.layers = [l for l in model.layers if not isinstance(l, keras.layers.InputLayer)]
        self.reset()

    def reset(self):
        self.counts = Counter()
        self.inputs, self.outputs, self.macs = {}, {}, Counter()

    @contextmanager
    def observe(self):
        originals = []
        for layer in self.layers:
            original = layer.call
            had_instance_call = "call" in layer.__dict__
            originals.append((layer, original, had_instance_call))
            def wrap(layer, original):
                @wraps(original)
                def counted(*args, **kwargs):
                    self.counts[layer.name] += 1
                    self.inputs[layer.name] = args[0] if args else kwargs["inputs"]
                    out = original(*args, **kwargs)
                    self.outputs[layer.name] = out
                    self.macs[component(layer.name)] += layer_macs(layer, out)
                    return out
                return counted
            layer.call = wrap(layer, original)
        try:
            yield self
        finally:
            for layer, original, had_instance_call in originals:
                if had_instance_call:
                    layer.call = original
                else:
                    del layer.call


def static_profile():
    # Independently derived for default widths, T=128,C=18,K=12.
    # Conv: L*Cin*Cout*k; sep: L*(Cin*k+Cin*Cout); projection and Dense included.
    costs = {
        "stage1": 128 * (18 * 40 * 5 + 40 * 40 * 5 + 18 * 40),
        "head1": 40 * 40 + 40 * 12,
        "stage2": 64 * (40 * 5 + 40 * 80 + 80 * 5 + 80 * 80 + 40 * 80),
        "head2": 80 * 80 + 80 * 12,
        "stage3": 32 * (80 * 5 + 80 * 160 + 160 * 5 + 160 * 160 + 80 * 160) + 160 * 12,
    }
    return CostProfile(costs, "static_upstream_default_none_T128_C18_K12_analytic_acceptance_only",
                       "BN, ReLU, pooling, residual additions, biases, softmax and control operations")
