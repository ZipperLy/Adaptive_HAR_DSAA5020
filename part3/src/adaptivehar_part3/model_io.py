"""Trusted local Keras deliveries; no training, fallback models, or observers."""
from dataclasses import dataclass
import importlib
import os
import importlib.metadata
from pathlib import Path
from contextlib import nullcontext

from .adapters import bind_keras_liteattcnn
from .budget import CostProfile
from .data_io import checked_file, digest


def resolve(symbol):
    module, name = symbol.split(":", 1)
    return getattr(importlib.import_module(module), name)


@dataclass
class PreparedModel:
    spec: dict
    adapter: object
    cost: CostProfile
    observer_enabled: bool = False

    @property
    def identity(self):
        return digest({k: v for k, v in self.spec.items() if k != "frozen_policy"})


def load_keras(base, spec, schema):
    if spec["schema_sha256"] != digest(schema): raise ValueError("Model channel/class schema mismatch")
    if spec["backend"] != "torch": raise ValueError("This validated loader currently supports Keras 3 torch CPU")
    if os.environ.get("KERAS_BACKEND") != "torch":
        raise ValueError("Set KERAS_BACKEND=torch before importing Keras")
    import keras
    import torch
    for package, expected in spec["runtime_versions"].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError(f"Model runtime version mismatch for {package}")
    if keras.backend.backend() != "torch" or torch.version.cuda is not None:
        raise ValueError("CPU-only Keras/torch environment required by this executor")
    for name in spec.get("registration_modules", []): importlib.import_module(name)
    custom = {name: resolve(symbol) for name, symbol in spec.get("custom_objects", {}).items()}
    checkpoint = checked_file(base, spec["checkpoint"])
    if spec["format"] == "keras":
        model = keras.models.load_model(checkpoint, compile=False, safe_mode=True, custom_objects=custom)
    elif spec["format"] == "weights":
        model = resolve(spec["model_factory"])(**spec["architecture_config"])
        model.load_weights(checkpoint)
    else:
        raise ValueError("Expected keras or weights format")
    model.eval()
    if spec.get("adapter_factory"):
        # Part 2 must expose make_adapter(model, keras_api, torch_api) without
        # instrumentation; no assumed Group Dropout architecture or settings.
        adapter = resolve(spec["adapter_factory"])(model=model, keras_api=keras, torch_api=torch)
    else:
        adapter = bind_keras_liteattcnn(model, model_factory=keras.Model,
            to_numpy=keras.ops.convert_to_numpy, inference_context=torch.inference_mode)
    if tuple(adapter.input_shape) != tuple(schema["input_shape"]) or adapter.num_classes != len(schema["classes"]):
        raise ValueError("Loaded architecture does not match schema")
    if any(str(w.value.device) != "cpu" for w in model.weights): raise ValueError("Expected CPU weights")
    profile = spec["cost_profile"]
    cost = CostProfile(profile["macs"], profile["source"], profile["excluded_operations"])
    if cost.estimate(["stage1", "head1", "stage2", "head2", "stage3"]).coverage != "complete":
        raise ValueError("Calibration objective needs a complete declared MAC profile")
    return PreparedModel(spec, adapter, cost, observer_enabled=False)
