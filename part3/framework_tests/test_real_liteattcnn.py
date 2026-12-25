"""Keras 3 + torch CPU acceptance on the actual upstream function, no fitting."""

from time import perf_counter_ns

import keras
import numpy as np
import pytest
import torch

from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.policies import Policy, PolicyConfig
from adaptivehar_part3.quality import QualityConfig, QualityExtractor
from support import make_model, LayerObserver, component, static_profile


@pytest.fixture(scope="module")
def real_model(evidence):
    model, adapter, views, x, provenance = make_model()
    evidence.update(provenance)
    evidence["input_shape"] = [1, 128, 18]
    evidence["classes"] = 12
    evidence["parameter_count"] = model.count_params()
    assert torch.version.cuda is None
    assert keras.backend.backend() == "torch"
    assert all(str(w.value.device) == "cpu" for w in model.weights)
    return model, adapter, views, x


def test_all_three_full_vectors_match_and_weights_are_shared(real_model, evidence):
    model, adapter, views, x = real_model
    original_weight_ids = {id(w) for w in model.weights}
    for view in views.values():
        assert all(id(w) in original_weight_ids for w in view.weights)
        assert all(model.get_layer(l.name) is l for l in view.layers if not isinstance(l, keras.layers.InputLayer))
    assert set().union(*({id(w) for w in v.weights} for v in views.values())) == original_weight_ids
    with torch.inference_mode():
        reference = [keras.ops.convert_to_numpy(p) for p in model(x[None], training=False)]
        f1 = adapter.stage1(x[None])
        f2 = adapter.stage2(f1)
        actual = [adapter.head1(f1), adapter.head2(f2), adapter.stage3(f2)]
        errors = []
        for expected, out in zip(reference, actual):
            out = keras.ops.convert_to_numpy(out)
            np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)
            errors.append(float(np.max(np.abs(out - expected))))
    evidence["parity"] = {"max_absolute_errors": errors,
                          "shared_weight_objects": len(original_weight_ids),
                          "reference_probabilities": [r.tolist() for r in reference],
                          "scope": "same_random_weights_full_vs_staged_not_cross_backend"}


@pytest.mark.parametrize("name,policy,thresholds,dirty,target", [
    ("confidence_e1", Policy.CONFIDENCE, (0, 0), False, 1),
    ("confidence_e2", Policy.CONFIDENCE, (1, 0), False, 2),
    ("confidence_e3", Policy.CONFIDENCE, (1, 1), False, 3),
    ("full", Policy.FULL, (1, 1), False, 3),
    ("quality_e1", Policy.QUALITY, (0, 0), False, 1),
    ("quality_e3_missing", Policy.QUALITY, (0, 0), True, 3),
])
def test_runtime_layers_reuse_costs_and_latency(real_model, evidence, name, policy, thresholds, dirty, target):
    model, adapter, views, x = real_model
    observer = LayerObserver(model)
    before = [keras.ops.convert_to_numpy(w).copy() for w in model.weights]
    profile = static_profile()
    with observer.observe(), torch.inference_mode():
        reference = [keras.ops.convert_to_numpy(p) for p in model(x[None], training=False)]
        # Calibrate the OBSERVER, not routing parameters: all real layers must
        # be observed once in the complete model before testing zero counts.
        assert set(observer.counts) == {l.name for l in observer.layers}
        assert all(count == 1 for count in observer.counts.values())
        assert dict(observer.macs) == profile.macs
        observer.reset()
        groups = {"hand": tuple(range(6)), "chest": tuple(range(6, 12)), "ankle": tuple(range(12, 18))}
        engine = InferenceEngine(adapter, PolicyConfig(policy, thresholds),
            quality_extractor=QualityExtractor(QualityConfig(groups, .8)), cost_profile=profile)
        outer = perf_counter_ns()
        record = engine.predict_one(x, sample_id=name, observed=np.full_like(x, np.nan) if dirty else x)
        outer_ms = (perf_counter_ns() - outer) / 1e6
        assert record.exit_id == target
        visited = {"stage1"}
        if target >= 2:
            visited.add("stage2")
        if target == 3:
            visited.add("stage3")
        if policy != Policy.FULL:
            visited.add("head1")
            if target >= 2:
                visited.add("head2")
        for layer in observer.layers:
            assert observer.counts[layer.name] == int(component(layer.name) in visited), layer.name
        if target >= 2:
            f1 = observer.outputs["block1_pool"]
            assert observer.inputs["block2_sepconv1"] is f1
            assert observer.inputs["block2_proj"] is f1
        if target == 3:
            f2 = observer.outputs["block2_pool"]
            assert observer.inputs["block3_sepconv1"] is f2
            assert observer.inputs["block3_proj"] is f2
        actual = keras.ops.convert_to_numpy(observer.outputs[f"exit{target}"])
        np.testing.assert_allclose(actual, reference[target - 1], rtol=1e-5, atol=1e-6)
        assert record.prediction == int(reference[target - 1].argmax())
        assert record.estimated_macs == sum(observer.macs.values()) == sum(profile.macs[k] for k in visited)
        assert 0 < record.latency_ms <= outer_ms
        assert record.latency_ms >= record.quality_ms + record.router_ms + sum(t for t in record.component_ms.values() if t is not None)
        assert record.router_ms >= 0
        assert record.quality_ms > 0 if policy == Policy.QUALITY else record.quality_ms == 0
    for value, weight in zip(before, model.weights):
        np.testing.assert_array_equal(value, keras.ops.convert_to_numpy(weight))
    evidence["cases"][name] = {"record": record.to_dict(), "outer_latency_ms": outer_ms,
        "layer_counts": {l.name: observer.counts[l.name] for l in observer.layers},
        "runtime_shape_model_macs": dict(observer.macs),
        "boundary_tensor_identity_verified": target >= 2,
        "max_absolute_error": float(np.max(np.abs(actual - reference[target - 1]))),
        "weights_and_bn_state_unchanged": True,
        "latency_note": "instrumented_functional_observation_not_a_speed_benchmark"}


def test_extra_classification_heads_cost_and_unknown_profile(real_model, evidence):
    model, adapter, views, x = real_model
    p = static_profile().macs
    assert p == {"stage1": 1576960, "head1": 2080, "stage2": 857600,
                 "head2": 7360, "stage3": 1678720}
    full = p["stage1"] + p["stage2"] + p["stage3"]
    late = sum(p.values())
    assert late - full == 9440
    record = InferenceEngine(adapter, PolicyConfig(Policy.FULL)).predict_one(x, sample_id="unknown")
    assert record.estimated_macs is None and record.cost_coverage == "unknown"
    evidence["model_mac_audit"] = {"components": p, "full": full, "late_exit": late,
                                   "extra_early_heads": late - full,
                                   "excluded": static_profile().excluded_operations}
