from collections import Counter
from contextlib import contextmanager

import numpy as np
import pytest

from adaptivehar_part3.adapters import SharedComponentsAdapter
from adaptivehar_part3.budget import CostProfile
from adaptivehar_part3.contracts import prediction_stats
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.mock import MockStagedModel
from adaptivehar_part3.policies import Policy, PolicyConfig


@pytest.mark.parametrize("target,thresholds", [(1, (0, 0)), (2, (1, 0)), (3, (1, 1))])
def test_real_skip_reuse_and_reference_prediction(target, thresholds):
    model = MockStagedModel(seed=7)
    x = np.random.default_rng(15).normal(size=model.input_shape).astype(np.float32)
    reference = model.all_exits_reference(x[None])
    result = InferenceEngine(model, PolicyConfig(Policy.CONFIDENCE, thresholds),
                             cost_profile=model.cost_profile()).predict_one(x, sample_id="sample")
    assert result.exit_id == target
    assert result.executed_stages == list(range(1, target + 1))
    for stage in (1, 2, 3):
        assert model.calls[f"stage{stage}"] == int(stage <= target)
        assert model.calls[f"head{stage}"] == int(stage <= target)
    if target >= 2:
        assert model.stage_inputs[2] is model.stage_outputs[1]
    if target == 3:
        assert model.stage_inputs[3] is model.stage_outputs[2]
    expected = prediction_stats(reference[target - 1], 3)
    assert result.prediction == expected.prediction
    assert result.confidence == pytest.approx(expected.confidence)
    assert result.entropy == pytest.approx(expected.entropy)
    assert result.component_ms["stage3"] is None if target < 3 else result.component_ms["stage3"] >= 0


def test_all_exit_probabilities_equal_monolithic_reference():
    model = MockStagedModel(seed=8)
    x = np.random.default_rng(1).normal(size=(1, *model.input_shape)).astype(np.float32)
    expected = model.all_exits_reference(x)
    f1 = model.stage1(x)
    p1 = model.head1(f1)
    f2 = model.stage2(f1)
    p2 = model.head2(f2)
    p3 = model.stage3(f2)
    for a, b in zip((p1, p2, p3), expected):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)


def test_full_skips_early_heads_quality_and_matches_reference():
    model = MockStagedModel()
    x = np.ones(model.input_shape, dtype=np.float32)
    class ForbiddenExtractor:
        def extract(self, *args):
            pytest.fail("Full policy must not extract sensor quality")
    result = InferenceEngine(model, PolicyConfig(Policy.FULL), quality_extractor=ForbiddenExtractor(),
                             cost_profile=model.cost_profile()).predict_one(x, sample_id="full", observed=x)
    assert model.calls == Counter(stage1=1, stage2=1, stage3=1, head3=1)
    assert result.executed_heads == [3]
    assert result.quality_ms == 0
    assert not result.quality_features["available"]
    assert result.confidence == pytest.approx(model.all_exits_reference(x[None])[2].max())
    costs = model.cost_profile().macs
    assert result.estimated_macs == sum(costs[c] for c in ("stage1", "stage2", "stage3"))


def test_late_exit_cost_includes_previous_heads():
    model = MockStagedModel()
    result = InferenceEngine(model, PolicyConfig(Policy.CONFIDENCE, (1, 1)),
                             cost_profile=model.cost_profile()).predict_one(np.zeros(model.input_shape), sample_id="late")
    assert result.estimated_macs == sum(model.cost_profile().macs.values())
    assert result.executed_heads == [1, 2, 3]


@pytest.mark.parametrize("profile,coverage,subtotal", [({}, "unknown", 0), ({"stage1": 10}, "partial", 10)])
def test_unknown_cost_is_not_zero(profile, coverage, subtotal):
    model = MockStagedModel()
    result = InferenceEngine(model, PolicyConfig(Policy.FULL), cost_profile=CostProfile(profile, "test"))
    record = result.predict_one(np.zeros(model.input_shape), sample_id="unknown-cost")
    assert record.estimated_macs is None
    assert record.cost_coverage == coverage
    assert record.known_macs_subtotal == subtotal


def test_backend_hooks_wrap_only_executed_calls():
    mock = MockStagedModel()
    events = []
    @contextmanager
    def context():
        events.append("enter")
        yield
        events.append("leave")
    adapter = SharedComponentsAdapter(mock.input_shape, 3, mock.stage1, mock.head1,
        mock.stage2, mock.head2, mock.stage3, to_numpy=lambda x: (events.append("materialize") or x),
        synchronize=lambda: events.append("sync"), inference_context=context)
    r = InferenceEngine(adapter, PolicyConfig(Policy.CONFIDENCE, (0, 0))).predict_one(
        np.zeros(mock.input_shape), sample_id="hooks")
    assert r.exit_id == 1
    assert events == ["sync", "enter", "sync", "materialize", "sync", "leave", "sync"]


@pytest.mark.parametrize("bad", [np.zeros((3, 4)), np.full((16, 6), np.nan), np.full((16, 6), np.inf), np.full((16, 6), 1e100)])
def test_bad_model_input_rejected_before_stages(bad):
    model = MockStagedModel()
    with pytest.raises(ValueError):
        InferenceEngine(model, PolicyConfig(Policy.FULL)).predict_one(bad, sample_id="bad")
    assert not model.calls


@pytest.mark.parametrize("p", [[np.nan, 0, 1], [-1, 1, 1], [2, 1, 0], [.1, .1, .1], [[.5, .5]]])
def test_malformed_probabilities_rejected(p):
    with pytest.raises(ValueError):
        prediction_stats(np.array(p), 3)


def test_entropy_limits_and_ties():
    certain = prediction_stats(np.array([1, 0, 0]), 3)
    assert certain.entropy == 0
    uniform = prediction_stats(np.full(3, 1 / 3), 3)
    assert uniform.normalized_entropy == pytest.approx(1)
    assert uniform.prediction == 0
