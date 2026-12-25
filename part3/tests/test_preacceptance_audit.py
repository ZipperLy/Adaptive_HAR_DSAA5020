"""Focused budget/preprocessing audit; no neural framework behavior is claimed."""

import numpy as np
import pytest

import adaptivehar_part3.engine as engine_module
from adaptivehar_part3.adapters import SharedComponentsAdapter
from adaptivehar_part3.budget import CostProfile
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.mock import MockStagedModel
from adaptivehar_part3.policies import Policy, PolicyConfig
from adaptivehar_part3.quality import QualityConfig, QualityExtractor


def extractor():
    return QualityExtractor(QualityConfig({"hand": (0, 1), "chest": (2, 3), "ankle": (4, 5)}, .8))


def test_filling_loses_missingness_but_original_mask_preserves_it():
    raw = np.ones((16, 6))
    raw[:, :2] = np.nan
    valid = np.isfinite(raw)
    filled = np.nan_to_num(raw)
    standardized = (filled - 2) / 3
    e = extractor()
    original = e.extract(raw)
    for processed in (filled, standardized):
        assert e.extract(processed).missing_ratio == 0  # information is lost
        preserved = e.extract(processed, valid)
        assert preserved.missing_ratio == original.missing_ratio
        assert preserved.groups["hand"].suspected_failure


def test_standardization_changes_noise_magnitudes_not_conferrable_thresholds():
    x = np.random.default_rng(9).normal(size=(16, 6))
    e = extractor()
    before = e.extract(x)
    after = e.extract((x - 8) / 4)
    assert after.noise_proxy_rms == pytest.approx(before.noise_proxy_rms / 4)
    assert after.fluctuation_rms == pytest.approx(before.fluctuation_rms / 4)
    assert after.missing_ratio == before.missing_ratio


def test_interpolated_values_do_not_enter_proxy_when_original_mask_supplied():
    e = QualityExtractor(QualityConfig({"sensor": (0,)}, 1))
    filled = np.array([[0.], [100.], [0.], [1.]])
    valid = np.array([[True], [False], [True], [True]])
    q = e.extract(filled, valid)
    assert q.fluctuation_rms == 1
    assert q.noise_proxy_rms is None
    assert q.groups["sensor"].valid_pairs == 1


@pytest.mark.parametrize("policy,thresholds,missing,target,macs", [
    (Policy.FULL, (0, 0), False, 3, 63),
    (Policy.CONFIDENCE, (0, 0), False, 1, 11),
    (Policy.CONFIDENCE, (1, 0), False, 2, 33),
    (Policy.CONFIDENCE, (1, 1), False, 3, 66),
    (Policy.QUALITY, (0, 0), False, 1, 11),
    (Policy.QUALITY, (0, 0), True, 3, 66),
])
def test_all_policy_cost_paths_with_independent_hand_counts(policy, thresholds, missing, target, macs):
    profile = CostProfile({"stage1": 10, "head1": 1, "stage2": 20, "head2": 2, "stage3": 33},
                          "hand_count_test_fixture_not_real_model")
    e = InferenceEngine(MockStagedModel(), PolicyConfig(policy, thresholds),
                        quality_extractor=extractor(), cost_profile=profile)
    x = np.zeros((16, 6))
    result = e.predict_one(x, sample_id="audit", observed=np.full_like(x, np.nan) if missing else x)
    assert result.exit_id == target
    assert result.estimated_macs == macs


def test_quality_and_router_time_are_in_total_but_not_model_macs(monkeypatch):
    now = [0]
    monkeypatch.setattr(engine_module, "perf_counter_ns", lambda: now[0])
    mock = MockStagedModel()
    def timed(fn, duration):
        def call(*args, **kwargs):
            result = fn(*args, **kwargs)
            now[0] += duration * 1_000_000
            return result
        return call
    adapter = SharedComponentsAdapter(mock.input_shape, 3, **{
        name: timed(getattr(mock, name), 10) for name in ("stage1", "head1", "stage2", "head2", "stage3")})
    q = extractor()
    q.extract = timed(q.extract, 7)
    monkeypatch.setattr(engine_module, "decide", timed(engine_module.decide, 3))
    cost = CostProfile({"stage1": 10, "head1": 1}, "test")
    r = InferenceEngine(adapter, PolicyConfig(Policy.QUALITY, (0, 0)), quality_extractor=q,
                        cost_profile=cost).predict_one(np.zeros((16, 6)), sample_id="clock", observed=np.zeros((16, 6)))
    assert r.quality_ms == 7
    assert r.router_ms == 3
    assert r.latency_ms == 30  # 7 quality + 20 model + 3 router
    assert r.estimated_macs == 11
