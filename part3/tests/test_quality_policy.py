from dataclasses import replace
import inspect

import numpy as np
import pytest

from adaptivehar_part3.contracts import PredictionStats
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.mock import MockStagedModel
from adaptivehar_part3.policies import Policy, PolicyConfig, decide
from adaptivehar_part3.quality import QualityConfig, QualityExtractor


def extractor():
    return QualityExtractor(QualityConfig({"hand": (0, 1), "chest": (2, 3), "ankle": (4, 5)}, .8))


def test_missing_and_mask_and_inf_are_observable():
    observed = np.zeros((16, 6))
    observed[:, :2] = np.nan
    observed[0, 2] = np.inf
    mask = np.ones_like(observed, dtype=bool)
    mask[1, 2] = False
    q = extractor().extract(observed, mask)
    assert q.missing_ratio == pytest.approx(34 / 96)
    assert q.groups["hand"].missing_ratio == 1
    assert q.groups["hand"].suspected_failure
    assert q.groups["hand"].noise_proxy_rms is None
    assert q.groups["chest"].missing_ratio == pytest.approx(2 / 32)
    assert not q.groups["ankle"].suspected_failure


@pytest.mark.parametrize("length", [1, 2, 16])
def test_all_missing_has_no_fake_zero_noise(length):
    q = extractor().extract(np.full((length, 6), np.nan))
    assert q.missing_ratio == 1
    assert all(g.suspected_failure for g in q.groups.values())
    assert q.noise_proxy_rms is None
    assert q.fluctuation_rms is None


def test_flat_signal_is_not_failure_and_noise_proxy_detects_fluctuation():
    flat = extractor().extract(np.zeros((16, 6)))
    alternating = np.repeat((np.arange(16) % 2 * 20.)[:, None], 6, axis=1)
    rough = extractor().extract(alternating)
    assert not any(g.suspected_failure for g in flat.groups.values())
    assert flat.fluctuation_rms == flat.noise_proxy_rms == 0
    assert rough.fluctuation_rms > 10
    assert rough.noise_proxy_rms > 10


def test_scale_and_adjacent_valid_pair_semantics():
    config = QualityConfig({"one": (0,)}, 1, channel_scales=(2.,))
    e = QualityExtractor(config)
    q = e.extract(np.array([[0.], [2.], [np.nan], [8.]]))
    assert q.fluctuation_rms == 1
    assert q.groups["one"].valid_pairs == 1
    assert q.groups["one"].valid_triples == 0
    assert q.noise_proxy_rms is None


@pytest.mark.parametrize("groups", [{}, {"x": ()}, {"x": (0, 0)}, {"x": (1,)}, {"x": (-1,)}])
def test_invalid_group_definitions(groups):
    with pytest.raises(ValueError):
        QualityConfig(groups, .8)


def test_invalid_observation_and_mask():
    e = extractor()
    for observed, mask in [(np.zeros((2, 5)), None), (np.zeros((2, 6)), np.ones((2, 6))),
                           (np.zeros((2, 6)), np.ones((1, 6), dtype=bool))]:
        with pytest.raises(ValueError):
            e.extract(observed, mask)


def test_quality_computed_once_and_missing_forces_final_exit():
    e = extractor()
    original = e.extract
    calls = []
    def counted(*args):
        calls.append(1)
        return original(*args)
    e.extract = counted
    model = MockStagedModel()
    engine = InferenceEngine(model, PolicyConfig(Policy.QUALITY, (0, 0)), quality_extractor=e)
    r = engine.predict_one(np.zeros((16, 6)), sample_id="missing", observed=np.full((16, 6), np.nan))
    assert r.exit_id == 3 and len(calls) == 1
    assert r.decision_trace[0]["reason"] == "overall_missing"
    assert r.quality_ms >= 0
    assert r.latency_ms >= r.quality_ms + r.router_ms + sum(v for v in r.component_ms.values() if v is not None)


def test_no_quality_fallback_and_clean_quality_early_exit():
    model = MockStagedModel()
    engine = InferenceEngine(model, PolicyConfig(Policy.QUALITY, (0, 0)), quality_extractor=extractor())
    x = np.zeros((16, 6))
    missing = engine.predict_one(x, sample_id="no-quality")
    assert missing.exit_id == 3
    assert missing.decision_trace[0]["reason"] == "quality_unavailable"
    clean = engine.predict_one(x, sample_id="clean", observed=x)
    assert clean.exit_id == 1
    assert clean.quality_features["available"]


def test_quality_gate_boundaries_entropy_and_noise():
    q = extractor().extract(np.zeros((16, 6)))
    stats = PredictionStats(0, .8, .5, .4)
    config = PolicyConfig(Policy.QUALITY, (.8, .8), max_normalized_entropy=.4)
    assert decide(config, 1, stats, q).exit_now
    assert not decide(config, 1, replace(stats, confidence=.79), q).exit_now
    assert decide(config, 1, replace(stats, normalized_entropy=.41), q).reason == "high_entropy"
    noisy = replace(q, noise_proxy_rms=2)
    assert decide(replace(config, max_noise_proxy_rms=1), 1, stats, noisy).reason == "high_noise_proxy_rms"
    assert decide(replace(config, max_noise_proxy_rms=1), 1, stats, replace(q, noise_proxy_rms=None)).reason == "noise_proxy_rms_unavailable"
    assert decide(config, 3, replace(stats, confidence=0), None).exit_now


def test_group_gate_can_reject_small_overall_missing_and_failure_flag():
    q = extractor().extract(np.zeros((16, 6)))
    hand = replace(q.groups["hand"], missing_ratio=.9, suspected_failure=True)
    q = replace(q, missing_ratio=.3, groups={**q.groups, "hand": hand})
    stats = PredictionStats(0, .9, .1, .1)
    c = PolicyConfig(Policy.QUALITY, (.5, .5), max_missing_ratio=.5, max_group_missing_ratio=.8)
    assert decide(c, 1, stats, q).reason == "group_missing"
    assert decide(replace(c, max_group_missing_ratio=1), 1, stats, q).reason == "suspected_group_failure"


@pytest.mark.parametrize("kwargs", [{"confidence_thresholds": (.5,)}, {"confidence_thresholds": (np.nan, .5)},
                                    {"max_missing_ratio": -1}, {"max_noise_proxy_rms": -1}])
def test_bad_thresholds_rejected(kwargs):
    with pytest.raises(ValueError):
        PolicyConfig(Policy.QUALITY, **kwargs)


def test_no_ground_truth_inputs_in_router_or_quality():
    assert set(inspect.signature(decide).parameters) == {"config", "exit_id", "stats", "quality"}
    assert set(inspect.signature(QualityExtractor.extract).parameters) == {"self", "observed", "valid_mask"}


def test_extreme_finite_observation_rejected_instead_of_nan_gate_bypass():
    observed = np.zeros((16, 6))
    observed[0] = 1e300
    with pytest.raises(ValueError, match="overflow"):
        extractor().extract(observed)
