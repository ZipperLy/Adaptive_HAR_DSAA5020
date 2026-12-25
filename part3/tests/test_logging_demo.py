from dataclasses import replace
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from adaptivehar_part3.budget import CostProfile
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.logging import summarize, write_functional_run
from adaptivehar_part3.mock import MockStagedModel
from adaptivehar_part3.policies import Policy, PolicyConfig


def record():
    model = MockStagedModel()
    return InferenceEngine(model, PolicyConfig(Policy.CONFIDENCE, (0, 0)),
                           cost_profile=model.cost_profile()).predict_one(np.zeros((16, 6)), sample_id="test")


def test_log_complete_json_csv_and_no_overwrite(tmp_path):
    r = record()
    target = tmp_path / "run"
    write_functional_run(target, [r], metadata={"seed": 1, "purpose": "cannot_override_marker"})
    result = json.loads((target / "functional_records.json").read_text(encoding="utf-8"))
    assert result["metadata"]["purpose"] == "synthetic_functional_test_only"
    assert result["metadata"]["is_pamap2_experiment"] is False
    row = result["records"][0]
    assert set(row) >= {"sample_id", "policy", "exit_id", "executed_stages", "prediction", "confidence",
                        "quality_features", "latency_ms", "estimated_macs", "router_ms", "quality_ms"}
    assert row["component_ms"]["stage2"] is None
    import csv
    with (target / "functional_samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        csvrow = next(csv.DictReader(stream))
    assert json.loads(csvrow["executed_stages"]) == [1]
    assert json.loads(csvrow["quality_features"])["prediction_confidence"] == r.confidence
    original = (target / "functional_records.json").read_bytes()
    with pytest.raises(FileExistsError):
        write_functional_run(target, [r], metadata={})
    assert (target / "functional_records.json").read_bytes() == original


def test_summary_p95_exit_distribution_and_unknown_cost():
    r = record()
    rows = [replace(r, latency_ms=value, sample_id=str(i), exit_id=i + 1)
            for i, value in enumerate([1., 2., 9.])]
    result = summarize(rows)[0]
    assert result["mean_latency_ms"] == 4
    assert result["p95_latency_ms"] == pytest.approx(8.3)
    assert result["exit_distribution"] == {"1": 1 / 3, "2": 1 / 3, "3": 1 / 3}
    assert summarize([replace(r, estimated_macs=None)])[0]["mean_estimated_macs"] is None
    with pytest.raises(ValueError):
        summarize([])


def test_duplicate_sample_policy_rejected(tmp_path):
    r = record()
    with pytest.raises(ValueError):
        write_functional_run(tmp_path / "dup", [r, r], metadata={})
    assert not (tmp_path / "dup").exists()


def test_different_threshold_configs_have_separate_summaries():
    r = record()
    different = replace(r, sample_id="other", policy_config={**r.policy_config, "confidence_thresholds": (1, 0)})
    summaries = summarize([r, different])
    assert len(summaries) == 2
    assert all(s["samples"] == 1 for s in summaries)
    assert len({s["policy_config_sha256"] for s in summaries}) == 2


def test_reproducible_demo_except_measured_latency(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("functional_demo", root / "scripts" / "demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((root / "configs" / "functional_demo.json").read_text(encoding="utf-8"))
    first = module.run_demo(config, tmp_path / "first")
    second = module.run_demo(config, tmp_path / "second")
    assert len(first) == 13
    assert {r.exit_id for r in first} == {1, 2, 3}
    assert {r.policy for r in first} == {p.value for p in Policy}
    for left, right in zip(first, second):
        a, b = left.to_dict(), right.to_dict()
        for key in ["latency_ms", "quality_ms", "router_ms", "component_ms"]:
            a.pop(key)
            b.pop(key)
        assert a == b
    adaptive = {r.sample_id: r.exit_id for r in first if r.policy == Policy.QUALITY.value}
    assert adaptive == {"functional-clean": 1, "functional-missing": 3,
                        "functional-noisy": 3, "functional-all-missing": 3}


@pytest.mark.parametrize("macs", [{"bad": 1}, {"stage1": -1}, {"stage1": 1.5}])
def test_invalid_cost_profile(macs):
    with pytest.raises(ValueError):
        CostProfile(macs, "test")
