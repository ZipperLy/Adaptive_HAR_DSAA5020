from copy import deepcopy
from dataclasses import replace
import json
import numpy as np
import pytest

from adaptivehar_part3.adapters import SharedComponentsAdapter
from adaptivehar_part3.budget import CostProfile
from adaptivehar_part3.calibration import calibrate, save_calibration, validate_frozen
from adaptivehar_part3.data_io import load_npz, model_inputs, digest, check_disjoint
from adaptivehar_part3.experiments import validate_plan, execute_plan, execute_model, summarize_results
from adaptivehar_part3.metrics import classification
from adaptivehar_part3.model_io import PreparedModel
from adaptivehar_part3.reporting import aggregate_seeds
from experiment_cases import fixture_plan, mock_loader, file_entry


def test_fixed_class_metrics_hand_calculation():
    result = classification(np.array([0, 0, 1]), np.array([0, 1, 1]), 3)
    assert result["accuracy"] == pytest.approx(2/3)
    assert result["macro_f1"] == pytest.approx(4/9)
    assert result["support"] == [2, 1, 0]


def test_npz_schema_hash_no_pickle_and_normalization(tmp_path):
    plan = fixture_plan(tmp_path)
    spec = plan["data"]["validation"][0]
    b = load_npz(tmp_path, spec, plan["schema"], "validation")
    assert not b.arrays["X"].flags.writeable
    stats = tmp_path/"stats.npz"; np.savez(stats, mean=np.ones(6), std=np.ones(6)*2)
    normalized = model_inputs(b, {"mode": "zscore", "fit_split":"train", "statistics": file_entry(stats), "epsilon": 1e-8}, tmp_path)
    np.testing.assert_allclose(normalized, (b.arrays["X"] - 1) / (2+1e-8), atol=1e-7)
    with pytest.raises(ValueError, match="schema"):
        load_npz(tmp_path, {**spec, "schema_sha256": "wrong"}, plan["schema"], "validation")
    with pytest.raises(ValueError, match="SHA256"):
        load_npz(tmp_path, {**spec, "file": {**spec["file"], "sha256": "wrong"}}, plan["schema"], "validation")
    b.spec["input_space"] = "already_standardized"
    with pytest.raises(ValueError, match="double"):
        model_inputs(b, {"mode": "zscore", "fit_split":"train"}, tmp_path)


def test_no_test_files_loaded_during_calibration_preflight(tmp_path):
    plan = fixture_plan(tmp_path)
    for spec in plan["data"]["test"]:
        spec["file"]["path"] = "intentionally_missing_test.npz"
    loaded = validate_plan(plan, tmp_path, fixture=True, calibration_only=True)
    assert set(loaded) == {"validation"}
    with pytest.raises(FileNotFoundError): validate_plan(plan, tmp_path, fixture=True)


def test_calibration_rejects_test_and_freeze_tampering(tmp_path):
    plan = fixture_plan(tmp_path); bundles = validate_plan(plan, tmp_path, fixture=True)
    model = mock_loader(tmp_path, plan["models"][0], plan["schema"])
    with pytest.raises(ValueError, match="validation"):
        calibrate(model, bundles["test"], plan["quality"], plan["search"], tmp_path)
    frozen, trace = calibrate(model, bundles["validation"], plan["quality"], plan["search"], tmp_path)
    validate_frozen(frozen, model, plan["schema"])
    assert all(s["online_validation_rechecked"] for s in frozen["selected"].values())
    assert {r["role"] for r in trace} == {"confidence_only", "quality_aware"}
    modified = deepcopy(frozen); modified["search"]["macro_f1_tolerance"] = 1
    with pytest.raises(ValueError, match="digest"): validate_frozen(modified, model, plan["schema"])
    assert calibrate(model, bundles["validation"], plan["quality"], plan["search"], tmp_path)[0] == frozen


def test_strict_f1_constraint_selects_cheap_correct_exit_not_wrong_e1(tmp_path):
    plan = fixture_plan(tmp_path); bundles = validate_plan(plan, tmp_path, fixture=True)["validation"]
    b = bundles[0]; b.arrays["y"] = np.ones(4, dtype=np.int64)
    spec = plan["models"][0]
    adapter = SharedComponentsAdapter((16, 6), 3, lambda x: x, lambda f: np.array([[.9,.05,.05]]),
        lambda f: f, lambda f: np.array([[.05,.9,.05]]), lambda f: np.array([[.05,.9,.05]]))
    model = PreparedModel(spec, adapter, CostProfile({"stage1":10,"head1":1,"stage2":20,"head2":2,"stage3":33}, "hand fixture"))
    search = {**plan["search"], "confidence_grid": [.5,.95], "condition_weights": {"clean":1}}
    frozen, trace = calibrate(model, [b], plan["quality"], search, tmp_path)
    assert frozen["selected"]["confidence_only"]["config"]["confidence_thresholds"] == (.95,.5)
    assert min(r["weighted_mean_macs"] for r in trace if r["eligible"]) == 33
    relaxed, _ = calibrate(model, [b], plan["quality"], {**search,"macro_f1_tolerance":.34}, tmp_path)
    assert relaxed["selected"]["confidence_only"]["config"]["confidence_thresholds"][0] == .5
    fallback,_=calibrate(model,[b],plan["quality"],{**search,"confidence_grid":[.5]},tmp_path)
    assert fallback["selected"]["confidence_only"]["config"]["policy"] == "full"
    assert fallback["selected"]["confidence_only"]["reason"] == "no_feasible_candidate_fallback_full"


def calibrated_plan(tmp_path, seeds=(1,)):
    plan = fixture_plan(tmp_path, seeds); bundles = validate_plan(plan, tmp_path, fixture=True)
    for spec in plan["models"]:
        model = mock_loader(tmp_path, spec, plan["schema"])
        frozen, trace = calibrate(model, bundles["validation"], plan["quality"], plan["search"], tmp_path)
        path = tmp_path/(spec["id"]+"_calibration")
        save_calibration(path, frozen, trace); spec["frozen_policy"] = file_entry(path/"frozen_policy.json")
    return plan, bundles


def test_nine_cells_multiple_seeds_same_samples_and_anomaly_instances(tmp_path):
    plan, bundles = calibrated_plan(tmp_path, (1, 2))
    output = tmp_path/"fixture_run"
    summaries = execute_plan(plan, tmp_path, output, mock_loader, fixture=True)
    assert len(summaries) == 2*3*3*2*2  # seeds, variants, roles, conditions, repeats
    import csv
    with (output/"samples.csv").open(encoding="utf-8-sig") as f: rows = list(csv.DictReader(f))
    assert len(rows) == 2*3*3*2*2*4
    groups = {}
    for r in rows:
        key = (r["model_id"],r["condition_id"],r["repeat_id"],r["source_sample_id"])
        groups.setdefault(key,[]).append(r)
    assert all(len(v)==3 and len({r["corruption_instance"] for r in v})==1 and len({r["data_fingerprint"] for r in v})==1 for v in groups.values())
    assert json.loads((output/"run_manifest.json").read_text(encoding="utf-8"))["purpose"] == "synthetic_fixture"
    assert all(r["purpose"] == "synthetic_fixture" for r in summaries)
    aggregate = aggregate_seeds(summaries)
    assert all(a["training_seeds"] == 2 for a in aggregate)
    with pytest.raises(FileExistsError): execute_plan(plan,tmp_path,output,mock_loader,fixture=True)


def test_real_mode_rejects_fixture_and_missing_cells(tmp_path):
    plan = fixture_plan(tmp_path)
    with pytest.raises(ValueError, match="Purpose"): validate_plan(plan,tmp_path)
    plan["models"].pop()
    with pytest.raises(ValueError, match="Each seed"): validate_plan(plan,tmp_path,fixture=True)


def test_observer_and_frozen_validation_leakage_guards(tmp_path):
    plan,bundles = calibrated_plan(tmp_path)
    spec=plan["models"][0]; model=mock_loader(tmp_path,spec,plan["schema"])
    from adaptivehar_part3.data_io import read_json
    frozen=read_json(spec["frozen_policy"]["path"])
    with pytest.raises(ValueError, match="observer"):
        execute_model(replace(model,observer_enabled=True),frozen,bundles["validation"],bundles["test"],plan["measurement"],tmp_path)
    bundles["test"][0].arrays["source_sample_id"] = bundles["validation"][0].arrays["source_sample_id"]
    with pytest.raises(ValueError, match="overlaps"):
        execute_model(model,frozen,bundles["validation"],bundles["test"],plan["measurement"],tmp_path)


@pytest.mark.parametrize("field,value", [("group_dropout",None),("architecture","different")])
def test_unknown_or_confounded_group_dropout_is_not_assumed(tmp_path,field,value):
    plan=fixture_plan(tmp_path)
    plan["models"][0]["controlled_training_settings"][field]=value
    with pytest.raises(ValueError): validate_plan(plan,tmp_path,fixture=True)


def test_missing_files_produce_no_completed_output(tmp_path):
    plan=fixture_plan(tmp_path)
    plan["models"][0]["checkpoint"]["path"]="missing.keras"
    target=tmp_path/"must_not_exist"
    with pytest.raises(FileNotFoundError): execute_plan(plan,tmp_path,target,mock_loader,fixture=True)
    assert not target.exists()


@pytest.mark.parametrize("case", ["duplicate", "nan_model", "object_array", "wrong_label", "repaired_without_mask"])
def test_npz_invalid_deliveries_are_rejected(tmp_path,case):
    plan=fixture_plan(tmp_path);spec=plan["data"]["validation"][0]
    with np.load(spec["file"]["path"],allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
    if case=="duplicate": arrays["sample_id"][1]=arrays["sample_id"][0]
    if case=="nan_model": arrays["X"][0,0,0]=np.nan
    if case=="object_array": arrays["sample_id"]=np.array([{}]*4,dtype=object)
    if case=="wrong_label": arrays["y"][0]=99
    if case=="repaired_without_mask":
        spec["quality_observation"]="processed_with_original_mask"; arrays.pop("valid_mask")
    path=tmp_path/(case+".npz");np.savez(path,**arrays);spec["file"]=file_entry(path)
    with pytest.raises(ValueError):load_npz(tmp_path,spec,plan["schema"],"validation")


def test_prewarm_all_heads_and_measurements_exclude_warmup_records(tmp_path):
    plan,bundles=calibrated_plan(tmp_path)
    spec=plan["models"][0];model=mock_loader(tmp_path,spec,plan["schema"])
    from adaptivehar_part3.data_io import read_json
    frozen=read_json(spec["frozen_policy"]["path"])
    rows=execute_model(model,frozen,bundles["validation"],bundles["test"],plan["measurement"],tmp_path)
    assert len(rows)==2*2*4*3
    measured_h1=sum(1 in r["executed_heads"] for r in rows)
    assert model.adapter.calls["head1"]>measured_h1
    assert all(r["sample_id"]!="warmup" for r in rows)


def test_model_identity_change_and_empty_tolerance_guards(tmp_path):
    plan=fixture_plan(tmp_path);b=validate_plan(plan,tmp_path,fixture=True)["validation"]
    model=mock_loader(tmp_path,plan["models"][0],plan["schema"])
    frozen,_=calibrate(model,b,plan["quality"],plan["search"],tmp_path)
    other=replace(model,spec={**model.spec,"normalization":{"mode":"identity","input_space":"different"}})
    with pytest.raises(ValueError,match="model/schema"):validate_frozen(frozen,other,plan["schema"])
    with pytest.raises(ValueError,match="tolerance"):
        calibrate(model,b,plan["quality"],{**plan["search"],"macro_f1_tolerance":None},tmp_path)
