"""Temporary NPZ/.keras fixtures only; no research runs or persisted results."""
import json
from pathlib import Path
import sys
import subprocess

import keras
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tests"))
from experiment_cases import fixture_plan, file_entry
from support import build_original_function
from adaptivehar_part3.calibration import calibrate, save_calibration
from adaptivehar_part3.data_io import read_json
from adaptivehar_part3.experiments import execute_plan, validate_plan
from adaptivehar_part3.model_io import load_keras
from adaptivehar_part3.reporting import plot_run, aggregate_seeds


def small_factory():
    build, _ = build_original_function()
    return build(input_shape=(16,6), num_classes=3, filters=[4,8,12], kernel_sizes=[3,3,3],
                 exit_hidden_dims=[4,8], attention_type="none")


def delivery(tmp_path):
    plan = fixture_plan(tmp_path)
    keras.utils.set_random_seed(19)
    model = small_factory(); model.eval()
    checkpoint = tmp_path/"random_functional_fixture.keras"
    model.save(checkpoint)
    for spec in plan["models"]:
        spec.update({"checkpoint":file_entry(checkpoint), "backend":"torch", "format":"keras",
            "runtime_versions":{"keras":keras.__version__,"torch":torch.__version__},
            "cost_profile":{"macs":{"stage1":2304,"head1":28,"stage2":1312,"head2":88,"stage3":1620},
                "source":"analytic_small_random_functional_fixture_only", "excluded_operations":"BN/pool/bias/ReLU/add/softmax/control"}})
    return plan, model


def test_keras_delivery_roundtrip_and_weight_only_loading(tmp_path, evidence):
    plan, original = delivery(tmp_path)
    spec = plan["models"][0]
    prepared = load_keras(tmp_path,spec,plan["schema"])
    x=np.random.default_rng(4).normal(size=(1,16,6)).astype(np.float32)
    with torch.inference_mode():
        f1=prepared.adapter.stage1(x); f2=prepared.adapter.stage2(f1)
        outputs=[prepared.adapter.head1(f1),prepared.adapter.head2(f2),prepared.adapter.stage3(f2)]
        for expected,got in zip(original(x,training=False),outputs):
            np.testing.assert_allclose(keras.ops.convert_to_numpy(expected),keras.ops.convert_to_numpy(got),atol=1e-6,rtol=1e-5)
    weights=tmp_path/"fixture.weights.h5"; original.save_weights(weights)
    weight_spec={**spec,"format":"weights","checkpoint":file_entry(weights),
                 "model_factory":"test_delivery_pipeline:small_factory","architecture_config":{}}
    loaded=load_keras(tmp_path,weight_spec,plan["schema"])
    with torch.inference_mode():
        f1=loaded.adapter.stage1(x);f2=loaded.adapter.stage2(f1)
        np.testing.assert_allclose(loaded.adapter.to_numpy(loaded.adapter.stage3(f2)),keras.ops.convert_to_numpy(original(x,training=False)[2]),atol=1e-6)
    evidence["delivery_roundtrip"]=".keras and weights-only fixtures passed; no Part 2 checkpoint tested"


def test_npz_calibrate_nine_cells_and_plot_only_temp_fixture(tmp_path,evidence,monkeypatch):
    plan,_=delivery(tmp_path); bundles=validate_plan(plan,tmp_path,fixture=True)
    for spec in plan["models"]:
        prepared=load_keras(tmp_path,spec,plan["schema"])
        frozen,trace=calibrate(prepared,bundles["validation"],plan["quality"],plan["search"],tmp_path)
        directory=tmp_path/(spec["id"]+"_calibration");save_calibration(directory,frozen,trace)
        spec["frozen_policy"]=file_entry(directory/"frozen_policy.json")
    output=tmp_path/"synthetic_fixture_pipeline"
    summaries=execute_plan(plan,tmp_path,output,load_keras,fixture=True)
    assert len(summaries)==36
    assert len({(r["variant"],r["strategy_role"]) for r in summaries})==9
    monkeypatch.setenv("MPLCONFIGDIR",str(tmp_path/"mplconfig"))
    figures=plot_run(output,tmp_path/"synthetic_figures")
    assert len(list(figures.glob("*.png")))==3
    assert all(p.stat().st_size>1000 for p in figures.glob("*.png"))
    assert all(s["purpose"]=="synthetic_fixture" for s in summaries)
    with pytest.raises(FileExistsError):plot_run(output,figures)
    evidence["delivery_pipeline"]={"purpose":"synthetic_fixture_only","core_cells":9,
        "summary_rows":len(summaries),"pngs_validated":3,"results_location":"temporary_pytest_directory_not_research_output"}


def test_runtime_dependency_mismatch_is_explicit(tmp_path):
    plan,_=delivery(tmp_path);spec=plan["models"][0]
    spec["runtime_versions"]["keras"]="0.0.invalid"
    with pytest.raises(ValueError,match="runtime version"):
        load_keras(tmp_path,spec,plan["schema"])


def test_command_line_validation_only_calibration_then_fixture_execution(tmp_path,evidence):
    plan,_=delivery(tmp_path)
    root=Path(__file__).resolve().parents[1]
    script=root/"scripts/experiment.py"
    validation_plan=json.loads(json.dumps(plan))
    for spec in validation_plan["data"]["test"]:spec["file"]["path"]="TEST_FILES_MUST_NOT_BE_READ.npz"
    path=tmp_path/"validation_only_plan.json";path.write_text(json.dumps(validation_plan),encoding="utf-8")
    def cli(*args):
        result=subprocess.run([sys.executable,str(script),*map(str,args)],capture_output=True,text=True)
        assert result.returncode==0,result.stdout+result.stderr
    output=tmp_path/"cli_fixture_calibration"
    cli("calibrate","--fixture","--plan",path,"--output",output)
    index=read_json(output/"calibration_index.json")
    for spec in plan["models"]:spec["frozen_policy"]=index[spec["id"]]
    ready=tmp_path/"ready_fixture_plan.json";ready.write_text(json.dumps(plan),encoding="utf-8")
    cli("check","--fixture","--plan",ready)
    run=tmp_path/"cli_fixture_run";cli("run","--fixture","--plan",ready,"--output",run)
    cli("plot","--run",run,"--output",tmp_path/"cli_fixture_plots")
    assert read_json(run/"run_manifest.json")["purpose"]=="synthetic_fixture"
    evidence["cli_fixture"]="check/calibrate/run/plot passed in subprocesses; calibration ignored nonexistent test files"
