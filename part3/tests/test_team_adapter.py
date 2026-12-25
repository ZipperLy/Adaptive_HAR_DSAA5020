import json
import numpy as np
import pytest
from adaptivehar_part3.team_data import TeamV1Adapter, export_bundle, file_sha256
from adaptivehar_part3.data_io import load_npz
from adaptivehar_part3.quality import QualityConfig, QualityExtractor


def fixture(tmp_path):
    meta={"window_size":128,"num_channels":18,"channel_names":[f"c{i}" for i in range(18)],
          "label_names":{str(i):f"activity{i}" for i in range(12)},"scaler":{"mean":[0]*18,"std":[1]*18}}
    (tmp_path/"meta.json").write_text(json.dumps(meta),encoding="utf-8")
    x=np.random.default_rng(3).normal(size=(3,18,128)).astype(np.float32);mask=np.zeros_like(x,dtype=bool);mask[0,:6]=True
    path=tmp_path/"val_clean.npz";np.savez(path,X=x,y=np.array([0,1,2],dtype=np.int64),subject_id=np.array([101]*3,dtype=np.int64),missing_mask=mask)
    sha=file_sha256(path)
    inventory={"meta_sha256":file_sha256(tmp_path/"meta.json"),"files":{"val_clean.npz":{"samples":3,"sha256":sha,
      "split":"validation","source_anchor_sha256":sha,"pairing_verified":True,"condition_id":"clean","condition":"clean","severity":0}}}
    return TeamV1Adapter(tmp_path,inventory),x,mask


def test_layout_and_default_router_mask_is_unavailable(tmp_path):
    adapter,x,mask=fixture(tmp_path);view=adapter.load("val_clean.npz")
    np.testing.assert_array_equal(view.bundle.arrays["X"],x.transpose(0,2,1))
    np.testing.assert_array_equal(view.audit_missing_mask,mask.transpose(0,2,1))
    assert "valid_mask" not in view.bundle.arrays and "X_observed" not in view.bundle.arrays
    assert view.bundle.spec["quality_observation"]=="unavailable"
    assert not view.bundle.arrays["X"].flags.writeable


def test_packaged_truth_cannot_be_silently_promoted_to_online_mask(tmp_path):
    adapter,_,_=fixture(tmp_path);view=adapter.load("val_clean.npz")
    with pytest.raises(ValueError,match="deployment"):
        view.with_online_mask(~view.audit_missing_mask,{"origin":"simulator_injection_truth"})
    q=view.observable_signal_quality(0,QualityExtractor(QualityConfig({"all":tuple(range(18))},.8)))
    assert q["missing_ratio"] is None and q["suspected_failure"] is None
    assert q["noise_proxy_rms"]>=0


def test_explicit_aligned_telemetry_is_inverted_by_caller_and_retained(tmp_path):
    adapter,_,_=fixture(tmp_path);view=adapter.load("val_clean.npz")
    valid=np.ones_like(view.audit_missing_mask);valid[0,:10]=False
    provenance={"origin":"deployment_telemetry","availability_evidence":"synthetic_unit_test_only",
                "source_file_sha256":view.bundle.spec["file"]["sha256"]}
    bundle=view.with_online_mask(valid,provenance)
    np.testing.assert_array_equal(bundle.arrays["valid_mask"],valid)
    assert bundle.spec["online_mask_provenance"]==provenance


def test_export_to_core_interface_no_overwrite_and_source_unchanged(tmp_path):
    adapter,_,_=fixture(tmp_path);view=adapter.load("val_clean.npz");before=file_sha256(view.source_file)
    target=tmp_path/"derived"/"val.npz";spec=export_bundle(view.bundle,target)
    loaded=load_npz(tmp_path,spec,adapter.schema,"validation")
    np.testing.assert_array_equal(loaded.arrays["source_sample_id"],view.bundle.arrays["source_sample_id"])
    assert file_sha256(view.source_file)==before
    with pytest.raises(FileExistsError):export_bundle(view.bundle,target)


def test_unaccepted_path_and_changed_source_rejected(tmp_path):
    adapter,_,_=fixture(tmp_path)
    with pytest.raises(ValueError):adapter.load("../val_clean.npz")
    with (tmp_path/"val_clean.npz").open("ab") as f:f.write(b"changed")
    with pytest.raises(ValueError,match="changed"):adapter.load("val_clean.npz")
