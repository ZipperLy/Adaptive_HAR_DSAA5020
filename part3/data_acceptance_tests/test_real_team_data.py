"""Actual validation data only. Test-set inspection is confined to acceptance script."""
import csv
import numpy as np
import pytest
from adaptivehar_part3.data_io import model_inputs
from adaptivehar_part3.quality import QualityConfig,QualityExtractor
from adaptivehar_part3.team_data import file_sha256


def test_real_validation_layout_dtype_identity_normalization(delivery):
    repo,adapter=delivery;view=adapter.load("val_clean.npz")
    with np.load(view.source_file,allow_pickle=False) as z:
        np.testing.assert_array_equal(view.bundle.arrays["X"],z["X"].transpose(0,2,1))
        np.testing.assert_array_equal(view.audit_missing_mask,z["missing_mask"].transpose(0,2,1))
    assert view.bundle.arrays["X"].shape==(1932,128,18)
    assert view.bundle.arrays["X"].dtype==np.float32
    assert set(view.bundle.arrays["subject_id"])=={"101"}
    x=model_inputs(view.bundle,adapter.normalization,repo)
    np.testing.assert_array_equal(x,view.bundle.arrays["X"])
    with pytest.raises(ValueError,match="double"):
        model_inputs(view.bundle,{"mode":"zscore","fit_split":"train"},repo)


def test_all_ten_validation_cases_have_identical_source_rows(delivery):
    _,adapter=delivery;clean=adapter.load("val_clean.npz")
    for name,entry in adapter.inventory["files"].items():
        if entry["split"]!="validation":continue
        other=adapter.load(name)
        for key in ("source_sample_id","subject_id","y","session_id"):
            np.testing.assert_array_equal(other.bundle.arrays[key],clean.bundle.arrays[key])
        assert "valid_mask" not in other.bundle.arrays and "X_observed" not in other.bundle.arrays
        assert other.bundle.spec["quality_observation"]=="unavailable"


def test_actual_injected_flags_are_true_at_failed_standardized_zeros(delivery):
    _,adapter=delivery;clean=adapter.load("val_clean.npz");failed=adapter.load("val_sensor_failure_severe.npz")
    added=failed.audit_missing_mask & ~clean.audit_missing_mask
    assert added.any()
    assert (failed.bundle.arrays["X"][added]==0).all()
    assert (~failed.audit_missing_mask)[added].sum()==0
    with pytest.raises(ValueError,match="deployment"):
        failed.with_online_mask(~failed.audit_missing_mask,{"origin":"corruption_generator"})


def test_real_signal_quality_without_oracle_missingness(delivery):
    _,adapter=delivery;view=adapter.load("val_gaussian_noise_mid.npz")
    extractor=QualityExtractor(QualityConfig({"wrist":tuple(range(6)),"chest":tuple(range(6,12)),"ankle":tuple(range(12,18))},.8))
    for index in (0,100,500):
        q=view.observable_signal_quality(index,extractor)
        assert q["missing_ratio"] is None and q["suspected_failure"] is None and not q["mask_available"]
        assert np.isfinite(q["noise_proxy_rms"]) and np.isfinite(q["fluctuation_rms"])
    assert file_sha256(view.source_file)==view.bundle.spec["file"]["sha256"]


def test_native_validation_mask_matches_pre_imputation_raw_nan_and_index(delivery):
    repo,adapter=delivery;clean=adapter.load("val_clean.npz")
    # Independent source check: raw timestamp/activity/channel columns only;
    # no preprocessing module import, imputation, model, or parameter search.
    raw_path=next((repo/"Experiment").rglob("subject101.dat"))
    columns=[0,1,4,5,6,10,11,12,21,22,23,27,28,29,38,39,40,44,45,46]
    raw=np.loadtxt(raw_path,usecols=columns)
    t,activity=raw[:,0],raw[:,1].astype(int)
    dt=np.diff(t);cuts=np.flatnonzero((activity[1:]!=activity[:-1])|~np.isfinite(dt)|(dt>.05)|(dt<0))+1
    starts=np.r_[0,cuts];ends=np.r_[cuts,len(t)]
    allowed=adapter.meta["protocol_activities"];segments=[]
    for start,end in zip(starts,ends):
        if activity[start] in allowed:
            values=raw[start:end:2,2:]
            segments.append((activity[start],~np.isfinite(values),values))
    masks=[];rows=[];observations=[]
    for segment,(activity_id,mask,values) in enumerate(segments):
        for start in range(0,len(mask)-127,64):
            masks.append(mask[start:start+128]);observations.append(values[start:start+128])
            rows.append((101,segment,start,allowed.index(activity_id)))
    expected=np.stack(masks)
    np.testing.assert_array_equal(expected,clean.audit_missing_mask)
    raw_windows=np.stack(observations).astype(np.float32)
    with np.load(clean.source_file,allow_pickle=False) as z:
        physical=z["X_raw"].transpose(0,2,1)
    np.testing.assert_array_equal(raw_windows[~expected],physical[~expected])
    with (repo/"exports/AdaptiveHAR_Features_v2_dev/val_index.csv").open(encoding="utf-8-sig") as f:
        stored=[tuple(int(r[k]) for k in ("subject","segment","start_50hz","label")) for r in csv.DictReader(f)]
    assert rows==stored and len(rows)==1932
