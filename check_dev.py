"""Verify development inputs. Requires NumPy. Does not open test or evaluation-only files."""
from pathlib import Path
import numpy as np
from src.data.data_api import load_split, extract_basic_features, compute_quality_stats
from exports.AdaptiveHAR_Features_v2_dev.load_features import load, SCHEMA

ROOT = Path(__file__).resolve().parent
V1 = ROOT / "data" / "processed" / "v1_official"

def main():
    tr = load_split(V1 / "train_baseline_6subj.npz")
    val = load_split(V1 / "val_clean.npz")
    assert tr["X"].shape == (9027,18,128) and val["X"].shape == (1932,18,128)
    assert set(tr["subject_id"]) == {103,104,105,106,107,109}
    assert set(val["subject_id"]) == {101}
    assert set(val["y"]) == set(tr["y"]) == set(range(12))
    print("v1 train and validation", tr["X"].shape, val["X"].shape)

    axis = extract_basic_features(val["X"])
    metrics = compute_quality_stats(val["X"], val["missing_mask"])
    features, y, ids = load("val_clean", "axis90")
    np.testing.assert_allclose(axis, features, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(y, val["y"])
    np.testing.assert_array_equal(ids, val["subject_id"])
    inputs, _, _ = load("train_clean", "axis_hybrid129")
    signal, labels, _ = load("stream_motion", "X")
    quality, _, _ = load("stream_motion", "quality")
    assert inputs.shape == (9027,129) and signal.shape == val["X"].shape
    assert quality.shape == (1932,len(SCHEMA["quality_order"]))
    assert set(metrics) <= set(SCHEMA["quality_order"])
    np.testing.assert_array_equal(labels, val["y"])
    print("v2 features, motion-matched signals and quality",inputs.shape,signal.shape,quality.shape)
    print("Quality order",SCHEMA["quality_order"])
    print("Development checks passed.")

if __name__ == "__main__":
    main()
