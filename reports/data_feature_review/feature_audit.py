"""Feature diagnostics for AdaptiveHAR. No model fitting or locked-test access.
From the project root run python -B -m reports.data_feature_review.feature_audit.
"""
from pathlib import Path
import json
import numpy as np
from src.data.data_api import extract_basic_features, compute_quality_stats

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "data" / "processed" / "v1_official"
SITES = ("wrist", "chest", "ankle")


def motion_features(x, raw):
    """Three blocks for complete, interpolated v1 windows. raw uses physical units."""
    if x.shape != raw.shape or x.ndim != 3 or x.shape[1:] != (18, 128):
        raise ValueError("Expected aligned N x 18 x 128 inputs")
    m = np.linalg.norm(raw.astype(np.float64).reshape(-1, 6, 3, 128), axis=2)
    mean = m.mean(-1, keepdims=True)
    summary = [mean[..., 0], m.std(-1), m.min(-1), m.max(-1), (m*m).mean(-1)]
    # Centre and taper each magnitude. Exclude DC. No zero-padding.
    signal = (m - mean) * np.hanning(128)
    power = abs(np.fft.rfft(signal, axis=-1)[..., 1:])**2
    hz = np.fft.rfftfreq(128, d=1/50)[1:]
    total = power.sum(-1, keepdims=True)
    p = power / np.maximum(total, 1e-12)
    spec = [np.where(total[..., 0] > 1e-12, hz[p.argmax(-1)], 0.0),
            (p * hz).sum(-1), p[..., hz < 3].sum(-1),
            p[..., (hz >= 3) & (hz < 8)].sum(-1), p[..., hz >= 8].sum(-1)]
    return {"axis90": extract_basic_features(x),
            "mag30": np.concatenate(summary, axis=1).astype("float32"),
            "freq30": np.concatenate(spec, axis=1).astype("float32")}


def noise_features(x):
    """Return global, per-site and maximum scores on normalized X. Use the mask to
    distinguish dropouts from quiet sensors before interpreting these scores."""
    if x.ndim != 3 or x.shape[1:] != (18, 128):
        raise ValueError("Expected N x 18 x 128 input")
    scores = np.median(abs(np.diff(x, n=2, axis=-1)), axis=-1)
    q = {"q25_all": np.quantile(scores, .25, axis=1)}
    for i, site in enumerate(SITES):
        q["q25_"+site] = np.quantile(scores[:, 6*i:6*i+6], .25, axis=1)
    q["q25_max"] = np.maximum.reduce([q["q25_"+s] for s in SITES])
    return q


def load(name, lower=0):
    if not name.startswith(("val_", "train_")):
        raise ValueError(name)
    with np.load(DATA / f"{name}.npz") as a:
        idx = a["subject_id"] >= lower
        assert set(a["subject_id"]).isdisjoint({102, 108})
        return {k: a[k][idx] for k in a.files}


def grouped_fraction(mask):
    m = mask.reshape(-1, 3, 6, 128)
    return 6 * m.all(axis=2).sum() / max(m.sum(), 1)


def quality(data):
    q = noise_features(data["X"])
    q["hf_rms"] = compute_quality_stats(data["X"], data["missing_mask"])["hf_noise_rms"]
    return q


def auc(negative, positive):
    from scipy.stats import rankdata
    n, m = len(negative), len(positive)
    ranks = rankdata(np.r_[negative, positive])[n:]
    return (ranks.sum() - m*(m+1)/2) / (n*m)


def quality_audit(train, val):
    import pandas as pd
    clean = quality(val)
    y = val["y"]
    rows = []
    for case in ("gaussian_noise_mild", "gaussian_noise_mid", "gaussian_noise_severe",
                 "wrist_only_mid", "chest_only_mid", "ankle_only_mid"):
        if case.startswith("gaussian"):
            data = load("val_" + case)
            assert np.array_equal(data["y"], y)
            assert np.array_equal(data["missing_mask"], val["missing_mask"])
        else:
            data = dict(val, X=val["X"].copy())
            site = SITES.index(case.split("_")[0])
            # Identical additive perturbation across three separate site experiments.
            noise = np.random.default_rng(42).normal(0, .50, (len(y), 6, 128))
            data["X"][:, 6*site:6*site+6] += noise
        perturbed = quality(data)
        for key, q in train.items():
            v, noisy = clean[key], perturbed[key]
            cutoff = np.quantile(q, .95)  # descriptive reference, not a deployed policy
            rows.append(dict(case=case, feature=key, auc=auc(v, noisy),
                             macro_auc=np.mean([auc(v[y == i], noisy[y == i]) for i in range(12)]),
                             train_p95=cutoff, clean_above=(v > cutoff).mean(),
                             running_above=(v[y == 4] > cutoff).mean(),
                             rope_above=(v[y == 11] > cutoff).mean(),
                             corrupted_above=(noisy > cutoff).mean()))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "noise_features.csv", index=False)
    print(table.pivot(index="case", columns="feature", values="auc").round(4).to_string())
    print(table[table.case == "gaussian_noise_mild"].round(5).to_string(index=False))


def blocks(data):
    chunks = [motion_features(data["X"][start:start+512], data["X_raw"][start:start+512])
              for start in range(0, len(data["y"]), 512)]
    result = {k: np.concatenate([b[k] for b in chunks]).astype(float) for k in chunks[0]}
    assert all(np.isfinite(values).all() for values in result.values())
    return result


def separation(x, y, a, b):
    u, v = x[y == a], x[y == b]
    return np.linalg.norm(u.mean(0) - v.mean(0)) / np.sqrt((u.var(0) + v.var(0)).sum())


def motion_audit(real, val):
    import pandas as pd
    from scipy.stats import wasserstein_distance
    from scipy.spatial.transform import Rotation
    scaler = json.loads((DATA / "meta.json").read_text())["scaler"]
    series = val["X_raw"].reshape(-1, 6, 3, 128)
    r = Rotation.from_euler("z", 15, degrees=True).as_matrix()
    rotated = (r @ series).reshape(val["X_raw"].shape).astype(np.float32)
    norm = ((rotated - np.array(scaler["mean"])[None, :, None]) /
            np.array(scaler["std"])[None, :, None]).astype(np.float32)
    rotation = motion_features(norm, rotated)
    base, valid = blocks(real), blocks(val)
    rows = {}
    for key, values in base.items():
        scale = values.std(0)
        assert (scale > 1e-8).all()
        z = valid[key] / scale
        rows[key] = dict(feature=key, dim=len(scale),
                         rot15_rms=np.sqrt(np.mean(((rotation[key]-valid[key])/scale)**2)),
                         sit_stand=separation(z, val["y"], 1, 2),
                         walk_run=separation(z, val["y"], 3, 4))
    for source, name, cutoff in (("real", None, 0), ("physics", "train_physics_30subj", 200),
                                 ("diffusion", "train_diffusion_aug", 300)):
        if name is None:
            feat, labels = base, real["y"]
        else:
            d = load(name, cutoff)
            feat, labels = blocks(d), d["y"]
            del d
        for key, x in feat.items():
            scale = base[key].std(0)
            distances = []
            for i in range(12):
                a = x[labels == i] / scale
                b = valid[key][val["y"] == i] / scale
                distances.extend(wasserstein_distance(u, v) for u, v in zip(a.T, b.T))
            rows[key]["w1_" + source + "_val"] = np.mean(distances)
    table = pd.DataFrame(rows.values())
    table.to_csv(OUT / "motion_features.csv", index=False)
    print(table.round(6).to_string(index=False))


def main():
    import pandas as pd
    real, val = load("train_baseline_6subj"), load("val_clean")
    assert set(val["subject_id"]) == {101}
    mask_rows = []
    for name in ("train_baseline_6subj", "val_clean", "val_missing_burst_mild",
                 "val_missing_burst_mid", "val_missing_burst_severe"):
        with np.load(DATA / f"{name}.npz") as a:
            m = a["missing_mask"]
        mask_rows.append(dict(split=name, missing_rate=m.mean(),
                              grouped_fraction=grouped_fraction(m)))
    table = pd.DataFrame(mask_rows)
    table.to_csv(OUT / "missing_structure.csv", index=False)
    print(table.round(6).to_string(index=False))
    quality_audit(quality(real), val)
    motion_audit(real, val)


if __name__ == "__main__":
    main()
