"""Train-only mask replay and paired feature perturbations, v1. No test access.
Run from the project root: python -B -m reports.data_feature_review.paired_study
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from src.data.common import load_config, load_meta, load_subject_segments, scale_windows
from .feature_audit import motion_features, separation, load, SITES, grouped_fraction

OUT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
LENGTH = 128


def paired_blocks(x_raw, mean, std):
    """Prototype for 50 Hz, NCT, physical units, interpolated and nonfailed IMUs."""
    x = scale_windows(x_raw, mean, std)
    f = motion_features(x, x_raw)
    triads = x_raw.astype("float64").reshape(-1, 6, 3, LENGTH)
    mag = np.linalg.norm(triads, axis=2)
    lo, q1, med, q3, hi = np.quantile(mag, [.1, .25, .5, .75, .9], axis=-1)
    mad = np.median(abs(mag - med[..., None]), axis=-1)
    f["robust30"] = np.concatenate([lo, med, hi, q3-q1, mad], axis=1)
    # A direction proxy for posture. During vigorous motion this includes dynamics.
    acc = np.median(triads[:, ::2], axis=-1)
    unit = acc / np.maximum(np.linalg.norm(acc, axis=-1, keepdims=True), 1e-8)
    f["mag39"] = np.concatenate([f["mag30"], unit.reshape(-1, 9)], axis=1)
    f["hybrid39"] = np.concatenate([f["robust30"], unit.reshape(-1, 9)], axis=1)
    return {k: v.astype("float64") for k, v in f.items()}


def event_summary(rows):
    out = []
    for name, masklist in rows.items():
        durations, intervals = [], []
        n = 0
        for m in masklist:
            n += len(m)
            edges = np.diff(np.r_[0, m, 0].astype(np.int8))
            s, e = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            durations.extend(e-s)
            intervals.extend(s[1:] - e[:-1])
        d = np.asarray(durations)
        out.append(dict(site=name, slots=n, events=len(d), missing=d.sum()/n,
                        one_sample=(d == 1).mean(), p50=np.percentile(d, 50),
                        p95=np.percentile(d, 95), p99=np.percentile(d, 99), longest=d.max(),
                        gap_p50=np.median(intervals)))
    return pd.DataFrame(out)


def recordings(cfg, ids):
    """Analyse pre-interpolation gaps in continuous 50 Hz segments, before windowing."""
    masks = {k: [] for k in (*SITES, "pooled")}
    donor, info, val, valid = [], [], [], []
    for sid in [*ids, 101]:
        segments = load_subject_segments(cfg["raw_data_dir"], sid, cfg)
        for j, seg in enumerate(segments):
            m = seg["missing_mask"].reshape(-1, 3, 6)
            assert np.array_equal(m.any(-1), m.all(-1))
            m = m[..., 0]
            if sid != 101:
                for i, name in enumerate(SITES):
                    masks[name].append(m[:, i])
                    masks["pooled"].append(m[:, i])
            for t in range(0, len(m)-LENGTH+1, LENGTH):
                snippet = m[t:t+LENGTH].T.copy()
                if sid == 101:
                    valid.append((j, t, seg["label"], not snippet.any()))
                    if not snippet.any():
                        val.append(seg["signal"][t:t+LENGTH].T.copy())
                else:
                    donor.append(snippet)
                    info.append((sid, j, t))
    summary = event_summary(masks)
    summary.to_csv(OUT/"train_gaps.csv", index=False)
    print(summary.to_string(index=False))
    valid = pd.DataFrame(valid, columns=["segment", "offset", "label", "complete"])
    counts = valid.groupby("label").complete.agg(["size", "sum", "mean"])
    counts.columns = ["all_windows", "complete_windows", "complete_share"]
    counts.to_csv(OUT/"val_coverage.csv")
    print("S101", len(valid), "nonoverlapping windows,", len(val), "complete")
    return np.stack(donor), np.asarray(info), np.stack(val), valid.loc[valid.complete].reset_index(drop=True)


def replay_masks(bank, n, seed):
    """Sample 128-step empirical masks, including empty masks. Match the per-channel
    run lengths exactly by rigidly translating each channel without wrapping."""
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(bank), size=n, replace=False)
    sync = np.repeat(bank[picks], 6, axis=1)
    async_mask = np.zeros_like(sync)
    for i, c in zip(*np.where(sync.any(-1))):
        pos = np.flatnonzero(sync[i, c])
        shift = rng.integers(-pos[0], LENGTH-pos[-1])
        async_mask[i, c, pos+shift] = True
        assert np.array_equal(np.diff(pos), np.diff(np.flatnonzero(async_mask[i, c])))
    assert np.array_equal(sync.sum(-1), async_mask.sum(-1))
    return picks, sync, async_mask


def interpolate(x, mask):
    out = x.copy()
    for i, c in zip(*np.where(mask.any(-1))):
        ix = np.flatnonzero(mask[i, c])
        obs = np.flatnonzero(~mask[i, c])
        assert len(obs) > 0
        out[i, c, ix] = np.interp(ix, obs, x[i, c, obs])
    assert np.array_equal(out[~mask], x[~mask])
    return out


def stress_cases(x, std, seed):
    """Sensitivity checks, not fitted sensor-error distributions."""
    rng = np.random.default_rng(seed)
    n = len(x)
    axis = rng.normal(size=(n*3, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    r = Rotation.from_rotvec(axis*np.deg2rad(15)).as_matrix().reshape(n, 3, 1, 3, 3)
    yield "rotation15", (r @ x.reshape(n, 3, 2, 3, LENGTH)).reshape(x.shape).astype("float32")
    spike = x.copy()
    group = rng.integers(0, 3, size=(n, 1))
    ch = group*6 + np.arange(6)
    t = rng.integers(0, LENGTH, size=(n, 1))
    spike[np.arange(n)[:, None], ch, t] += rng.choice([-1., 1.], size=(n, 6))*5*std[ch]
    yield "impulse5", spike

def main():
    cfg, meta = load_config(), load_meta()
    ids = meta["split"]["train_subjects"]
    assert set(ids) == {103,104,105,106,107,109} and meta["split"]["val_subjects"] == [101]
    assert (cfg["target_fs_hz"], cfg["downsample_factor"], cfg["window_size"]) == (50, 2, 128)
    assert cfg["acc_scale"] == meta["acc_scale"] == "16g"
    mean, std = (np.asarray(meta["scaler"][k]) for k in ("mean", "std"))
    bank, sources, complete, windows = recordings(cfg, ids)
    print(len(bank), "donor windows, rate", bank.mean())
    real = load("train_baseline_6subj")
    train = paired_blocks(real["X_raw"], mean, std)
    scales = {k: v.std(0) for k, v in train.items()}
    assert all(np.all(s > 1e-8) for s in scales.values())
    del train, real
    val = load("val_clean")
    assert len(complete) == len(windows)
    # Every selected window is also in the official 50%-overlap split.
    import hashlib
    table = {hashlib.sha256(a.tobytes()).digest() for a in val["X_raw"]}
    assert all(hashlib.sha256(a.tobytes()).digest() in table for a in complete)
    x, y = val["X_raw"], val["y"]
    assert set(val["subject_id"]) == {101}
    f_complete = paired_blocks(complete, mean, std)
    baseline = paired_blocks(x, mean, std)
    rows, counts, pairs = [], [], []

    def compare(reference, corrupted, selected, case, seed, repeats=1):
        # If multiple placements are evaluated, average the per-window drift
        # over them before taking quantiles. Each source window counts once.
        features = paired_blocks(corrupted, mean, std)
        for k, b in reference.items():
            observed = features[k].reshape(repeats, len(b), -1)
            drift = np.sqrt(np.mean(((observed-b)/scales[k])**2, axis=-1)).mean(0)
            assert np.isfinite(drift).all()
            drift = drift[selected]
            rows.append(dict(seed=seed, case=case, block=k, n=len(drift),
                             avg=drift.mean(), median=np.median(drift), p95=np.quantile(drift, .95)))

    for seed in SEEDS:
        indices, sync, shifted = replay_masks(bank, len(complete), seed)
        affected = sync.any((1, 2))
        pair = windows.copy()
        pair[["source_id", "source_segment", "source_offset"]] = sources[indices]
        pair["seed"] = seed
        pair["affected"] = affected
        pairs.append(pair)
        for case, mask in (("sync", sync), ("matched_sync", sync), ("matched_async", shifted)):
            counts.append(dict(seed=seed, case=case, n=len(complete), affected=affected.sum(),
                               missing=mask.mean(), grouped=grouped_fraction(mask)))
        compare(f_complete, interpolate(complete, sync), affected, "sync", seed)
        # For each affected window, all six placements per site are used exactly
        # once per channel in each arm. Only their alignment across axes differs.
        shifts = shifted[affected].reshape(-1, 3, 6, LENGTH)
        reference = {k: v[affected] for k, v in f_complete.items()}
        position_counts = []
        for case in ("matched_sync", "matched_async"):
            total = np.zeros_like(shifts, dtype=np.int16)
            variants = []
            for j in range(6):
                m = (np.repeat(shifts[:, :, j:j+1], 6, axis=2) if case == "matched_sync"
                     else np.roll(shifts, j, axis=2))
                total += m
                variants.append(interpolate(complete[affected], m.reshape(-1, 18, LENGTH)))
            position_counts.append(total)
            compare(reference, np.concatenate(variants), slice(None), case, seed, 6)
        assert np.array_equal(*position_counts)
        for case, corrupted in stress_cases(x, std, seed):
            compare(baseline, corrupted, slice(None), case, seed)
    pd.concat(pairs).to_csv(OUT/"replay_pairs.csv", index=False)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT/"paired_scores.csv", index=False)
    counts = pd.DataFrame(counts)
    counts.to_csv(OUT/"replay_audit.csv", index=False)
    print(counts.to_string(index=False))
    summary = scores.pivot_table(index="block", columns="case", values="avg")
    for k, b in baseline.items():
        z = b/scales[k]
        summary.loc[k, "sit_stand"] = separation(z, y, 1, 2)
        summary.loc[k, "walk_run"] = separation(z, y, 3, 4)
    summary.to_csv(OUT/"paired_summary.csv")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    main()
