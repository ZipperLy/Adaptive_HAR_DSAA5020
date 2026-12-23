"""Step 2: Baseline leakage-free preprocessing and corrupted evaluation benchmark generation."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from src.data.common import (
    apply_corruption_np,
    assert_adaptivehar_env,
    derive_seed,
    load_config,
    load_meta,
    load_subject_segments,
    resolve_project_path,
    save_dataset_npz,
    save_meta,
    scale_windows,
    unscale_windows,
    verify_raw_files,
    window_segments,
)


def _load_and_window_split(
    subjects: List[int],
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and window all subjects belonging to one split."""
    raw_dir = cfg["raw_data_dir"]
    win_size = int(cfg["window_size"])
    stride = int(cfg["window_stride"])

    x_raw_all, y_all, sid_all, mask_all = [], [], [], []
    for sid in subjects:
        segs = load_subject_segments(raw_dir, sid, cfg)
        xr, y, s, m = window_segments(segs, window_size=win_size, stride=stride)
        x_raw_all.append(xr)
        y_all.append(y)
        sid_all.append(s)
        mask_all.append(m)

    return (
        np.concatenate(x_raw_all, axis=0),
        np.concatenate(y_all, axis=0),
        np.concatenate(sid_all, axis=0),
        np.concatenate(mask_all, axis=0),
    )


def main() -> None:
    assert_adaptivehar_env()
    cfg = load_config()
    out_dir = cfg["output_dir"]
    meta_path = f"{out_dir}/meta.json"
    meta = load_meta(meta_path)

    split = meta["split"]
    train_subjs: List[int] = [int(s) for s in split["train_subjects"]]
    val_subjs: List[int] = [int(s) for s in split["val_subjects"]]
    test_subjs: List[int] = [int(s) for s in split["test_subjects"]]

    assert set(train_subjs).isdisjoint(val_subjs)
    assert set(train_subjs).isdisjoint(test_subjs)
    assert set(val_subjs).isdisjoint(test_subjs)

    verify_raw_files(cfg["raw_data_dir"], train_subjs + val_subjs + test_subjs)

    print("Loading and windowing Train / Val / Test splits independently...")
    X_raw_tr, y_tr, sid_tr, m_tr = _load_and_window_split(train_subjs, cfg)
    X_raw_va, y_va, sid_va, m_va = _load_and_window_split(val_subjs, cfg)
    X_raw_te, y_te, sid_te, m_te = _load_and_window_split(test_subjs, cfg)

    # Fit StandardScaler STRICTLY on the 6 real training subjects only
    scaler_mean = X_raw_tr.mean(axis=(0, 2)).astype(np.float64)
    scaler_std = X_raw_tr.std(axis=(0, 2)).astype(np.float64)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std)

    X_tr = scale_windows(X_raw_tr, scaler_mean, scaler_std)
    X_va = scale_windows(X_raw_va, scaler_mean, scaler_std)
    X_te = scale_windows(X_raw_te, scaler_mean, scaler_std)

    # Save baseline clean splits
    p_tr = save_dataset_npz(f"{out_dir}/train_baseline_6subj.npz", X_tr, X_raw_tr, y_tr, sid_tr, m_tr)
    p_va = save_dataset_npz(f"{out_dir}/val_clean.npz", X_va, X_raw_va, y_va, sid_va, m_va)
    p_te = save_dataset_npz(f"{out_dir}/test_clean.npz", X_te, X_raw_te, y_te, sid_te, m_te)
    print(f"Saved {p_tr} | N={len(y_tr)}, pre-imputation missing={m_tr.mean():.4%}")
    print(f"Saved {p_va} | N={len(y_va)}, pre-imputation missing={m_va.mean():.4%}")
    print(f"Saved {p_te} | N={len(y_te)}, pre-imputation missing={m_te.mean():.4%}")

    # Generate reproducible corrupted evaluation sets for both val and test
    base_seed = int(cfg["seed"])
    corruptions = ("gaussian_noise", "missing_burst", "sensor_failure")
    levels = ("mild", "mid", "severe")

    eval_summary: Dict[str, Any] = {
        "val_clean": {"n": int(len(y_va)), "missing_rate": float(m_va.mean())},
        "test_clean": {"n": int(len(y_te)), "missing_rate": float(m_te.mean())},
    }

    clean_splits = {
        "val": (X_va, y_va, sid_va, m_va),
        "test": (X_te, y_te, sid_te, m_te),
    }

    for split_name, (X_clean, y_s, sid_s, m_clean) in clean_splits.items():
        for corr_mode in corruptions:
            for lvl in levels:
                c_seed = derive_seed(base_seed, split_name, corr_mode, lvl)
                X_corr, m_corr = apply_corruption_np(
                    X_clean, m_clean, mode=corr_mode, level=lvl, seed=c_seed, cfg=cfg
                )
                X_raw_corr = unscale_windows(X_corr, scaler_mean, scaler_std)
                fname = f"{split_name}_{corr_mode}_{lvl}.npz"
                saved = save_dataset_npz(
                    f"{out_dir}/{fname}",
                    X_corr,
                    X_raw_corr,
                    y_s,
                    sid_s,
                    m_corr,
                )
                eval_summary[f"{split_name}_{corr_mode}_{lvl}"] = {
                    "n": int(len(y_s)),
                    "missing_rate": float(m_corr.mean()),
                    "seed": int(c_seed),
                    "path": str(saved.relative_to(resolve_project_path("."))),
                }
                print(
                    f"Saved {fname:<34} | N={len(y_s)} | missing_rate={m_corr.mean():.4%}"
                )

    meta["scaler"] = {
        "mean": [float(v) for v in scaler_mean],
        "std": [float(v) for v in scaler_std],
    }
    meta["datasets"] = {
        "train_baseline_6subj": {
            "n": int(len(y_tr)),
            "subjects": train_subjs,
            "missing_rate": float(m_tr.mean()),
            "class_counts": {str(i): int((y_tr == i).sum()) for i in range(12)},
        }
    }
    meta["eval_benchmarks"] = eval_summary
    meta["corruptions_config"] = cfg["corruptions"]
    save_meta(meta, meta_path)
    print(f"Updated {meta_path} with scaler and baseline/eval stats.")


if __name__ == "__main__":
    main()
