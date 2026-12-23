"""Shared PAMAP2 loading, windowing, corruption, and validation utilities."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMU_GROUPS: Dict[str, slice] = {
    "wrist": slice(0, 6),
    "chest": slice(6, 12),
    "ankle": slice(12, 18),
}

CHANNEL_NAMES: List[str] = [
    "wrist_acc_x",
    "wrist_acc_y",
    "wrist_acc_z",
    "wrist_gyro_x",
    "wrist_gyro_y",
    "wrist_gyro_z",
    "chest_acc_x",
    "chest_acc_y",
    "chest_acc_z",
    "chest_gyro_x",
    "chest_gyro_y",
    "chest_gyro_z",
    "ankle_acc_x",
    "ankle_acc_y",
    "ankle_acc_z",
    "ankle_gyro_x",
    "ankle_gyro_y",
    "ankle_gyro_z",
]

REQUIRED_NPZ_KEYS = ("X", "X_raw", "y", "subject_id", "missing_mask")


def assert_adaptivehar_env() -> None:
    """Ensure the active Python interpreter belongs to the adaptivehar environment."""
    if "adaptivehar" not in sys.executable.lower():
        raise RuntimeError(
            f"Expected execution inside 'adaptivehar' conda environment, "
            f"but sys.executable is '{sys.executable}'."
        )


def resolve_project_path(path_like: str | Path) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    p = Path(path_like)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p


def load_config(config_path: str | Path = "configs/data_config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    resolved = resolve_project_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_channel_indices(acc_scale: str) -> List[int]:
    """Return 0-indexed PAMAP2 column indices for the 18 IMU channels."""
    if acc_scale == "16g":
        return [4, 5, 6, 10, 11, 12, 21, 22, 23, 27, 28, 29, 38, 39, 40, 44, 45, 46]
    if acc_scale == "6g":
        return [7, 8, 9, 10, 11, 12, 24, 25, 26, 27, 28, 29, 41, 42, 43, 44, 45, 46]
    raise ValueError(f"Unsupported acc_scale='{acc_scale}'. Expected '16g' or '6g'.")


def verify_raw_files(raw_data_dir: str | Path, subjects: List[int]) -> Dict[int, Path]:
    """Verify all expected Protocol/subjectXXX.dat files exist locally without downloading."""
    base_dir = Path(raw_data_dir)
    protocol_dir = base_dir / "Protocol"
    if not protocol_dir.exists():
        raise FileNotFoundError(
            f"PAMAP2 Protocol directory not found at '{protocol_dir}'. "
            f"Please ensure the local dataset exists."
        )
    paths: Dict[int, Path] = {}
    missing: List[Path] = []
    for sid in subjects:
        p = protocol_dir / f"subject{sid}.dat"
        if not p.exists():
            missing.append(p)
        else:
            paths[sid] = p
    if missing:
        missing_str = "\n  ".join(str(m) for m in missing)
        raise FileNotFoundError(
            f"Missing expected PAMAP2 raw files:\n  {missing_str}"
        )
    return paths


def _impute_1d_linear(arr: np.ndarray, fallback_val: float) -> np.ndarray:
    """Linearly interpolate NaNs in a 1D array with edge ffill/bfill and fallback."""
    nan_mask = ~np.isfinite(arr)
    if not nan_mask.any():
        return arr.astype(np.float32, copy=False)
    valid_idx = np.flatnonzero(~nan_mask)
    if valid_idx.size == 0:
        return np.full(arr.shape, fallback_val, dtype=np.float32)
    out = arr.astype(np.float64, copy=True)
    missing_idx = np.flatnonzero(nan_mask)
    out[missing_idx] = np.interp(missing_idx, valid_idx, out[valid_idx])
    return out.astype(np.float32, copy=False)


def load_subject_segments(
    raw_data_dir: str | Path,
    subject_id: int,
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Load one PAMAP2 subject, extract 18 channels, record pre-imputation mask,
    downsample 100 Hz -> 50 Hz, and impute NaNs per continuous activity block.
    """
    protocol_activities: List[int] = list(cfg["protocol_activities"])
    act_to_label = {int(act): idx for idx, act in enumerate(protocol_activities)}
    protocol_set = set(act_to_label.keys())
    col_indices = get_channel_indices(cfg.get("acc_scale", "16g"))
    ds_factor = int(cfg.get("downsample_factor", 2))
    max_gap = float(cfg.get("max_timestamp_gap_sec", 0.05))

    dat_path = Path(raw_data_dir) / "Protocol" / f"subject{subject_id}.dat"
    if not dat_path.exists():
        raise FileNotFoundError(f"Subject file not found: {dat_path}")

    df = pd.read_csv(
        dat_path,
        sep=r"\s+",
        header=None,
        engine="c",
        dtype=np.float64,
    )
    if df.shape[1] != 54:
        raise ValueError(
            f"Expected 54 columns in {dat_path}, found {df.shape[1]}."
        )

    timestamps = df.iloc[:, 0].to_numpy(dtype=np.float64)
    activities = df.iloc[:, 1].to_numpy(dtype=np.int64)
    raw_signals = df.iloc[:, col_indices].to_numpy(dtype=np.float64)

    # Subject-level valid channel medians (computed only over protocol rows) as fallback
    proto_mask_rows = np.isin(activities, protocol_activities)
    proto_signals = raw_signals[proto_mask_rows]
    subject_medians = np.zeros(len(col_indices), dtype=np.float64)
    for c in range(len(col_indices)):
        valid = proto_signals[:, c]
        valid = valid[np.isfinite(valid)]
        subject_medians[c] = float(np.median(valid)) if valid.size > 0 else 0.0

    # Identify contiguous blocks by activity changes or timestamp discontinuities
    act_change = activities[1:] != activities[:-1]
    dt = np.diff(timestamps)
    gap_break = (~np.isfinite(dt)) | (dt > max_gap) | (dt < 0.0)
    boundaries = np.flatnonzero(act_change | gap_break) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(activities)]))

    segments: List[Dict[str, Any]] = []
    for s_idx, e_idx in zip(starts, ends):
        act_id = int(activities[s_idx])
        if act_id not in protocol_set:
            continue

        seg_raw = raw_signals[s_idx:e_idx]
        # Record pre-imputation NaN mask BEFORE any interpolation/downsampling
        seg_mask = ~np.isfinite(seg_raw)

        # Consistent downsampling 100 Hz -> 50 Hz for both signal and pre-imputation mask
        seg_ds = seg_raw[::ds_factor]
        mask_ds = seg_mask[::ds_factor]
        if seg_ds.shape[0] == 0:
            continue

        # Impute NaNs per continuous 50 Hz activity block
        seg_imputed = np.empty_like(seg_ds, dtype=np.float32)
        for c in range(seg_ds.shape[1]):
            seg_imputed[:, c] = _impute_1d_linear(seg_ds[:, c], subject_medians[c])

        if not np.all(np.isfinite(seg_imputed)):
            raise ValueError(
                f"Non-finite values remained after imputation for subject {subject_id}, act {act_id}."
            )

        segments.append(
            {
                "activity_id": act_id,
                "label": act_to_label[act_id],
                "subject_id": int(subject_id),
                "signal": seg_imputed,
                "missing_mask": mask_ds.astype(bool, copy=False),
            }
        )

    return segments


def window_segments(
    segments: List[Dict[str, Any]],
    window_size: int = 128,
    stride: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Slice continuous segments into [N, 18, T] windows without crossing segment boundaries."""
    x_list: List[np.ndarray] = []
    y_list: List[int] = []
    sid_list: List[int] = []
    m_list: List[np.ndarray] = []

    for seg in segments:
        sig = seg["signal"]  # [L, 18]
        msk = seg["missing_mask"]  # [L, 18]
        length = sig.shape[0]
        if length < window_size:
            continue

        label = int(seg["label"])
        sid = int(seg["subject_id"])
        for start in range(0, length - window_size + 1, stride):
            end = start + window_size
            # Transpose to [18, T]
            x_list.append(sig[start:end].T.copy())
            m_list.append(msk[start:end].T.copy())
            y_list.append(label)
            sid_list.append(sid)

    if not x_list:
        return (
            np.empty((0, 18, window_size), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 18, window_size), dtype=bool),
        )

    X_raw = np.stack(x_list, axis=0).astype(np.float32, copy=False)
    missing_mask = np.stack(m_list, axis=0).astype(bool, copy=False)
    y = np.asarray(y_list, dtype=np.int64)
    subject_id = np.asarray(sid_list, dtype=np.int64)
    return X_raw, y, subject_id, missing_mask


def scale_windows(
    X_raw: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Apply channel-wise StandardScaler to [N, 18, T] windows."""
    m = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(1, -1, 1)
    return ((X_raw - m) / s).astype(np.float32, copy=False)


def unscale_windows(
    X: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Inverse-transform normalized [N, 18, T] windows back to raw physical scale."""
    m = np.asarray(mean, dtype=np.float32).reshape(1, -1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(1, -1, 1)
    return (X * s + m).astype(np.float32, copy=False)


def save_dataset_npz(
    path: str | Path,
    X: np.ndarray,
    X_raw: np.ndarray,
    y: np.ndarray,
    subject_id: np.ndarray,
    missing_mask: np.ndarray,
) -> Path:
    """Validate and save dataset in the unified AdaptiveHAR .npz schema."""
    out_path = resolve_project_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    X = np.asarray(X, dtype=np.float32)
    X_raw = np.asarray(X_raw, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    subject_id = np.asarray(subject_id, dtype=np.int64)
    missing_mask = np.asarray(missing_mask, dtype=bool)

    n = X.shape[0]
    if X.ndim != 3 or X.shape[1] != 18:
        raise ValueError(f"Expected X shape [N, 18, T], got {X.shape}")
    if X_raw.shape != X.shape:
        raise ValueError(f"X_raw shape {X_raw.shape} != X shape {X.shape}")
    if missing_mask.shape != X.shape:
        raise ValueError(f"missing_mask shape {missing_mask.shape} != X shape {X.shape}")
    if y.shape != (n,) or subject_id.shape != (n,):
        raise ValueError(f"y {y.shape} or subject_id {subject_id.shape} != ({n},)")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(X_raw)):
        raise ValueError(f"Found NaN or Inf in dataset for {out_path}")
    if n > 0 and (y.min() < 0 or y.max() > 11):
        raise ValueError(f"Labels out of range [0, 11]: [{y.min()}, {y.max()}]")

    np.savez(
        out_path,
        X=X,
        X_raw=X_raw,
        y=y,
        subject_id=subject_id,
        missing_mask=missing_mask,
    )
    return out_path


def load_meta(meta_path: str | Path = "data/processed/v1_official/meta.json") -> Dict[str, Any]:
    """Load meta.json from processed output directory."""
    resolved = resolve_project_path(meta_path)
    if not resolved.exists():
        raise FileNotFoundError(f"meta.json not found at {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_meta(meta: Dict[str, Any], meta_path: str | Path = "data/processed/v1_official/meta.json") -> Path:
    """Write meta.json cleanly."""
    resolved = resolve_project_path(meta_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return resolved


def derive_seed(base_seed: int, *tags: str) -> int:
    """Create a deterministic integer seed from base_seed and string tags."""
    payload = f"{base_seed}:" + ":".join(str(t) for t in tags)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def apply_corruption_np(
    X: np.ndarray,
    missing_mask: np.ndarray,
    mode: str,
    level: str | float,
    seed: int = 42,
    cfg: Optional[Dict[str, Any]] = None,
    failure_mode: Optional[str] = None,
    fill_mode: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stateless corruption generator on [N, 18, T] normalized arrays.

    Returns copies (X_corrupted, mask_corrupted) without mutating inputs.
    """
    X_out = np.array(X, dtype=np.float32, copy=True)
    mask_out = np.array(missing_mask, dtype=bool, copy=True)

    if mode == "clean":
        return X_out, mask_out

    if cfg is None:
        cfg = load_config()
    corr_cfg = cfg["corruptions"]
    rng = np.random.default_rng(int(seed))
    n, c_dim, t_dim = X_out.shape

    if mode == "gaussian_noise":
        if isinstance(level, (int, float)):
            sigma = float(level)
        else:
            sigma = float(corr_cfg["gaussian_noise"][str(level)]["sigma"])
        noise = rng.normal(loc=0.0, scale=sigma, size=X_out.shape).astype(np.float32)
        X_out = X_out + noise
        return X_out, mask_out

    if mode == "missing_burst":
        m_cfg = corr_cfg["missing_burst"]
        active_fill_mode = fill_mode or m_cfg.get("fill_mode", "interpolate")
        if isinstance(level, (int, float)):
            p = float(np.clip(level, 0.0, 1.0))
            len_min = max(4, int(round(0.1 * t_dim * (0.5 + p))))
            len_max = max(len_min + 2, int(round(0.6 * t_dim * (0.3 + 0.7 * p))))
        else:
            lvl_cfg = m_cfg[str(level)]
            p = float(lvl_cfg["channel_prob"])
            len_min = int(lvl_cfg["len_min"])
            len_max = int(lvl_cfg["len_max"])

        len_min = max(1, min(len_min, t_dim))
        len_max = max(len_min, min(len_max, t_dim))

        burst_hits = rng.random((n, c_dim)) < p
        if n > 0 and p > 0.0 and not burst_hits.any():
            burst_hits[0, 0] = True

        idx_pairs = np.argwhere(burst_hits)
        for i, c in idx_pairs:
            b_len = int(rng.integers(len_min, len_max + 1))
            start = int(rng.integers(0, t_dim - b_len + 1))
            end = start + b_len
            mask_out[i, c, start:end] = True
            if active_fill_mode == "zero":
                X_out[i, c, start:end] = 0.0
            elif active_fill_mode == "interpolate":
                # Interpolate over newly corrupted burst points using observed values
                valid = ~mask_out[i, c]
                if valid.any():
                    valid_idx = np.flatnonzero(valid)
                    miss_idx = np.flatnonzero(~valid)
                    X_out[i, c, miss_idx] = np.interp(
                        miss_idx, valid_idx, X_out[i, c, valid_idx]
                    ).astype(np.float32)
                else:
                    X_out[i, c, :] = 0.0
            else:
                raise ValueError(
                    f"Unsupported missing_burst fill_mode='{active_fill_mode}'."
                )

        return X_out, mask_out

    if mode == "sensor_failure":
        sf_cfg = corr_cfg["sensor_failure"]
        active_failure_mode = failure_mode or sf_cfg.get("failure_mode", "zero")
        if isinstance(level, (int, float)):
            p = float(np.clip(level, 0.0, 1.0))
        else:
            p = float(sf_cfg[str(level)]["window_prob"])

        fail_hits = rng.random(n) < p
        if n > 0 and p > 0.0 and not fail_hits.any():
            fail_hits[0] = True

        group_slices = [IMU_GROUPS["wrist"], IMU_GROUPS["chest"], IMU_GROUPS["ankle"]]
        failed_indices = np.flatnonzero(fail_hits)
        chosen_groups = rng.integers(0, len(group_slices), size=failed_indices.shape[0])

        for i, g_idx in zip(failed_indices, chosen_groups):
            g_slice = group_slices[int(g_idx)]
            mask_out[i, g_slice, :] = True
            if active_failure_mode == "zero":
                X_out[i, g_slice, :] = 0.0
            elif active_failure_mode == "flatline":
                X_out[i, g_slice, :] = X_out[i, g_slice, 0:1]
            else:
                raise ValueError(
                    f"Unsupported sensor_failure failure_mode='{active_failure_mode}'."
                )

        return X_out, mask_out

    raise ValueError(
        f"Unknown corruption mode='{mode}'. "
        f"Expected one of ['clean', 'gaussian_noise', 'missing_burst', 'sensor_failure']."
    )
