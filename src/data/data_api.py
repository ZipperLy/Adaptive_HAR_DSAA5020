"""Self-contained unified data loader and stateless corruption API for AdaptiveHAR teammates."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    import torch

BUNDLE_ROOT = Path(__file__).resolve().parents[2]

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

REQUIRED_NPZ_KEYS: Tuple[str, ...] = ("X", "X_raw", "y", "subject_id", "missing_mask")

DEFAULT_CORRUPTIONS_CONFIG: Dict[str, Any] = {
    "gaussian_noise": {
        "mild": {"sigma": 0.20},
        "mid": {"sigma": 0.50},
        "severe": {"sigma": 1.00},
    },
    "missing_burst": {
        "fill_mode": "interpolate",
        "mild": {"channel_prob": 0.15, "len_min": 10, "len_max": 20},
        "mid": {"channel_prob": 0.35, "len_min": 25, "len_max": 45},
        "severe": {"channel_prob": 0.60, "len_min": 50, "len_max": 80},
    },
    "sensor_failure": {
        "failure_mode": "zero",
        "mild": {"window_prob": 0.30},
        "mid": {"window_prob": 0.65},
        "severe": {"window_prob": 1.00},
    },
}


def _resolve_path(path_like: Union[str, Path]) -> Path:
    """Resolve an existing file path from cwd/absolute first, then bundle root."""
    p = Path(path_like)
    if p.is_absolute() or p.exists():
        return p
    candidate = BUNDLE_ROOT / p
    return candidate if candidate.exists() else p


def _is_torch_tensor(obj: Any) -> bool:
    """Check whether obj is a torch.Tensor without requiring torch at module import."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        return isinstance(obj, torch_mod.Tensor)
    return type(obj).__module__.startswith("torch")


def _apply_corruption_np(
    X: np.ndarray,
    missing_mask: np.ndarray,
    mode: str,
    level: Union[str, float],
    seed: int = 42,
    cfg: Optional[Dict[str, Any]] = None,
    failure_mode: Optional[str] = None,
    fill_mode: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stateless corruption generator on [N, 18, T] normalized arrays."""
    X_out = np.array(X, dtype=np.float32, copy=True)
    mask_out = np.array(missing_mask, dtype=bool, copy=True)

    if mode == "clean":
        return X_out, mask_out

    corr_cfg = cfg["corruptions"] if (cfg is not None and "corruptions" in cfg) else DEFAULT_CORRUPTIONS_CONFIG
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
                raise ValueError(f"Unsupported missing_burst fill_mode='{active_fill_mode}'.")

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
                raise ValueError(f"Unsupported sensor_failure failure_mode='{active_failure_mode}'.")

        return X_out, mask_out

    raise ValueError(
        f"Unknown corruption mode='{mode}'. "
        f"Expected one of ['clean', 'gaussian_noise', 'missing_burst', 'sensor_failure']."
    )


def load_meta(path: Union[str, Path] = "data/processed/v1_official/meta.json") -> Dict[str, Any]:
    """Load dataset metadata JSON (splits, scaler mean/std, channel names, label mappings)."""
    resolved = _resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Metadata file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_split(
    path: Union[str, Path],
    layout: str = "NCT",
    flatten: bool = False,
    as_torch: bool = False,
    include_raw: bool = False,
) -> Dict[str, Any]:
    """Load an AdaptiveHAR .npz dataset split under the unified interface.

    Args:
        path: Path to .npz file (absolute, relative to cwd, or relative to bundle root).
        layout: "NCT" -> [N, 18, 128] (default), or "NTC" -> [N, 128, 18].
        flatten: If True, reshape X (and X_raw) to [N, 2304] for tabular baselines (e.g., RF).
        as_torch: If True, convert arrays in the returned dict to torch.Tensor.
        include_raw: If True, include unnormalized X_raw in the returned dict.

    Returns:
        Dictionary with keys: X, y, subject_id, missing_mask (and X_raw if include_raw=True).
    """
    resolved = _resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Split file not found: {resolved}")

    layout_up = layout.upper()
    if layout_up not in ("NCT", "NTC"):
        raise ValueError(f"Unsupported layout='{layout}'. Expected 'NCT' or 'NTC'.")

    with np.load(resolved) as data:
        missing_keys = [k for k in REQUIRED_NPZ_KEYS if k not in data.files]
        if missing_keys:
            raise KeyError(f"Missing keys {missing_keys} in {resolved}")

        X = np.array(data["X"], dtype=np.float32, copy=True)
        y = np.array(data["y"], dtype=np.int64, copy=True)
        subject_id = np.array(data["subject_id"], dtype=np.int64, copy=True)
        missing_mask = np.array(data["missing_mask"], dtype=bool, copy=True)
        X_raw = np.array(data["X_raw"], dtype=np.float32, copy=True) if include_raw else None

    if layout_up == "NTC":
        X = np.transpose(X, (0, 2, 1)).copy()
        missing_mask = np.transpose(missing_mask, (0, 2, 1)).copy()
        if X_raw is not None:
            X_raw = np.transpose(X_raw, (0, 2, 1)).copy()

    if flatten:
        n = X.shape[0]
        X = X.reshape(n, -1)
        if X_raw is not None:
            X_raw = X_raw.reshape(n, -1)

    out: Dict[str, Any] = {
        "X": X,
        "y": y,
        "subject_id": subject_id,
        "missing_mask": missing_mask,
    }
    if include_raw and X_raw is not None:
        out["X_raw"] = X_raw

    if as_torch:
        import torch

        out = {k: torch.from_numpy(v) for k, v in out.items()}

    return out


def apply_corruption(
    X: Union[np.ndarray, "torch.Tensor"],
    missing_mask: Union[np.ndarray, "torch.Tensor"],
    mode: str,
    level: Union[str, float],
    seed: int = 42,
    failure_mode: Optional[str] = None,
    fill_mode: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[Union[np.ndarray, "torch.Tensor"], Union[np.ndarray, "torch.Tensor"]]:
    """Stateless on-the-fly corruption for continuous robustness evaluation.

    Accepts either NumPy arrays or PyTorch tensors in [N, 18, 128] (or [18, 128])
    and returns corrupted copies in the same type/device without mutating inputs.
    """
    is_torch = _is_torch_tensor(X)
    single_sample = X.ndim == 2

    if is_torch:
        import torch

        x_device = X.device
        x_dtype = X.dtype
        m_device = missing_mask.device if _is_torch_tensor(missing_mask) else x_device
        X_np = X.detach().cpu().numpy().astype(np.float32, copy=True)
        mask_np = (
            missing_mask.detach().cpu().numpy().astype(bool, copy=True)
            if _is_torch_tensor(missing_mask)
            else np.array(missing_mask, dtype=bool, copy=True)
        )
    else:
        X_np = np.array(X, dtype=np.float32, copy=True)
        mask_np = np.array(missing_mask, dtype=bool, copy=True)

    if single_sample:
        X_np = X_np[None, :, :]
        mask_np = mask_np[None, :, :]

    X_corr, mask_corr = _apply_corruption_np(
        X=X_np,
        missing_mask=mask_np,
        mode=mode,
        level=level,
        seed=seed,
        cfg=cfg,
        failure_mode=failure_mode,
        fill_mode=fill_mode,
    )

    if single_sample:
        X_corr = X_corr[0]
        mask_corr = mask_corr[0]

    if is_torch:
        import torch

        return (
            torch.from_numpy(X_corr).to(device=x_device, dtype=x_dtype),
            torch.from_numpy(mask_corr).to(device=m_device, dtype=torch.bool),
        )
    return X_corr, mask_corr


def extract_basic_features(X: np.ndarray) -> np.ndarray:
    """Extract per-channel time-domain summary features (mean, std, min, max, energy) -> [N, 90]."""
    if X.ndim != 3 or X.shape[1] != 18:
        raise ValueError(f"Expected X shape [N, 18, T], got {X.shape}")
    mean = X.mean(axis=2)
    std = X.std(axis=2)
    xmin = X.min(axis=2)
    xmax = X.max(axis=2)
    energy = np.mean(X ** 2, axis=2)
    return np.concatenate([mean, std, xmin, xmax, energy], axis=1).astype(np.float32)


def compute_quality_stats(X: np.ndarray, missing_mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute window-level signal quality stats for the Quality Monitor teammate."""
    if X.ndim != 3 or X.shape[1] != 18:
        raise ValueError(f"Expected X shape [N, 18, T], got {X.shape}")
    missing_rate = missing_mask.mean(axis=(1, 2)).astype(np.float32)
    ch_std = X.std(axis=2)
    flat_channel_count = (ch_std < 1e-4).sum(axis=1).astype(np.int64)
    diff2 = np.diff(X, n=2, axis=2)
    hf_noise_rms = np.sqrt(np.mean(diff2 ** 2, axis=(1, 2))).astype(np.float32)
    group_missing = {
        f"{name}_missing_rate": missing_mask[:, sl, :].mean(axis=(1, 2)).astype(np.float32)
        for name, sl in IMU_GROUPS.items()
    }
    return {
        "missing_rate": missing_rate,
        "flat_channel_count": flat_channel_count,
        "hf_noise_rms": hf_noise_rms,
        **group_missing,
    }


__all__ = [
    "CHANNEL_NAMES",
    "DEFAULT_CORRUPTIONS_CONFIG",
    "IMU_GROUPS",
    "REQUIRED_NPZ_KEYS",
    "load_meta",
    "load_split",
    "apply_corruption",
    "extract_basic_features",
    "compute_quality_stats",
]
