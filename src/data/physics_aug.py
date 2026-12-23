"""Step 3: Physics-informed virtual subject augmentation (6 real -> 30 subjects)."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from src.data.common import (
    assert_adaptivehar_env,
    derive_seed,
    load_config,
    load_meta,
    load_subject_segments,
    save_dataset_npz,
    save_meta,
    scale_windows,
    window_segments,
)

# Channel indices in [L, 18]
ACC_GROUP_SLICES = [slice(0, 3), slice(6, 9), slice(12, 15)]
GYRO_GROUP_SLICES = [slice(3, 6), slice(9, 12), slice(15, 18)]
ACC_CHANNELS = [0, 1, 2, 6, 7, 8, 12, 13, 14]
GYRO_CHANNELS = [3, 4, 5, 9, 10, 11, 15, 16, 17]


def _estimate_gravity_component(acc_xyz: np.ndarray, fs_hz: float, cutoff_hz: float) -> np.ndarray:
    """Separate low-frequency gravity component along time axis for [L, 3] accelerometer signal."""
    length = acc_xyz.shape[0]
    if length < 30:
        return np.repeat(acc_xyz.mean(axis=0, keepdims=True), length, axis=0)
    nyq = 0.5 * fs_hz
    norm_cutoff = min(max(cutoff_hz / nyq, 1e-4), 0.99)
    sos = butter(2, norm_cutoff, btype="low", output="sos")
    padlen = min(length - 1, 15)
    return sosfiltfilt(sos, acc_xyz.astype(np.float64), axis=0, padlen=padlen).astype(np.float32)


def _sample_subject_profile(rng: np.random.Generator, p_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Sample one fixed, subject-consistent physical transformation profile."""
    rot_lo, rot_hi = [float(x) for x in p_cfg["rotation_deg_range"]]
    spd_lo, spd_hi = [float(x) for x in p_cfg["speed_scale_range"]]
    amp_lo, amp_hi = [float(x) for x in p_cfg["amp_scale_range"]]
    acc_b_lo, acc_b_hi = [float(x) for x in p_cfg["acc_bias_range"]]
    gyr_b_lo, gyr_b_hi = [float(x) for x in p_cfg["gyro_bias_range"]]

    rotations = []
    euler_list = []
    for _ in range(3):  # wrist, chest, ankle
        angles_deg = rng.uniform(rot_lo, rot_hi, size=3)
        R = Rotation.from_euler("xyz", angles_deg, degrees=True).as_matrix().astype(np.float32)
        rotations.append(R)
        euler_list.append([float(a) for a in angles_deg])

    speed_scale = float(rng.uniform(spd_lo, spd_hi))
    amp_scale = float(rng.uniform(amp_lo, amp_hi))

    bias = np.zeros(18, dtype=np.float32)
    bias[ACC_CHANNELS] = rng.uniform(acc_b_lo, acc_b_hi, size=len(ACC_CHANNELS)).astype(np.float32)
    bias[GYRO_CHANNELS] = rng.uniform(gyr_b_lo, gyr_b_hi, size=len(GYRO_CHANNELS)).astype(np.float32)

    return {
        "rotations": rotations,
        "euler_deg": euler_list,
        "speed_scale": speed_scale,
        "amp_scale": amp_scale,
        "bias": bias,
    }


def _transform_segment(
    seg: Dict[str, Any],
    virtual_sid: int,
    profile: Dict[str, Any],
    rng: np.random.Generator,
    fs_hz: float,
    p_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply subject-consistent physical perturbations to one continuous 50 Hz segment."""
    sig = seg["signal"].astype(np.float32, copy=True)  # [L, 18]
    msk = seg["missing_mask"].astype(bool, copy=True)  # [L, 18]
    cutoff_hz = float(p_cfg.get("gravity_lowpass_hz", 0.3))
    alpha = float(profile["amp_scale"])
    speed = float(profile["speed_scale"])

    # 1. Dynamic amplitude scaling (preserve gravity ~1g for acc) + 2. 3D SO(3) rotation per IMU
    for imu_idx in range(3):
        a_sl = ACC_GROUP_SLICES[imu_idx]
        g_sl = GYRO_GROUP_SLICES[imu_idx]
        R = profile["rotations"][imu_idx]

        acc = sig[:, a_sl]
        grav = _estimate_gravity_component(acc, fs_hz=fs_hz, cutoff_hz=cutoff_hz)
        acc_scaled = grav + alpha * (acc - grav)
        gyro_scaled = alpha * sig[:, g_sl]

        # Apply identical SO(3) rotation to both accelerometer and gyroscope of this IMU
        sig[:, a_sl] = acc_scaled @ R.T
        sig[:, g_sl] = gyro_scaled @ R.T

    # 3. Time warping / speed scaling (resample before 128-step windowing)
    orig_len = sig.shape[0]
    new_len = max(1, int(round(orig_len / speed)))
    if new_len != orig_len and orig_len > 1:
        old_t = np.linspace(0.0, 1.0, orig_len, dtype=np.float64)
        new_t = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        sig_warped = np.empty((new_len, 18), dtype=np.float32)
        for c in range(18):
            sig_warped[:, c] = np.interp(new_t, old_t, sig[:, c]).astype(np.float32)
        nn_idx = np.clip(np.round(new_t * (orig_len - 1)).astype(np.int64), 0, orig_len - 1)
        msk_warped = msk[nn_idx]
    else:
        sig_warped = sig
        msk_warped = msk

    # 4. Mild per-channel DC bias + tiny floor sensor noise
    sig_warped = sig_warped + profile["bias"].reshape(1, 18)
    acc_noise_std = float(p_cfg.get("acc_noise_std", 0.05))
    gyro_noise_std = float(p_cfg.get("gyro_noise_std", 0.01))
    noise = np.empty_like(sig_warped, dtype=np.float32)
    noise[:, ACC_CHANNELS] = rng.normal(
        0.0, acc_noise_std, size=(sig_warped.shape[0], len(ACC_CHANNELS))
    ).astype(np.float32)
    noise[:, GYRO_CHANNELS] = rng.normal(
        0.0, gyro_noise_std, size=(sig_warped.shape[0], len(GYRO_CHANNELS))
    ).astype(np.float32)
    sig_warped = sig_warped + noise

    return {
        "activity_id": seg["activity_id"],
        "label": seg["label"],
        "subject_id": virtual_sid,
        "signal": sig_warped,
        "missing_mask": msk_warped,
    }


def main() -> None:
    assert_adaptivehar_env()
    cfg = load_config()
    out_dir = cfg["output_dir"]
    meta_path = f"{out_dir}/meta.json"
    meta = load_meta(meta_path)

    train_subjs: List[int] = [int(s) for s in meta["split"]["train_subjects"]]
    val_subjs: List[int] = [int(s) for s in meta["split"]["val_subjects"]]
    test_subjs: List[int] = [int(s) for s in meta["split"]["test_subjects"]]

    scaler_mean = np.asarray(meta["scaler"]["mean"], dtype=np.float64)
    scaler_std = np.asarray(meta["scaler"]["std"], dtype=np.float64)

    p_cfg = cfg["physics_aug"]
    clones_per_subj = int(p_cfg["clones_per_subject"])
    v_start = int(p_cfg["virtual_subject_id_start"])
    fs_hz = float(cfg["target_fs_hz"])
    win_size = int(cfg["window_size"])
    stride = int(cfg["window_stride"])
    base_seed = int(cfg["seed"])

    # Load real training segments ONLY (strictly zero val/test access)
    real_segments_by_subj = {
        sid: load_subject_segments(cfg["raw_data_dir"], sid, cfg) for sid in train_subjs
    }

    vx_raw_list, vy_list, vsid_list, vm_list = [], [], [], []
    virtual_profiles_meta: Dict[str, Any] = {}

    for subj_idx, real_sid in enumerate(train_subjs):
        assert real_sid not in val_subjs and real_sid not in test_subjs
        real_segs = real_segments_by_subj[real_sid]
        for k in range(clones_per_subj):
            virtual_sid = v_start + subj_idx * clones_per_subj + k
            v_seed = derive_seed(base_seed, "physics_aug", str(real_sid), str(virtual_sid))
            rng = np.random.default_rng(v_seed)
            profile = _sample_subject_profile(rng, p_cfg)

            v_segs = [
                _transform_segment(seg, virtual_sid, profile, rng, fs_hz, p_cfg)
                for seg in real_segs
            ]
            xr, y, s, m = window_segments(v_segs, window_size=win_size, stride=stride)
            vx_raw_list.append(xr)
            vy_list.append(y)
            vsid_list.append(s)
            vm_list.append(m)

            virtual_profiles_meta[str(virtual_sid)] = {
                "source_real_subject": int(real_sid),
                "speed_scale": profile["speed_scale"],
                "amp_scale": profile["amp_scale"],
                "euler_deg_wrist_chest_ankle": profile["euler_deg"],
                "n_windows": int(len(y)),
            }

    X_raw_virt = np.concatenate(vx_raw_list, axis=0)
    y_virt = np.concatenate(vy_list, axis=0)
    sid_virt = np.concatenate(vsid_list, axis=0)
    m_virt = np.concatenate(vm_list, axis=0)
    X_virt = scale_windows(X_raw_virt, scaler_mean, scaler_std)

    # Concatenate with the 6 real baseline training subjects
    base = np.load(f"{out_dir}/train_baseline_6subj.npz")
    X_comb = np.concatenate([base["X"], X_virt], axis=0)
    X_raw_comb = np.concatenate([base["X_raw"], X_raw_virt], axis=0)
    y_comb = np.concatenate([base["y"], y_virt], axis=0)
    sid_comb = np.concatenate([base["subject_id"], sid_virt], axis=0)
    m_comb = np.concatenate([base["missing_mask"], m_virt], axis=0)

    saved = save_dataset_npz(
        f"{out_dir}/train_physics_30subj.npz",
        X_comb,
        X_raw_comb,
        y_comb,
        sid_comb,
        m_comb,
    )
    unique_sids = sorted(int(x) for x in np.unique(sid_comb))
    print(
        f"Saved {saved} | total N={len(y_comb)} (real={len(base['y'])}, virtual={len(y_virt)}) | "
        f"subjects={len(unique_sids)} ({unique_sids[0]}..{unique_sids[-1]})"
    )

    meta["datasets"]["train_physics_30subj"] = {
        "n": int(len(y_comb)),
        "n_real": int(len(base["y"])),
        "n_virtual": int(len(y_virt)),
        "subjects": unique_sids,
        "missing_rate": float(m_comb.mean()),
        "class_counts": {str(i): int((y_comb == i).sum()) for i in range(12)},
        "virtual_profiles": virtual_profiles_meta,
    }
    save_meta(meta, meta_path)


if __name__ == "__main__":
    main()
