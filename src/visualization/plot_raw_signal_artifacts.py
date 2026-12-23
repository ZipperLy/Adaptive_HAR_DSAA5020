"""Script 2: Visualize Raw PAMAP2 Signal Artifacts (id=0 transients, invalid orientation, NaN bursts, ±6g clipping)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.common import assert_adaptivehar_env, load_config, resolve_project_path

plt.style.use("seaborn-v0_8-whitegrid")

# 18 IMU channels (16g acc + gyro)
IMU18_COLS = [4, 5, 6, 10, 11, 12, 21, 22, 23, 27, 28, 29, 38, 39, 40, 44, 45, 46]
IMU18_NAMES = [
    "Wrist Acc X", "Wrist Acc Y", "Wrist Acc Z", "Wrist Gyro X", "Wrist Gyro Y", "Wrist Gyro Z",
    "Chest Acc X", "Chest Acc Y", "Chest Acc Z", "Chest Gyro X", "Chest Gyro Y", "Chest Gyro Z",
    "Ankle Acc X", "Ankle Acc Y", "Ankle Acc Z", "Ankle Gyro X", "Ankle Gyro Y", "Ankle Gyro Z",
]


def _find_contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return list of (start, end) slices where 1D bool mask is True."""
    padded = np.concatenate(([False], mask, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def main() -> None:
    assert_adaptivehar_env()
    cfg = load_config()
    raw_dir = Path(cfg["raw_data_dir"]) / "Protocol"
    subjects = [int(s) for s in cfg["subjects"]]

    subj_id0_pct = []
    subj_proto_pct = []
    total_rows = 0
    total_id0 = 0
    total_nan_bursts = 0
    max_nan_burst = 0
    total_clipped_rows = 0

    ori_s101: Optional[np.ndarray] = None
    ori_s102: Optional[np.ndarray] = None
    nan_snippet: Optional[Tuple[np.ndarray, np.ndarray, int, str, int, int]] = None
    clip_snippet: Optional[Tuple[np.ndarray, np.ndarray, int, str]] = None

    for sid in subjects:
        arr = pd.read_csv(
            raw_dir / f"subject{sid}.dat", sep=r"\s+", header=None, engine="c", dtype=np.float64
        ).to_numpy(dtype=np.float64)

        n = len(arr)
        n_id0 = int((arr[:, 1] == 0).sum())
        total_rows += n
        total_id0 += n_id0
        subj_id0_pct.append(100.0 * n_id0 / n)
        subj_proto_pct.append(100.0 * (n - n_id0) / n)

        # Panel B snippets: 60s of Wrist orientation cols (16:20) from active segments
        proto_idx = np.flatnonzero(arr[:, 1] > 0)
        if sid == 101 and ori_s101 is None:
            s0 = proto_idx[min(2000, len(proto_idx) - 6001)]
            ori_s101 = arr[s0 : s0 + 6000, 16:20]
        if sid == 102 and ori_s102 is None:
            s0 = proto_idx[min(2000, len(proto_idx) - 6001)]
            ori_s102 = arr[s0 : s0 + 6000, 16:20]

        # Panel C: scan NaN bursts in 18 IMU channels during protocol rows
        imu = arr[:, IMU18_COLS]
        is_proto = arr[:, 1] > 0
        for c in range(18):
            burst_mask = (~np.isfinite(imu[:, c])) & is_proto
            for s, e in _find_contiguous_runs(burst_mask):
                blen = e - s
                total_nan_bursts += 1
                if blen > max_nan_burst:
                    max_nan_burst = blen
                if nan_snippet is None and 15 <= blen <= 55 and s > 150 and e + 150 < n:
                    pad_s, pad_e = s - 100, e + 100
                    seg = imu[pad_s:pad_e, c]
                    # Ensure surrounding samples are mostly valid and active
                    if np.isfinite(seg[:80]).all() and np.isfinite(seg[-80:]).all() and np.nanstd(seg) > 0.5:
                        nan_snippet = (
                            seg.copy(),
                            ~np.isfinite(seg),
                            sid,
                            IMU18_NAMES[c],
                            s - pad_s,
                            e - pad_s,
                        )

        # Panel D: count >6g clipping rows in ankle acc & pick clearest snippet
        a16 = arr[:, [38, 39, 40]]
        a6 = arr[:, [41, 42, 43]]
        valid_acc = np.isfinite(a16).all(axis=1) & np.isfinite(a6).all(axis=1) & is_proto
        over_6g = valid_acc & (np.abs(a16) > 6.0 * 9.81).any(axis=1)
        total_clipped_rows += int(over_6g.sum())

        if clip_snippet is None and sid in (101, 105, 106, 108):
            # Look for Running (id=5) or Rope jumping (id=24) window with high peak > 100 m/s^2
            high_idx = np.flatnonzero(valid_acc & (np.abs(a16) > 105.0).any(axis=1))
            if len(high_idx) > 0:
                center = int(high_idx[min(len(high_idx) // 3, len(high_idx) - 1)])
                ws = max(0, center - 125)
                we = min(n, ws + 250)  # 2.5s @ 100 Hz
                axis_idx = int(np.argmax(np.nanmax(np.abs(a16[ws:we]), axis=0)))
                if np.isfinite(a16[ws:we, axis_idx]).all() and np.isfinite(a6[ws:we, axis_idx]).all():
                    act_id = int(arr[center, 1])
                    clip_snippet = (
                        a16[ws:we, axis_idx].copy(),
                        a6[ws:we, axis_idx].copy(),
                        sid,
                        f"Ankle Acc {'XYZ'[axis_idx]} (Act {act_id})",
                    )

    avg_id0_pct = 100.0 * total_id0 / total_rows

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5))

    # --- Panel A: Unlabeled Transients (id=0) ---
    ax = axes[0, 0]
    x_s = np.arange(len(subjects))
    ax.bar(x_s, subj_proto_pct, label="Valid Protocol Activities", color="#4c72b0", width=0.62)
    ax.bar(
        x_s,
        subj_id0_pct,
        bottom=subj_proto_pct,
        label="Unlabeled Transient (activity_id = 0)",
        color="#dd8452",
        width=0.62,
    )
    ax.axhline(100.0 - avg_id0_pct, color="#c44e52", linestyle="--", linewidth=1.6, label=f"Mean Transient Share ({avg_id0_pct:.1f}%)")
    for i, (p_val, z_val) in enumerate(zip(subj_proto_pct, subj_id0_pct)):
        ax.text(i, p_val + z_val / 2.0, f"{z_val:.1f}%", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels([f"S{s}" for s in subjects], fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Raw 100 Hz Samples (%)", fontsize=10.5)
    ax.set_title(f"A. Unlabeled Transient Rows (id=0): {avg_id0_pct:.1f}% of {total_rows/1e6:.2f}M Rows", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    # --- Panel B: Invalid Orientation Columns ---
    ax = axes[0, 1]
    t_ori = np.arange(len(ori_s101)) / 100.0
    ax.plot(t_ori, ori_s101[:, 0], color="#1f77b4", linewidth=2.0, label="S101 Wrist Quat q0 (Frozen = 1.0)")
    ax.plot(t_ori, ori_s101[:, 1], color="#17becf", linewidth=1.6, linestyle="--", label="S101 Wrist Quat q1..q3 (Frozen = 0.0)")
    ax.plot(t_ori, ori_s102[:, 0], color="#d62728", linewidth=1.4, alpha=0.85, label="S102 Wrist Quat q0 (Uncalibrated Drift)")
    ax.plot(t_ori, ori_s102[:, 1], color="#ff7f0e", linewidth=1.2, alpha=0.8, label="S102 Wrist Quat q1 (Uncalibrated)")
    ax.set_xlabel("Recording Time Snippet (seconds @ 100 Hz)", fontsize=10)
    ax.set_ylabel("Raw Orientation Value (cols 16–19)", fontsize=10.5)
    ax.set_title("B. Invalid Orientation Columns (Dropped per PAMAP2 Protocol)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="center right", fontsize=8.3, frameon=True)

    # --- Panel C: Real Wireless NaN Burst ---
    ax = axes[1, 0]
    assert nan_snippet is not None, "Failed to locate real NaN burst snippet"
    seg, m_seg, b_sid, b_ch, b_start, b_end = nan_snippet
    t_nan = np.arange(len(seg)) / 100.0
    idx_all = np.arange(len(seg))
    valid_idx = np.flatnonzero(~m_seg)
    seg_interp = np.interp(idx_all, valid_idx, seg[valid_idx])

    ax.plot(t_nan, seg_interp, color="#2ca02c", linestyle="--", linewidth=1.8, label="Linear Interpolation (Post-Mask)")
    ax.plot(t_nan, seg, color="#1f77b4", linewidth=2.0, label=f"Observed Raw Signal (S{b_sid} {b_ch})")
    ax.axvspan(b_start / 100.0, (b_end - 1) / 100.0, color="#d62728", alpha=0.22, label=f"Wireless NaN Burst ({b_end - b_start} samples = {(b_end - b_start)*10} ms)")
    y_lo, y_hi = float(np.nanmin(seg)), float(np.nanmax(seg))
    ax.set_ylim(y_lo - 0.15, y_hi + 0.75 * max(y_hi - y_lo, 0.5) * 0.45)
    ax.set_xlabel("Local Window Time (seconds @ 100 Hz)", fontsize=10)
    ax.set_ylabel("Raw Sensor Reading", fontsize=10.5)
    ax.set_title(
        f"C. Wireless NaN Bursts ({total_nan_bursts} total bursts, max={max_nan_burst} samples)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    # --- Panel D: ±6g Accelerometer Clipping Risk ---
    ax = axes[1, 1]
    assert clip_snippet is not None, "Failed to locate ±6g clipping snippet"
    s16, s6, c_sid, c_desc = clip_snippet
    t_clip = np.arange(len(s16)) / 100.0
    g6_bound = 6.0 * 9.81
    ax.plot(t_clip, s16, color="#1f77b4", linewidth=1.8, label="±16g Accelerometer (Unclipped)")
    ax.plot(t_clip, s6, color="#d62728", linestyle="--", linewidth=1.7, label="±6g Accelerometer (Saturated Clipping)")
    ax.axhline(g6_bound, color="#7f7f7f", linestyle=":", linewidth=1.3, label="±6g Physical Limit (±58.86 m/s²)")
    ax.axhline(-g6_bound, color="#7f7f7f", linestyle=":", linewidth=1.3)
    ax.fill_between(t_clip, g6_bound, np.maximum(s16, g6_bound), color="#d62728", alpha=0.18, label="Clipped Signal Energy")
    ax.fill_between(t_clip, -g6_bound, np.minimum(s16, -g6_bound), color="#d62728", alpha=0.18)
    ax.set_xlabel("Local Window Time (seconds @ 100 Hz)", fontsize=10)
    ax.set_ylabel("Acceleration (m/s²)", fontsize=10.5)
    ax.set_title(
        f"D. ±6g Clipping Risk: S{c_sid} {c_desc} ({total_clipped_rows:,} >6g rows)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Issue 2 — Raw Signal Artifacts in UCI PAMAP2: Transients, Invalid Quaternions, NaN Bursts & ±6g Clipping",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = resolve_project_path(f"{cfg['figures_dir']}/issue2_raw_signal_artifacts.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(
        f"Saved {out_path} | id0={avg_id0_pct:.2f}% | bursts={total_nan_bursts} (max={max_nan_burst}) | "
        f"clipped_rows={total_clipped_rows}"
    )


if __name__ == "__main__":
    main()
