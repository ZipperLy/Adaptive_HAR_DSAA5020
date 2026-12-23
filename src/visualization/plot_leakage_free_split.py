"""Script 1: Visualize Leakage-Free Split vs. naive window-level leakage & train-only scaling."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.common import (
    CHANNEL_NAMES,
    assert_adaptivehar_env,
    load_config,
    load_meta,
    load_subject_segments,
    resolve_project_path,
)

plt.style.use("seaborn-v0_8-whitegrid")


def _compute_naive_overlap_leakage(cfg: dict, seed: int = 42) -> tuple[float, float, int]:
    """Compute % of test windows sharing >=50% identical samples with an adjacent train window."""
    win_size = int(cfg["window_size"])
    stride = int(cfg["window_stride"])
    raw_dir = cfg["raw_data_dir"]

    # Record contiguous segment window counts across all 9 subjects
    seg_win_counts = []
    for sid in cfg["subjects"]:
        segs = load_subject_segments(raw_dir, int(sid), cfg)
        for seg in segs:
            length = seg["signal"].shape[0]
            if length >= win_size:
                n_w = (length - win_size) // stride + 1
                seg_win_counts.append(n_w)

    total_windows = sum(seg_win_counts)
    # Assign global window IDs and track adjacency within each continuous segment
    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_windows)
    n_train = int(round(total_windows * (9027 / total_windows)))
    n_val = int(round(total_windows * (1932 / total_windows)))

    split_assign = np.empty(total_windows, dtype=np.int8)  # 0=train, 1=val, 2=test
    split_assign[perm[:n_train]] = 0
    split_assign[perm[n_train : n_train + n_val]] = 1
    split_assign[perm[n_train + n_val :]] = 2

    leaked_test = 0
    total_test = 0
    cursor = 0
    for n_w in seg_win_counts:
        seg_splits = split_assign[cursor : cursor + n_w]
        for i in range(n_w):
            if seg_splits[i] == 2:  # Test window
                total_test += 1
                has_left_train = i > 0 and seg_splits[i - 1] == 0
                has_right_train = i + 1 < n_w and seg_splits[i + 1] == 0
                if has_left_train or has_right_train:
                    leaked_test += 1
        cursor += n_w

    naive_leak_pct = 100.0 * leaked_test / max(total_test, 1)
    return naive_leak_pct, 0.0, total_windows


def main() -> None:
    assert_adaptivehar_env()
    cfg = load_config()
    out_dir = cfg["output_dir"]
    meta = load_meta(f"{out_dir}/meta.json")

    tr = np.load(resolve_project_path(f"{out_dir}/train_baseline_6subj.npz"))
    va = np.load(resolve_project_path(f"{out_dir}/val_clean.npz"))
    te = np.load(resolve_project_path(f"{out_dir}/test_clean.npz"))

    naive_leak_pct, audited_leak_pct, total_windows = _compute_naive_overlap_leakage(
        cfg, seed=int(cfg["seed"])
    )

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))

    # --- Panel A: Temporal Window-Overlap Leakage Rate ---
    ax = axes[0]
    labels_a = ["Naive Random\nWindow Split", "Audited Subject-Wise\nSplit (6 / 1 / 2)"]
    vals_a = [naive_leak_pct, audited_leak_pct]
    colors_a = ["#d62728", "#2ca02c"]
    bars = ax.bar(labels_a, vals_a, color=colors_a, width=0.52, edgecolor="black", linewidth=0.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Test Windows Overlapping Train (%)", fontsize=10.5)
    ax.set_title("A. Sliding-Window Temporal Leakage (Stride 64 / 128)", fontsize=11.5, fontweight="bold")
    for bar, v in zip(bars, vals_a):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 2.5,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
        )
    ax.annotate(
        f"50% sample overlap\nacross {total_windows:,} windows",
        xy=(0, naive_leak_pct * 0.55),
        xytext=(0.35, 62),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1),
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="#d62728", lw=0.8),
    )

    # --- Panel B: Audited 6/1/2 Split Class Coverage ---
    ax = axes[1]
    x_cls = np.arange(12)
    act_short = [meta["label_names"][str(i)] for i in range(12)]
    tr_cnt = np.array([(tr["y"] == i).sum() for i in range(12)])
    va_cnt = np.array([(va["y"] == i).sum() for i in range(12)])
    te_cnt = np.array([(te["y"] == i).sum() for i in range(12)])

    w = 0.27
    ax.bar(x_cls - w, tr_cnt, width=w, label=f"Train (6 subj, N={len(tr['y']):,})", color="#1f77b4")
    ax.bar(x_cls, va_cnt, width=w, label=f"Val (1 subj, N={len(va['y']):,})", color="#ff7f0e")
    ax.bar(x_cls + w, te_cnt, width=w, label=f"Test (2 subj, N={len(te['y']):,})", color="#2ca02c")
    ax.set_xticks(x_cls)
    ax.set_xticklabels(act_short, rotation=38, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1420)
    ax.set_ylabel("Window Count (128 steps @ 50 Hz)", fontsize=10.5)
    ax.set_title("B. Audited 6/1/2 Split: 12/12 Class Coverage", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # --- Panel C: Train-Only StandardScaler Shift on Val & Locked Test ---
    ax = axes[2]
    ch_idx = np.arange(18)
    tr_mean = tr["X"].mean(axis=(0, 2))
    va_mean = va["X"].mean(axis=(0, 2))
    te_mean = te["X"].mean(axis=(0, 2))
    va_std = va["X"].std(axis=(0, 2))
    te_std = te["X"].std(axis=(0, 2))

    ax.axhline(0.0, color="#1f77b4", linestyle="--", linewidth=1.6, label="Train Mean (0.000)")
    ax.plot(ch_idx, va_mean, marker="s", markersize=5, color="#ff7f0e", linewidth=1.7, label="Val Mean (S101)")
    ax.plot(ch_idx, te_mean, marker="o", markersize=5, color="#d62728", linewidth=1.7, label="Test Mean (S102, S108)")
    ax.fill_between(
        ch_idx,
        te_mean - 0.5 * te_std,
        te_mean + 0.5 * te_std,
        color="#d62728",
        alpha=0.12,
        label="Test ±0.5 SD Band",
    )
    ax.axvline(5.5, color="#666666", linestyle=":", linewidth=1.1)
    ax.axvline(11.5, color="#666666", linestyle=":", linewidth=1.1)
    ax.set_ylim(-1.32, 1.02)
    ax.text(2.5, 0.87, "Wrist (0:6)", ha="center", fontsize=8.5, fontweight="bold", color="#444444")
    ax.text(8.5, 0.87, "Chest (6:12)", ha="center", fontsize=8.5, fontweight="bold", color="#444444")
    ax.text(14.5, 0.87, "Ankle (12:18)", ha="center", fontsize=8.5, fontweight="bold", color="#444444")
    ax.set_xticks(ch_idx)
    ax.set_xticklabels([c.replace("_acc_", "_a_").replace("_gyro_", "_g_") for c in CHANNEL_NAMES], rotation=50, ha="right", fontsize=7.5)
    ax.set_ylabel("Standardized Units (Train-Only Scaler)", fontsize=10.5)
    ax.set_title("C. Train-Only StandardScaler: Unseen Split Offsets", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8, frameon=True, ncol=2)

    fig.suptitle(
        "Issue 1 — Leakage-Free Split: Subject-Wise 6/1/2 Partitioning Before Windowing & Train-Only Scaling",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = resolve_project_path(f"{cfg['figures_dir']}/issue1_leakage_free_split.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(
        f"Saved {out_path} | naive_overlap_leak={naive_leak_pct:.2f}% | "
        f"test_abs_mean_max={np.max(np.abs(te_mean)):.3f} SD | test_std_range=[{te_std.min():.2f}, {te_std.max():.2f}]"
    )


if __name__ == "__main__":
    main()
