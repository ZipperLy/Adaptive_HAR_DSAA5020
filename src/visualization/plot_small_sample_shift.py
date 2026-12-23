"""Script 3: Visualize Small-Sample Shift (incomplete coverage & inter-subject covariate shift)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, wasserstein_distance

from src.data.common import assert_adaptivehar_env, load_config, load_meta, resolve_project_path

plt.style.use("seaborn-v0_8-whitegrid")


def _ankle_dynamic_rms(X_raw: np.ndarray) -> np.ndarray:
    """Compute per-window dynamic RMS (m/s^2) of Ankle Acc (12:15) after gravity mean removal."""
    acc = X_raw[:, 12:15, :]
    dyn = acc - acc.mean(axis=2, keepdims=True)
    mag = np.linalg.norm(dyn, axis=1)  # [N, 128]
    return np.sqrt(np.mean(mag ** 2, axis=1))


def _mean_channel_wasserstein(A: np.ndarray, B: np.ndarray) -> float:
    """Mean 1D Wasserstein distance across 18 channels using per-window channel means/stds."""
    # Flatten [N, 18, T] -> [N*T, 18] per channel distribution comparison
    dists = [wasserstein_distance(A[:, c, :].ravel(), B[:, c, :].ravel()) for c in range(18)]
    return float(np.mean(dists))


def main() -> None:
    assert_adaptivehar_env()
    cfg = load_config()
    out_dir = cfg["output_dir"]
    meta = load_meta(f"{out_dir}/meta.json")

    tr = np.load(resolve_project_path(f"{out_dir}/train_baseline_6subj.npz"))
    va = np.load(resolve_project_path(f"{out_dir}/val_clean.npz"))
    te = np.load(resolve_project_path(f"{out_dir}/test_clean.npz"))

    win_counts = meta["audit"]["window_counts"]
    subjects = sorted(int(s) for s in win_counts.keys())
    split = meta["split"]
    role_map = {}
    for s in split["train_subjects"]:
        role_map[int(s)] = "Train"
    for s in split["val_subjects"]:
        role_map[int(s)] = "Val"
    for s in split["test_subjects"]:
        role_map[int(s)] = "Locked Test"

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0))

    # --- Panel A: Incomplete Per-Subject Coverage ---
    ax = axes[0]
    totals = [sum(win_counts[str(s)].values()) for s in subjects]
    covs = [sum(1 for v in win_counts[str(s)].values() if v > 0) for s in subjects]
    role_colors = {"Train": "#1f77b4", "Val": "#ff7f0e", "Locked Test": "#2ca02c"}
    y_pos = np.arange(len(subjects))

    bars = ax.barh(
        y_pos,
        totals,
        color=[role_colors[role_map[s]] for s in subjects],
        edgecolor="black",
        linewidth=0.7,
        height=0.65,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"S{s} ({role_map[s]})" for s in subjects], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(totals) * 1.48)
    ax.set_xlabel("Total Protocol Windows (128 steps, stride 64)", fontsize=10)
    ax.set_title("A. Incomplete Coverage (Only 5 Full-Class Subj)", fontsize=11.5, fontweight="bold")
    for bar, tot, cov in zip(bars, totals, covs):
        tag = f"{tot:,} ({cov}/12)" + ("  [INCOMPLETE]" if cov < 12 else "")
        color_txt = "#d62728" if cov < 12 else "#222222"
        weight_txt = "bold" if cov < 12 else "normal"
        ax.text(
            tot + 35,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            fontsize=8.3,
            color=color_txt,
            fontweight=weight_txt,
        )

    # --- Panel B: Walking Ankle Acc Dynamic RMS Histogram + KDE Across Subjects ---
    ax = axes[1]
    walk_lbl = 3  # Walking
    all_X_raw = np.concatenate([tr["X_raw"], va["X_raw"], te["X_raw"]], axis=0)
    all_y = np.concatenate([tr["y"], va["y"], te["y"]], axis=0)
    all_sid = np.concatenate([tr["subject_id"], va["subject_id"], te["subject_id"]], axis=0)

    walk_mask = all_y == walk_lbl
    rms_all = _ankle_dynamic_rms(all_X_raw[walk_mask])
    sid_walk = all_sid[walk_mask]
    x_grid = np.linspace(max(0.0, rms_all.min() - 0.5), rms_all.max() + 0.5, 300)

    # Plot representative Train subjects individually + Val (S101) + Test (S102, S108)
    focus_specs = [
        (103, "S103 (Train)", "#6baed6", ":"),
        (105, "S105 (Train)", "#2171b5", "--"),
        (107, "S107 (Train)", "#084594", "-."),
        (101, "S101 (Val)", "#ff7f0e", "-"),
        (102, "S102 (Test)", "#d62728", "-"),
        (108, "S108 (Test)", "#9467bd", "-"),
    ]
    for s, lbl, col, ls in focus_specs:
        vals = rms_all[sid_walk == s]
        ax.hist(vals, bins=18, density=True, alpha=0.14, color=col)
        kde = gaussian_kde(vals)
        ax.plot(x_grid, kde(x_grid), color=col, linestyle=ls, linewidth=2.1, label=f"{lbl} (μ={vals.mean():.2f})")

    ax.set_xlabel("Ankle Acc Dynamic RMS (m/s²) — Walking", fontsize=10)
    ax.set_ylabel("Density", fontsize=10.5)
    ax.set_title("B. Inter-Subject Covariate Shift (Same Activity: Walking)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # --- Panel C: Quantified Intra-Subject vs. Inter-Subject Wasserstein Shift ---
    ax = axes[2]
    rng = np.random.default_rng(int(cfg["seed"]))
    intra_shifts, train_val_shifts, train_test_shifts = [], [], []
    act_labels = [meta["label_names"][str(c)] for c in range(12)]

    for c in range(12):
        x_tr_c = tr["X"][tr["y"] == c]
        x_va_c = va["X"][va["y"] == c]
        x_te_c = te["X"][te["y"] == c]

        # Intra-subject baseline: 50/50 split inside Val (S101) or largest train subject
        sid_tr_c = tr["subject_id"][tr["y"] == c]
        uniq_s, cnt_s = np.unique(sid_tr_c, return_counts=True)
        largest_s = uniq_s[np.argmax(cnt_s)]
        x_same = x_tr_c[sid_tr_c == largest_s]
        perm = rng.permutation(len(x_same))
        half = len(x_same) // 2
        w_intra = _mean_channel_wasserstein(x_same[perm[:half]], x_same[perm[half:]]) if half >= 5 else 0.05

        w_tr_va = _mean_channel_wasserstein(x_tr_c, x_va_c)
        w_tr_te = _mean_channel_wasserstein(x_tr_c, x_te_c)

        intra_shifts.append(w_intra)
        train_val_shifts.append(w_tr_va)
        train_test_shifts.append(w_tr_te)

    x_c = np.arange(12)
    bw = 0.27
    ax.bar(x_c - bw, intra_shifts, width=bw, label="Intra-Subject 50/50 Baseline", color="#7f7f7f")
    ax.bar(x_c, train_val_shifts, width=bw, label="Inter-Subject: Train → Val", color="#ff7f0e")
    ax.bar(x_c + bw, train_test_shifts, width=bw, label="Inter-Subject: Train → Test", color="#d62728")
    ax.set_xticks(x_c)
    ax.set_xticklabels(act_labels, rotation=40, ha="right", fontsize=8.5)
    ax.set_ylabel("Mean 18-Ch Wasserstein Distance (SD units)", fontsize=10)
    ax.set_title("C. Intra- vs. Inter-Subject Covariate Shift (All 12 Classes)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    ratio_va = np.mean(train_val_shifts) / max(np.mean(intra_shifts), 1e-6)
    ratio_te = np.mean(train_test_shifts) / max(np.mean(intra_shifts), 1e-6)
    ax.annotate(
        f"Avg Inter-Subject Shift:\n• Train→Val: {ratio_va:.1f}× Intra\n• Train→Test: {ratio_te:.1f}× Intra",
        xy=(0.03, 0.72),
        xycoords="axes fraction",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff8f0", ec="#d62728", lw=0.8),
    )

    fig.suptitle(
        "Issue 3 — Small-Sample Covariate Shift: Incomplete Subject Coverage & Only 6 Real Training Subjects",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = resolve_project_path(f"{cfg['figures_dir']}/issue3_small_sample_shift.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(
        f"Saved {out_path} | mean_intra={np.mean(intra_shifts):.3f} | "
        f"mean_tr_va={np.mean(train_val_shifts):.3f} ({ratio_va:.1f}x) | "
        f"mean_tr_te={np.mean(train_test_shifts):.3f} ({ratio_te:.1f}x)"
    )


if __name__ == "__main__":
    main()
