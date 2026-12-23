"""Generate unified Part 2 summary tables, Part 3 handoff manifest, and v2 figures."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT_V2 = ROOT / "outputs_v2"
OUT_V1 = ROOT / "outputs"
FIG_DIR = ROOT / "figures_v2"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ("baseline", "physics", "diffusion")
SPLIT_TITLES = {
    "baseline": "Baseline (6 Real Subj, 9K)",
    "physics": "Physics-Aug (30 Subj, 45K)",
    "diffusion": "Diffusion-Aug (30 Subj, 45K)",
}
CASES = (
    "clean",
    "gaussian_noise_mild",
    "gaussian_noise_mid",
    "gaussian_noise_severe",
    "missing_burst_mild",
    "missing_burst_mid",
    "missing_burst_severe",
    "sensor_failure_mild",
    "sensor_failure_mid",
    "sensor_failure_severe",
)
LABEL_NAMES = [
    "Lying",
    "Sitting",
    "Standing",
    "Walking",
    "Running",
    "Cycling",
    "Nordic walking",
    "Asc. stairs",
    "Desc. stairs",
    "Vacuuming",
    "Ironing",
    "Rope jumping",
]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 200,
    }
)


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mean_std(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def build_summary_and_manifest():
    summary_rows = []
    manifest = {
        "schema_version": "part2_v2_handoff",
        "input_layout": "NTC",
        "input_shape": [128, 18],
        "num_classes": 12,
        "stage_cut_layers": {
            "stage1_out": "block1_pool",
            "stage2_out": "block2_pool",
            "exits": ["exit1", "exit2", "exit3"],
        },
        "checkpoint_monitor": "val_loss",
        "start_from_epoch": 5,
        "splits": {},
    }

    experiment_codes = {
        "baseline": {"full_depth": "E1", "confidence_only": "E2", "quality_aware": "E3"},
        "physics": {"full_depth": "E4", "confidence_only": "E5", "quality_aware": "E6"},
        "diffusion": {"full_depth": "E7", "confidence_only": "E8", "quality_aware": "E9"},
    }

    for split in SPLITS:
        sdir = OUT_V2 / split
        sel = json.loads((sdir / "selection.json").read_text(encoding="utf-8"))
        sel_p = float(sel["selected_dropout_probability"])
        cfg = json.loads((sdir / "run_config.json").read_text(encoding="utf-8"))
        rows = load_csv(sdir / "metrics.csv")

        grouped = defaultdict(list)
        for r in rows:
            key = (r["model"], r["dropout_probability"], r["exit"], r["case"])
            grouped[key].append((float(r["macro_f1"]), float(r["accuracy"])))

        for (model, drop_p, exit_name, case), pairs in sorted(grouped.items()):
            f1_m, f1_s = mean_std([p[0] for p in pairs])
            acc_m, acc_s = mean_std([p[1] for p in pairs])
            summary_rows.append(
                {
                    "train_split": split,
                    "model": model,
                    "dropout_probability": drop_p,
                    "exit": exit_name,
                    "case": case,
                    "n_seeds": len(pairs),
                    "macro_f1_mean": round(f1_m, 6),
                    "macro_f1_std": round(f1_s, 6),
                    "accuracy_mean": round(acc_m, 6),
                    "accuracy_std": round(acc_s, 6),
                }
            )

        # Validation exit reference for Part 3
        val_rows = load_csv(sdir / "diagnostics" / "val_all_metrics.csv")
        val_ref = {}
        for m_name, p_target in (("liteattcnn", 0.0), ("liteattcnn_group_dropout", sel_p)):
            val_ref[m_name] = {}
            for vcase in ("clean", "sensor_failure_severe", "gaussian_noise_severe", "missing_burst_severe"):
                val_ref[m_name][vcase] = {}
                for ex in ("exit1", "exit2", "exit3"):
                    vals = [
                        float(r["macro_f1"])
                        for r in val_rows
                        if r["model"] == m_name
                        and abs(float(r["dropout_probability"]) - p_target) < 1e-6
                        and r["case"] == vcase
                        and r["exit"] == ex
                    ]
                    m_val, s_val = mean_std(vals)
                    val_ref[m_name][vcase][ex] = {"mean": round(m_val, 4), "std": round(s_val, 4)}

        p_tag = f"p{sel_p:.2f}".replace(".", "")
        manifest["splits"][split] = {
            "train_dataset": cfg["train_dataset"],
            "n_train_windows": cfg["n_train_windows"],
            "experiment_matrix_slots": experiment_codes[split],
            "selected_dropout_probability": sel_p,
            "baseline_checkpoints": [
                f"outputs_v2/{split}/models/seed{s}_p000.keras" for s in cfg["seeds"]
            ],
            "group_dropout_checkpoints": [
                f"outputs_v2/{split}/models/seed{s}_{p_tag}.keras" for s in cfg["seeds"]
            ],
            "metrics_csv": f"outputs_v2/{split}/metrics.csv",
            "val_all_metrics_csv": f"outputs_v2/{split}/diagnostics/val_all_metrics.csv",
            "validation_exit_macro_f1": val_ref,
        }

    # Optional compound robustness ablation (Physics + Group Dropout p=0.65 + Active-Channel Jitter 0.30)
    comp_dir = OUT_V2 / "physics_compound"
    if (comp_dir / "metrics.csv").is_file():
        comp_cfg = json.loads((comp_dir / "run_config.json").read_text(encoding="utf-8"))
        comp_rows = load_csv(comp_dir / "metrics.csv")
        comp_grouped = defaultdict(list)
        for r in comp_rows:
            key = (r["model"], r["dropout_probability"], r["exit"], r["case"])
            comp_grouped[key].append((float(r["macro_f1"]), float(r["accuracy"])))
        for (model, drop_p, exit_name, case), pairs in sorted(comp_grouped.items()):
            f1_m, f1_s = mean_std([p[0] for p in pairs])
            acc_m, acc_s = mean_std([p[1] for p in pairs])
            summary_rows.append(
                {
                    "train_split": "physics_compound",
                    "model": model,
                    "dropout_probability": drop_p,
                    "exit": exit_name,
                    "case": case,
                    "n_seeds": len(pairs),
                    "macro_f1_mean": round(f1_m, 6),
                    "macro_f1_std": round(f1_s, 6),
                    "accuracy_mean": round(acc_m, 6),
                    "accuracy_std": round(acc_s, 6),
                }
            )

        comp_val_rows = load_csv(comp_dir / "diagnostics" / "val_all_metrics.csv")
        comp_val_ref = {}
        for vcase in ("clean", "sensor_failure_severe", "gaussian_noise_severe", "missing_burst_severe"):
            comp_val_ref[vcase] = {}
            for ex in ("exit1", "exit2", "exit3"):
                vals = [
                    float(r["macro_f1"])
                    for r in comp_val_rows
                    if r["case"] == vcase and r["exit"] == ex
                ]
                m_val, s_val = mean_std(vals)
                comp_val_ref[vcase][ex] = {"mean": round(m_val, 4), "std": round(s_val, 4)}

        manifest["compound_robust_ablation"] = {
            "train_split": "physics",
            "train_dataset": comp_cfg["train_dataset"],
            "dropout_probability": float(comp_cfg["fixed_dropout"]),
            "noise_jitter_std": float(comp_cfg["noise_jitter_std"]),
            "checkpoints": [
                f"outputs_v2/physics_compound/models/seed{s}_p065_j030.keras"
                for s in comp_cfg["seeds"]
            ],
            "metrics_csv": "outputs_v2/physics_compound/metrics.csv",
            "val_all_metrics_csv": "outputs_v2/physics_compound/diagnostics/val_all_metrics.csv",
            "validation_exit_macro_f1": comp_val_ref,
        }

    with (OUT_V2 / "summary_matrix.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    (OUT_V2 / "part3_handoff_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(summary_rows)} rows to {OUT_V2 / 'summary_matrix.csv'}")
    print(f"Wrote {OUT_V2 / 'part3_handoff_manifest.json'}")


def plot_fig1_matrix_sensor_failure():
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=True)
    x_labels = ["Clean", "Zero\nMild", "Zero\nMid", "Zero\nSevere", "Flatline\nSevere"]
    x = np.arange(len(x_labels))
    styles = {
        "random_forest": ("Random Forest (Ref)", "#64748b", "s", "--"),
        "liteattcnn": ("LiteAttCNN (p=0.0)", "#2563eb", "o", "-"),
        "liteattcnn_group_dropout": ("LiteAttCNN + GroupDrop", "#dc2626", "^", "-"),
    }

    for ax, split in zip(axes, SPLITS):
        sdir = OUT_V2 / split
        sel_p = float(json.loads((sdir / "selection.json").read_text())["selected_dropout_probability"])
        flat_rows = load_csv(sdir / "diagnostics" / "flatline_generalization.csv")
        case_keys = [
            "clean",
            "sensor_failure_zero_mild",
            "sensor_failure_zero_mid",
            "sensor_failure_zero_severe",
            "sensor_failure_flatline_severe",
        ]

        for model_key, (label, color, marker, ls) in styles.items():
            means, stds = [], []
            for ck in case_keys:
                vals = [
                    float(r["macro_f1"])
                    for r in flat_rows
                    if r["case"] == ck
                    and r["model"] == model_key
                    and r["exit"] in ("full", "exit3")
                    and (
                        model_key == "random_forest"
                        or abs(float(r["dropout_probability"]) - (0.0 if model_key == "liteattcnn" else sel_p)) < 1e-6
                    )
                ]
                m, s = mean_std(vals)
                means.append(m)
                stds.append(s)
            disp_label = f"{label} (p={sel_p:.2f})" if model_key == "liteattcnn_group_dropout" else label
            ax.errorbar(
                x,
                means,
                yerr=stds,
                label=disp_label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.0,
                markersize=6.5,
                capsize=3.5,
            )

            # Annotate severe zero failure score
            if model_key in ("liteattcnn", "liteattcnn_group_dropout"):
                offset = 0.032 if model_key == "liteattcnn_group_dropout" else -0.055
                ax.annotate(
                    f"{means[3]:.3f}",
                    (x[3], means[3]),
                    textcoords="offset points",
                    xytext=(0, 10 if offset > 0 else -19),
                    ha="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=color,
                )

        # Delta annotation at severe zero
        base_sf = mean_std(
            [
                float(r["macro_f1"])
                for r in flat_rows
                if r["case"] == "sensor_failure_zero_severe" and r["model"] == "liteattcnn" and r["exit"] == "exit3"
            ]
        )[0]
        drop_sf = mean_std(
            [
                float(r["macro_f1"])
                for r in flat_rows
                if r["case"] == "sensor_failure_zero_severe"
                and r["model"] == "liteattcnn_group_dropout"
                and abs(float(r["dropout_probability"]) - sel_p) < 1e-6
                and r["exit"] == "exit3"
            ]
        )[0]
        ax.text(
            0.03,
            0.05,
            f"Severe Zero Gain: +{(drop_sf - base_sf) * 100:.1f} pp",
            transform=ax.transAxes,
            fontsize=8.8,
            fontweight="bold",
            color="#991b1b",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef2f2", edgecolor="#fca5a5"),
        )
        ax.set_title(SPLIT_TITLES[split])
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.8)
        ax.set_ylim(0.15, 0.96)
        ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    axes[0].set_ylabel("Test Macro-F1 (Exit 3 / RF, 3-Seed Mean ± Std)")
    fig.suptitle(
        "Sensor-Failure Robustness Across All 3 Training Datasets (Held-Out Subjects 102 & 108)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig1_matrix_sensor_failure.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2_per_imu_heatmap():
    rows = load_csv(OUT_V2 / "physics" / "diagnostics" / "per_imu_failure.csv")
    sel_p = float(json.loads((OUT_V2 / "physics" / "selection.json").read_text())["selected_dropout_probability"])
    col_cases = ["clean", "fail_wrist_zero", "fail_chest_zero", "fail_ankle_zero"]
    col_labels = ["Clean", "Wrist Fail\n(ch 0:6 = 0)", "Chest Fail\n(ch 6:12 = 0)", "Ankle Fail\n(ch 12:18 = 0)"]

    def get_matrix(model_name, target_p):
        mat = np.zeros((12, len(col_cases)), dtype=float)
        for j, ck in enumerate(col_cases):
            subset = [
                r
                for r in rows
                if r["case"] == ck
                and r["model"] == model_name
                and r["exit"] == "exit3"
                and abs(float(r["dropout_probability"]) - target_p) < 1e-6
            ]
            for i in range(12):
                mat[i, j] = float(np.mean([float(r[f"f1_{i}"]) for r in subset]))
        return mat

    base_mat = get_matrix("liteattcnn", 0.0)
    drop_mat = get_matrix("liteattcnn_group_dropout", sel_p)
    delta_mat = drop_mat - base_mat

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.6), sharey=True)
    im0 = axes[0].imshow(base_mat, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
    im1 = axes[1].imshow(drop_mat, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")

    for idx, (ax, mat, title) in enumerate(
        [
            (axes[0], base_mat, "Physics LiteAttCNN (p=0.0, Exit 3)"),
            (axes[1], drop_mat, f"Physics + Group Dropout (p={sel_p:.2f}, Exit 3)\n(Value / Δ vs p=0.0)"),
        ]
    ):
        macro_vals = mat.mean(axis=0)
        tick_labels = [f"{lbl}\n[Macro: {mv:.3f}]" for lbl, mv in zip(col_labels, macro_vals)]
        ax.set_title(title, pad=10)
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(tick_labels, fontsize=8.8)
        ax.set_yticks(np.arange(12))
        ax.set_yticklabels(LABEL_NAMES, fontsize=9.2)
        ax.grid(False)
        for i in range(12):
            for j in range(len(col_cases)):
                v = mat[i, j]
                txt_color = "white" if v > 0.60 else "#111827"
                if idx == 0:
                    text = f"{v:.2f}"
                else:
                    d = delta_mat[i, j]
                    text = f"{v:.2f}\n({d:+.2f})"
                ax.text(j, i, text, ha="center", va="center", color=txt_color, fontsize=8.0, fontweight="bold" if idx == 1 and delta_mat[i, j] >= 0.15 else "normal")

    cbar = fig.colorbar(im1, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Per-Class F1 Score (3-Seed Mean)")
    fig.suptitle(
        "Per-IMU Single-Sensor Failure Diagnosis by Activity Class (Physics Split, Test Subjects 102 & 108)",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.subplots_adjust(bottom=0.14, top=0.87, wspace=0.08)
    out = FIG_DIR / "fig2_per_imu_heatmap.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3_corruptions_and_exits():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9))

    # Left: Severe corruptions comparison across 3 splits (CNN p=0.0 vs Drop) + Physics RF
    regimes = ["clean", "missing_burst_severe", "sensor_failure_severe", "gaussian_noise_severe"]
    regime_labels = ["Clean", "Missing Burst\n(Severe)", "1-IMU Failure\n(Severe)", "Gaussian Noise\n(σ=1.0)"]
    x = np.arange(len(regimes))
    width = 0.12

    series = [
        ("baseline", "liteattcnn", "Base CNN", "#93c5fd"),
        ("baseline", "liteattcnn_group_dropout", "Base + Drop", "#2563eb"),
        ("diffusion", "liteattcnn", "Diff CNN", "#fdba74"),
        ("diffusion", "liteattcnn_group_dropout", "Diff + Drop", "#ea580c"),
        ("physics", "liteattcnn", "Phys CNN", "#86efac"),
        ("physics", "liteattcnn_group_dropout", "Phys + Drop", "#16a34a"),
    ]
    offsets = np.linspace(-2.5 * width, 2.5 * width, len(series))
    for off, (split, model, label, color) in zip(offsets, series):
        rows = load_csv(OUT_V2 / split / "metrics.csv")
        means, stds = [], []
        for ck in regimes:
            vals = [float(r["macro_f1"]) for r in rows if r["case"] == ck and r["model"] == model and r["exit"] == "exit3"]
            m, s = mean_std(vals)
            means.append(m)
            stds.append(s)
        ax1.bar(x + off, means, width, yerr=stds, label=label, color=color, capsize=2.0, edgecolor="white", linewidth=0.5)

    # Overlay Baseline RF horizontal ticks for reference
    b_rows = load_csv(OUT_V2 / "baseline" / "metrics.csv")
    rf_means = [
        mean_std([float(r["macro_f1"]) for r in b_rows if r["case"] == ck and r["model"] == "random_forest"])[0]
        for ck in regimes
    ]
    ax1.plot(x, rf_means, color="#1e293b", marker="D", linestyle="--", linewidth=1.6, markersize=5.5, label="Baseline RF (Ref)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regime_labels)
    ax1.set_ylabel("Test Macro-F1 (Exit 3 / RF)")
    ax1.set_ylim(0.15, 0.96)
    ax1.set_title("Cross-Regime Robustness Across All 3 Training Splits")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)

    # Right: Per-exit Macro-F1 (Exit 1/2/3) for Group Dropout models on Clean & Sensor Failure Severe
    exits = ["exit1", "exit2", "exit3"]
    ex_x = np.arange(3)
    split_colors = {"baseline": "#2563eb", "diffusion": "#ea580c", "physics": "#16a34a"}
    for split in SPLITS:
        rows = load_csv(OUT_V2 / split / "metrics.csv")
        for ck, ls, marker, suffix in (
            ("clean", "-", "o", "Clean"),
            ("sensor_failure_severe", "--", "^", "SF-Severe"),
        ):
            means, stds = [], []
            for ex in exits:
                vals = [
                    float(r["macro_f1"])
                    for r in rows
                    if r["case"] == ck and r["model"] == "liteattcnn_group_dropout" and r["exit"] == ex
                ]
                m, s = mean_std(vals)
                means.append(m)
                stds.append(s)
            ax2.errorbar(
                ex_x,
                means,
                yerr=stds,
                label=f"{split.capitalize()} Drop ({suffix})",
                color=split_colors[split],
                linestyle=ls,
                marker=marker,
                linewidth=2.0,
                markersize=6.0,
                capsize=3.0,
            )

    ax2.set_xticks(ex_x)
    ax2.set_xticklabels(["Exit 1\n(~38% MACs)", "Exit 2\n(~59% MACs)", "Exit 3\n(100% MACs)"])
    ax2.set_ylabel("Test Macro-F1 (Group Dropout, 3-Seed Mean ± Std)")
    ax2.set_ylim(0.40, 0.78)
    ax2.set_title("Per-Exit Performance Profile (Handoff Insight for Part 3)")
    ax2.legend(loc="lower right", ncol=2, fontsize=7.8, frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig3_corruptions_and_exits.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_val_loss_fix_ablation():
    v1_rows = load_csv(OUT_V1 / "metrics.csv")
    v2_rows = load_csv(OUT_V2 / "baseline" / "metrics.csv")
    cases = ["clean", "gaussian_noise_mid", "gaussian_noise_severe", "missing_burst_severe", "sensor_failure_severe"]
    labels = ["Clean", "Noise\n(σ=0.5)", "Noise\n(σ=1.0)", "Burst\nSevere", "1-IMU Fail\nSevere"]
    x = np.arange(len(cases))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5), gridspec_kw={"width_ratios": [1.45, 1.0]})

    v1_m, v1_s, v2_m, v2_s = [], [], [], []
    for ck in cases:
        a1 = [float(r["macro_f1"]) for r in v1_rows if r["case"] == ck and r["model"] == "liteattcnn_group_dropout" and r["exit"] == "exit3"]
        a2 = [float(r["macro_f1"]) for r in v2_rows if r["case"] == ck and r["model"] == "liteattcnn_group_dropout" and r["exit"] == "exit3"]
        m1, s1 = mean_std(a1)
        m2, s2 = mean_std(a2)
        v1_m.append(m1); v1_s.append(s1)
        v2_m.append(m2); v2_s.append(s2)

    ax1.bar(x - w / 2, v1_m, w, yerr=v1_s, label="v1: monitor=val_exit3_acc (p=0.65)", color="#94a3b8", capsize=3.5)
    ax1.bar(x + w / 2, v2_m, w, yerr=v2_s, label="v2: monitor=val_loss, start_ep=5 (p=0.30)", color="#2563eb", capsize=3.5)
    for i in range(len(cases)):
        ax1.text(x[i] - w / 2, v1_m[i] + v1_s[i] + 0.015, f"{v1_m[i]:.3f}\n±{v1_s[i]:.3f}", ha="center", va="bottom", fontsize=7.5, color="#475569")
        ax1.text(x[i] + w / 2, v2_m[i] + v2_s[i] + 0.015, f"{v2_m[i]:.3f}\n±{v2_s[i]:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1d4ed8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Test Macro-F1 (Exit 3, 3-Seed Mean ± Std)")
    ax1.set_ylim(0.20, 0.78)
    ax1.set_title("Effect of Fixing Checkpoint Selection (Baseline 6-Subj)")
    ax1.legend(loc="upper right", fontsize=8.3, frameon=True)

    # Right: per-seed sensor_failure_severe stability (v1 vs v2)
    seeds = [42, 43, 44]
    s_x = np.arange(len(seeds))
    s_v1 = [float(r["macro_f1"]) for s in seeds for r in v1_rows if r["seed"] == str(s) and r["case"] == "sensor_failure_severe" and r["model"] == "liteattcnn_group_dropout" and r["exit"] == "exit3"]
    s_v2 = [float(r["macro_f1"]) for s in seeds for r in v2_rows if r["seed"] == str(s) and r["case"] == "sensor_failure_severe" and r["model"] == "liteattcnn_group_dropout" and r["exit"] == "exit3"]
    ax2.bar(s_x - w / 2, s_v1, w, label="v1 (s43 restored ep 3)", color="#94a3b8")
    ax2.bar(s_x + w / 2, s_v2, w, label="v2 (restored ep 15–25)", color="#2563eb")
    for i in range(3):
        ax2.text(s_x[i] - w / 2, s_v1[i] + 0.012, f"{s_v1[i]:.3f}", ha="center", fontsize=8.2, color="#475569")
        ax2.text(s_x[i] + w / 2, s_v2[i] + 0.012, f"{s_v2[i]:.3f}", ha="center", fontsize=8.2, fontweight="bold", color="#1d4ed8")
    ax2.annotate(
        "v1 restored ep 3\n(fixed in v2)",
        xy=(1 - w / 2, s_v1[1] + 0.032),
        xytext=(0.78, 0.615),
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=8.2,
        fontweight="bold",
        color="#dc2626",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef2f2", edgecolor="#fca5a5"),
    )
    ax2.set_xticks(s_x)
    ax2.set_xticklabels([f"Seed {s}" for s in seeds])
    ax2.set_ylabel("Sensor Failure Severe Macro-F1 (Exit 3)")
    ax2.set_ylim(0.25, 0.68)
    ax2.set_title("Per-Seed Stability Under 1-IMU Failure")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "fig4_val_loss_fix_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig5_compound_robustness_ablation():
    comp_dir = OUT_V2 / "physics_compound"
    if not (comp_dir / "metrics.csv").is_file():
        return
    p_rows = load_csv(OUT_V2 / "physics" / "metrics.csv")
    c_rows = load_csv(comp_dir / "metrics.csv")
    p_flat = load_csv(OUT_V2 / "physics" / "diagnostics" / "flatline_generalization.csv")
    c_flat = load_csv(comp_dir / "diagnostics" / "flatline_generalization.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.8), gridspec_kw={"width_ratios": [1.15, 1.35]})

    # Left: Gaussian noise curve (Clean -> σ=0.2 -> σ=0.5 -> σ=1.0)
    noise_cases = ["clean", "gaussian_noise_mild", "gaussian_noise_mid", "gaussian_noise_severe"]
    noise_labels = ["Clean\n(σ=0)", "Noise Mild\n(σ=0.2)", "Noise Mid\n(σ=0.5)", "Noise Severe\n(σ=1.0)"]
    xn = np.arange(len(noise_cases))

    def get_ms(rows, model, exit_name, cases):
        ms, ss = [], []
        for ck in cases:
            vals = [float(r["macro_f1"]) for r in rows if r["case"] == ck and r["model"] == model and r["exit"] == exit_name]
            m, s = mean_std(vals)
            ms.append(m); ss.append(s)
        return ms, ss

    rf_m, rf_s = get_ms(p_rows, "random_forest", "full", noise_cases)
    b_m, b_s = get_ms(p_rows, "liteattcnn", "exit3", noise_cases)
    d_m, d_s = get_ms(p_rows, "liteattcnn_group_dropout", "exit3", noise_cases)
    j_m, j_s = get_ms(c_rows, "liteattcnn_group_dropout_jitter", "exit3", noise_cases)

    ax1.errorbar(xn, rf_m, yerr=rf_s, label="Physics RF (Ref)", color="#64748b", marker="s", ls="--", lw=1.8, capsize=3)
    ax1.errorbar(xn, b_m, yerr=b_s, label="Physics CNN (p=0.0)", color="#2563eb", marker="o", ls="-", lw=2.0, capsize=3)
    ax1.errorbar(xn, d_m, yerr=d_s, label="GroupDrop (p=0.65)", color="#dc2626", marker="^", ls="-", lw=2.0, capsize=3)
    ax1.errorbar(xn, j_m, yerr=j_s, label="GroupDrop + Jitter (σ≤0.30)", color="#059669", marker="D", ls="-", lw=2.4, capsize=3.5)

    ax1.annotate(
        f"+{(j_m[3] - d_m[3]) * 100:.1f} pp\nvs Drop",
        xy=(2.98, j_m[3] + 0.015),
        xytext=(2.18, 0.78),
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.5),
        fontsize=8.6,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#6ee7b7"),
    )
    ax1.annotate(f"{j_m[3]:.3f}", (3, j_m[3]), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=8.5, fontweight="bold", color="#059669")
    ax1.annotate(f"{d_m[3]:.3f}", (3, d_m[3]), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8.2, fontweight="bold", color="#dc2626")

    ax1.set_xticks(xn)
    ax1.set_xticklabels(noise_labels)
    ax1.set_ylabel("Test Macro-F1 (Exit 3 / RF, 3-Seed Mean ± Std)")
    ax1.set_ylim(0.15, 0.94)
    ax1.set_title("Gaussian Noise Robustness (Physics Split)")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True)

    # Right: All-regime bar summary (Clean, Burst Severe, Noise Severe, Zero-SF Severe, Flatline-SF Severe)
    bar_labels = ["Clean", "Noise\nSevere", "Burst\nSevere", "1-IMU Zero\nSevere", "1-IMU Flatline\nSevere"]
    xb = np.arange(len(bar_labels))
    w = 0.20

    def get_bar_vals(rows, flat_rows, model, exit_name, target_p=None):
        ms, ss = [], []
        for ck, src in [
            ("clean", rows),
            ("gaussian_noise_severe", rows),
            ("missing_burst_severe", rows),
            ("sensor_failure_severe", rows),
            ("sensor_failure_flatline_severe", flat_rows),
        ]:
            vals = [
                float(r["macro_f1"])
                for r in src
                if r["case"] == ck
                and r["model"] == model
                and r["exit"] == exit_name
                and (target_p is None or abs(float(r["dropout_probability"]) - target_p) < 1e-6)
            ]
            m, s = mean_std(vals)
            ms.append(m); ss.append(s)
        return ms, ss

    rf_bm, rf_bs = get_bar_vals(p_rows, p_flat, "random_forest", "full")
    b_bm, b_bs = get_bar_vals(p_rows, p_flat, "liteattcnn", "exit3", 0.0)
    d_bm, d_bs = get_bar_vals(p_rows, p_flat, "liteattcnn_group_dropout", "exit3", 0.65)
    j_bm, j_bs = get_bar_vals(c_rows, c_flat, "liteattcnn_group_dropout_jitter", "exit3", 0.65)

    ax2.bar(xb - 1.5 * w, rf_bm, w, yerr=rf_bs, label="Physics RF", color="#94a3b8", capsize=2.2)
    ax2.bar(xb - 0.5 * w, b_bm, w, yerr=b_bs, label="CNN (p=0.0)", color="#60a5fa", capsize=2.2)
    ax2.bar(xb + 0.5 * w, d_bm, w, yerr=d_bs, label="GroupDrop (p=0.65)", color="#f87171", capsize=2.2)
    ax2.bar(xb + 1.5 * w, j_bm, w, yerr=j_bs, label="GroupDrop + Jitter", color="#10b981", capsize=2.2)
    for i in range(len(bar_labels)):
        ax2.text(xb[i] + 1.5 * w, j_bm[i] + j_bs[i] + 0.014, f"{j_bm[i]:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#047857")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(bar_labels, fontsize=9.0)
    ax2.set_ylim(0.15, 0.94)
    ax2.set_title("Clean and Four Severe Conditions (Physics Split)")
    ax2.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)

    fig.suptitle(
        "Compound Robustness Ablation: Sensor-Group Dropout + Active-Channel Gaussian Jitter (Physics Split)",
        fontsize=12.2,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig5_compound_robustness_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    build_summary_and_manifest()
    plot_fig1_matrix_sensor_failure()
    plot_fig2_per_imu_heatmap()
    plot_fig3_corruptions_and_exits()
    plot_fig4_val_loss_fix_ablation()
    plot_fig5_compound_robustness_ablation()


if __name__ == "__main__":
    main()
