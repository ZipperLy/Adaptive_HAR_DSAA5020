"""Step 5: Strict unit assertions, diagnostic plots, and final summary report."""

from __future__ import annotations

import platform
import sys
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.data.common import (
    REQUIRED_NPZ_KEYS,
    assert_adaptivehar_env,
    load_config,
    load_meta,
    resolve_project_path,
)
from src.data.data_api import apply_corruption, extract_basic_features, load_split


def _verify_npz_contract(path_str: str, expected_t: int) -> Dict[str, np.ndarray]:
    resolved = resolve_project_path(path_str)
    assert resolved.exists(), f"Expected file missing: {resolved}"
    with np.load(resolved) as data:
        for k in REQUIRED_NPZ_KEYS:
            assert k in data.files, f"Missing key '{k}' in {resolved}"
        arrs = {k: data[k] for k in REQUIRED_NPZ_KEYS}

    X, X_raw, y, sid, m = (
        arrs["X"],
        arrs["X_raw"],
        arrs["y"],
        arrs["subject_id"],
        arrs["missing_mask"],
    )
    n = X.shape[0]
    assert n > 0, f"Empty dataset: {resolved}"
    assert X.shape == (n, 18, expected_t), f"Bad X shape {X.shape} in {resolved}"
    assert X_raw.shape == (n, 18, expected_t), f"Bad X_raw shape {X_raw.shape} in {resolved}"
    assert m.shape == (n, 18, expected_t), f"Bad missing_mask shape {m.shape} in {resolved}"
    assert y.shape == (n,) and sid.shape == (n,), f"Bad 1D shapes in {resolved}"
    assert X.dtype == np.float32, f"X dtype {X.dtype} != float32 in {resolved}"
    assert X_raw.dtype == np.float32, f"X_raw dtype {X_raw.dtype} != float32 in {resolved}"
    assert y.dtype == np.int64, f"y dtype {y.dtype} != int64 in {resolved}"
    assert sid.dtype == np.int64, f"subject_id dtype {sid.dtype} != int64 in {resolved}"
    assert m.dtype == bool, f"missing_mask dtype {m.dtype} != bool in {resolved}"
    assert np.all(np.isfinite(X)), f"NaN/Inf detected in X of {resolved}"
    assert np.all(np.isfinite(X_raw)), f"NaN/Inf detected in X_raw of {resolved}"
    assert y.min() >= 0 and y.max() <= 11, f"Labels out of [0, 11] in {resolved}: [{y.min()}, {y.max()}]"
    return arrs


def run_assertions(cfg: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Dict[str, np.ndarray]]:
    """Run all anti-leakage, schema, monotonicity, and data_api unit assertions."""
    assert_adaptivehar_env()
    out_dir = cfg["output_dir"]
    win_size = int(cfg["window_size"])

    train_base = _verify_npz_contract(f"{out_dir}/train_baseline_6subj.npz", win_size)
    train_phys = _verify_npz_contract(f"{out_dir}/train_physics_30subj.npz", win_size)
    train_diff = _verify_npz_contract(f"{out_dir}/train_diffusion_aug.npz", win_size)
    val_clean = _verify_npz_contract(f"{out_dir}/val_clean.npz", win_size)
    test_clean = _verify_npz_contract(f"{out_dir}/test_clean.npz", win_size)

    # Subject disjointness & expected counts
    tr_sids = set(int(x) for x in np.unique(train_base["subject_id"]))
    va_sids = set(int(x) for x in np.unique(val_clean["subject_id"]))
    te_sids = set(int(x) for x in np.unique(test_clean["subject_id"]))
    ph_sids = set(int(x) for x in np.unique(train_phys["subject_id"]))
    df_sids = set(int(x) for x in np.unique(train_diff["subject_id"]))

    assert len(tr_sids) == 6, f"Expected 6 train subjects, got {tr_sids}"
    assert len(va_sids) == 1, f"Expected 1 val subject, got {va_sids}"
    assert len(te_sids) == 2, f"Expected 2 test subjects, got {te_sids}"
    assert len(ph_sids) == 30 and tr_sids.issubset(ph_sids), f"Bad physics subjects: {len(ph_sids)}"
    assert len(df_sids) == 30 and tr_sids.issubset(df_sids), f"Bad diffusion subjects: {len(df_sids)}"

    for tr_set in (tr_sids, ph_sids, df_sids):
        assert tr_set.isdisjoint(va_sids), f"Train/Val subject overlap: {tr_set & va_sids}"
        assert tr_set.isdisjoint(te_sids), f"Train/Test subject overlap: {tr_set & te_sids}"
    assert va_sids.isdisjoint(te_sids), f"Val/Test subject overlap: {va_sids & te_sids}"

    # All splits cover 12/12 classes
    assert set(np.unique(train_base["y"]).tolist()) == set(range(12)), "Train missing classes"
    assert set(np.unique(val_clean["y"]).tolist()) == set(range(12)), "Val missing classes"
    assert set(np.unique(test_clean["y"]).tolist()) == set(range(12)), "Test missing classes"

    # Normalized real training set sanity
    tr_mean = np.abs(train_base["X"].mean(axis=(0, 2)))
    tr_std = train_base["X"].std(axis=(0, 2))
    assert np.all(tr_mean < 1e-4), f"Train X channel mean not zero: max={tr_mean.max()}"
    assert np.all(np.abs(tr_std - 1.0) < 1e-3), f"Train X channel std not 1: {tr_std}"

    # Verify all 18 corrupted eval files + monotonic missing_mask rates
    corruptions = ("gaussian_noise", "missing_burst", "sensor_failure")
    levels = ("mild", "mid", "severe")
    eval_data: Dict[str, Dict[str, np.ndarray]] = {"val_clean": val_clean, "test_clean": test_clean}

    for split_name, clean_arrs in [("val", val_clean), ("test", test_clean)]:
        clean_rate = float(clean_arrs["missing_mask"].mean())
        for corr in corruptions:
            rates = [clean_rate]
            for lvl in levels:
                key = f"{split_name}_{corr}_{lvl}"
                arrs = _verify_npz_contract(f"{out_dir}/{key}.npz", win_size)
                eval_data[key] = arrs
                rates.append(float(arrs["missing_mask"].mean()))
            if corr in ("missing_burst", "sensor_failure"):
                assert rates[0] < rates[1] < rates[2] < rates[3], (
                    f"Non-monotonic missing_mask rate for {split_name}/{corr}: {rates}"
                )
            else:
                # Gaussian noise preserves missing_mask and strictly perturbs X
                for lvl in levels:
                    key = f"{split_name}_{corr}_{lvl}"
                    diff_rms = float(np.sqrt(np.mean((eval_data[key]["X"] - clean_arrs["X"]) ** 2)))
                    assert diff_rms > 0.05, f"Gaussian noise too weak in {key}: {diff_rms}"

    # Verify data_api.load_split options
    d_nct = load_split(f"{out_dir}/test_clean.npz", layout="NCT", flatten=False, as_torch=False, include_raw=True)
    d_ntc = load_split(f"{out_dir}/test_clean.npz", layout="NTC", flatten=False, as_torch=True, include_raw=False)
    d_flat = load_split(f"{out_dir}/test_clean.npz", layout="NCT", flatten=True, as_torch=False, include_raw=False)
    assert d_nct["X"].shape[1:] == (18, win_size) and "X_raw" in d_nct
    assert isinstance(d_ntc["X"], torch.Tensor) and d_ntc["X"].shape[1:] == (win_size, 18)
    assert d_flat["X"].shape[1:] == (18 * win_size,)

    # Verify data_api.apply_corruption statelessness & modes
    x_sample = val_clean["X"][:16].copy()
    m_sample = val_clean["missing_mask"][:16].copy()
    x_orig, m_orig = x_sample.copy(), m_sample.copy()
    xc1, mc1 = apply_corruption(x_sample, m_sample, "sensor_failure", "severe", seed=123, failure_mode="flatline")
    xc2, mc2 = apply_corruption(x_sample, m_sample, "sensor_failure", "severe", seed=123, failure_mode="flatline")
    assert np.array_equal(x_sample, x_orig) and np.array_equal(m_sample, m_orig), "apply_corruption mutated inputs!"
    assert np.allclose(xc1, xc2) and np.array_equal(mc1, mc2), "apply_corruption not deterministic!"
    assert mc1.mean() > m_orig.mean()

    feats = extract_basic_features(x_sample)
    assert feats.shape == (16, 90)

    print("ALL UNIT ASSERTIONS PASSED SUCCESSFULLY!")
    return {
        "train_baseline_6subj": train_base,
        "train_physics_30subj": train_phys,
        "train_diffusion_aug": train_diff,
        **eval_data,
    }


def plot_subject_class_coverage(cfg: Dict[str, Any], meta: Dict[str, Any], fig_dir: str) -> None:
    """Plot 9 subjects x 12 activities window count heatmap."""
    win_counts = meta["audit"]["window_counts"]
    subjects = sorted(int(s) for s in win_counts.keys())
    proto_acts = [int(a) for a in meta["protocol_activities"]]
    act_names = [meta["activity_names"][str(a)] for a in proto_acts]

    split = meta["split"]
    role_map = {}
    for s in split["train_subjects"]:
        role_map[int(s)] = "Train"
    for s in split["val_subjects"]:
        role_map[int(s)] = "Val"
    for s in split["test_subjects"]:
        role_map[int(s)] = "Test"

    mat = np.array([[win_counts[str(s)][str(a)] for a in proto_acts] for s in subjects], dtype=np.int64)
    y_labels = [f"Subj {s} ({role_map.get(s, '?')})" for s in subjects]

    fig, ax = plt.subplots(figsize=(14, 6.5))
    sns.heatmap(
        mat,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=act_names,
        yticklabels=y_labels,
        linewidths=0.5,
        cbar_kws={"label": "Window Count (128 steps, stride 64)"},
        ax=ax,
    )
    ax.set_title("PAMAP2 Subject x Activity Window Coverage (6 Train / 1 Val / 2 Test)", fontsize=13, pad=12)
    ax.set_xlabel("Protocol Activity", fontsize=11)
    ax.set_ylabel("Subject (Split Assignment)", fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out_path = resolve_project_path(f"{fig_dir}/subject_class_coverage.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def _subsample_windows(X: np.ndarray, y: np.ndarray, target_labels: List[int], max_per_label: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    sel_idx = []
    for lbl in target_labels:
        idx = np.flatnonzero(y == lbl)
        if len(idx) > max_per_label:
            idx = rng.choice(idx, size=max_per_label, replace=False)
        sel_idx.append(idx)
    all_idx = np.concatenate(sel_idx)
    return X[all_idx], y[all_idx]


def plot_distribution_pca_umap(
    datasets: Dict[str, Dict[str, np.ndarray]],
    meta: Dict[str, Any],
    fig_dir: str,
    seed: int,
) -> None:
    """Plot 2D PCA and UMAP/t-SNE projection comparing Real Train, Physics Virtual, Diffusion Synthetic, Real Test."""
    # Focus on Walking (label 3) and Running (label 4)
    target_labels = [3, 4]
    label_names = {int(k): v for k, v in meta["label_names"].items()}

    tr = datasets["train_baseline_6subj"]
    ph = datasets["train_physics_30subj"]
    df = datasets["train_diffusion_aug"]
    te = datasets["test_clean"]

    ph_virt_mask = ph["subject_id"] >= 200
    df_synth_mask = df["subject_id"] >= 300

    groups = {
        "Real Train (6 subj)": (tr["X"], tr["y"]),
        "Physics Virtual (24 subj)": (ph["X"][ph_virt_mask], ph["y"][ph_virt_mask]),
        "Diffusion Synth": (df["X"][df_synth_mask], df["y"][df_synth_mask]),
        "Real Test (2 subj)": (te["X"], te["y"]),
    }

    feat_list, src_list, act_list = [], [], []
    for g_name, (gx, gy) in groups.items():
        sub_x, sub_y = _subsample_windows(gx, gy, target_labels, max_per_label=200, seed=seed)
        feats = extract_basic_features(sub_x)  # [M, 90]
        feat_list.append(feats)
        src_list.extend([g_name] * len(sub_y))
        act_list.extend([label_names[int(v)] for v in sub_y])

    F_all = np.concatenate(feat_list, axis=0)
    F_all = (F_all - F_all.mean(axis=0, keepdims=True)) / (F_all.std(axis=0, keepdims=True) + 1e-6)

    pca = PCA(n_components=2, random_state=seed)
    emb_pca = pca.fit_transform(F_all)

    try:
        import umap  # type: ignore

        reducer = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.2, random_state=seed)
        emb_nl = reducer.fit_transform(F_all)
        nl_name = "UMAP"
    except Exception:
        emb_nl = TSNE(
            n_components=2,
            perplexity=30,
            init="pca",
            learning_rate="auto",
            random_state=seed,
        ).fit_transform(F_all)
        nl_name = "t-SNE"

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    palette = {
        "Real Train (6 subj)": "#1f77b4",
        "Physics Virtual (24 subj)": "#2ca02c",
        "Diffusion Synth": "#ff7f0e",
        "Real Test (2 subj)": "#d62728",
    }
    markers = {label_names[3]: "o", label_names[4]: "^"}

    src_arr = np.array(src_list)
    act_arr = np.array(act_list)

    for ax, emb, title in [
        (axes[0], emb_pca, f"PCA (Var Exp: {pca.explained_variance_ratio_.sum():.1%})"),
        (axes[1], emb_nl, f"{nl_name} 2D Projection"),
    ]:
        for g_name, color in palette.items():
            for act_name, marker in markers.items():
                sel = (src_arr == g_name) & (act_arr == act_name)
                ax.scatter(
                    emb[sel, 0],
                    emb[sel, 1],
                    c=color,
                    marker=marker,
                    label=f"{g_name} - {act_name}",
                    alpha=0.65,
                    s=26,
                    edgecolors="none",
                )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=True)
    fig.suptitle("Feature-Space Distribution: Walking vs. Running Across Real & Augmented Datasets", fontsize=13)
    plt.tight_layout(rect=[0, 0.12, 1, 0.94])
    out_path = resolve_project_path(f"{fig_dir}/distribution_pca_umap.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_psd_comparison(
    datasets: Dict[str, Dict[str, np.ndarray]],
    meta: Dict[str, Any],
    fig_dir: str,
) -> None:
    """Compare Welch PSD (50 Hz) on Chest & Ankle Acc magnitude for rhythmic activities."""
    fs = float(meta["target_fs_hz"])
    label_names = {int(k): v for k, v in meta["label_names"].items()}
    target_labels = [3, 4, 5]  # Walking, Running, Cycling

    tr = datasets["train_baseline_6subj"]
    ph = datasets["train_physics_30subj"]
    df = datasets["train_diffusion_aug"]

    ph_virt_mask = ph["subject_id"] >= 200
    df_synth_mask = df["subject_id"] >= 300

    sources = [
        ("Real Train (6 subj)", tr["X_raw"], tr["y"], "#1f77b4", "-"),
        ("Physics Virtual (24 subj)", ph["X_raw"][ph_virt_mask], ph["y"][ph_virt_mask], "#2ca02c", "--"),
        ("Diffusion Synth", df["X_raw"][df_synth_mask], df["y"][df_synth_mask], "#ff7f0e", "-."),
    ]
    # Chest Acc (6:9) and Ankle Acc (12:15)
    sensor_specs = [("Chest Acc Magnitude", slice(6, 9)), ("Ankle Acc Magnitude", slice(12, 15))]

    fig, axes = plt.subplots(len(sensor_specs), len(target_labels), figsize=(15, 8), sharex=True, sharey=True)
    for r_idx, (s_name, ch_sl) in enumerate(sensor_specs):
        for c_idx, lbl in enumerate(target_labels):
            ax = axes[r_idx, c_idx]
            for src_name, x_raw, y_arr, color, ls in sources:
                idx = np.flatnonzero(y_arr == lbl)
                # Compute vector magnitude [M, 128] and remove DC mean per window
                mag = np.linalg.norm(x_raw[idx, ch_sl, :], axis=1)
                mag = mag - mag.mean(axis=1, keepdims=True)
                freqs, psd = welch(mag, fs=fs, nperseg=min(128, mag.shape[1]), axis=1)
                mean_psd = np.mean(psd, axis=0)
                ax.semilogy(freqs, np.maximum(mean_psd, 1e-8), label=src_name, color=color, linestyle=ls, linewidth=1.8)
            if r_idx == 0:
                ax.set_title(label_names[lbl], fontsize=11.5)
            if c_idx == 0:
                ax.set_ylabel(f"{s_name}\nPSD (g²/Hz or m²/s⁴/Hz)", fontsize=9.5)
            if r_idx == len(sensor_specs) - 1:
                ax.set_xlabel("Frequency (Hz)")
            ax.set_xlim(0.0, 15.0)
            ax.grid(alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=10, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Power Spectral Density (Welch, 50 Hz): Cadence & Harmonic Fidelity", fontsize=13, y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    out_path = resolve_project_path(f"{fig_dir}/psd_comparison.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def print_markdown_summary(cfg: Dict[str, Any], meta: Dict[str, Any], datasets: Dict[str, Dict[str, np.ndarray]]) -> None:
    """Print clear Markdown summary tables for environment, datasets, class counts, and diffusion."""
    print("\n## Environment Verification (`adaptivehar`)")
    print(f"- **Executable**: `{sys.executable}`")
    print(f"- **Python**: `{platform.python_version()}`")
    print(f"- **PyTorch**: `{torch.__version__}` (CUDA available: `{torch.cuda.is_available()}`, Device: `{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}`)")

    print("\n## Dataset & Benchmark Summary")
    print("| Artifact | Path | Windows (N) | Shape | Subjects | Missing Rate |")
    print("|---|---|---:|---|---:|---:|")
    out_dir = cfg["output_dir"]
    ordered_keys = [
        "train_baseline_6subj",
        "train_physics_30subj",
        "train_diffusion_aug",
        "val_clean",
        "test_clean",
    ]
    for split_name in ("val", "test"):
        for corr in ("gaussian_noise", "missing_burst", "sensor_failure"):
            for lvl in ("mild", "mid", "severe"):
                ordered_keys.append(f"{split_name}_{corr}_{lvl}")

    for k in ordered_keys:
        arrs = datasets[k]
        n = len(arrs["y"])
        n_subj = len(np.unique(arrs["subject_id"]))
        m_rate = float(arrs["missing_mask"].mean())
        print(f"| `{k}` | `{out_dir}/{k}.npz` | {n:,} | `{list(arrs['X'].shape)}` | {n_subj} | {m_rate:.3%} |")

    print("\n## Class Distribution Across Training Datasets & Eval Splits")
    label_names = meta["label_names"]
    print("| Label | Activity | Train Base (6) | Train Physics (30) | Train Diffusion (30) | Val Clean (1) | Test Clean (2) |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for c in range(12):
        c_name = label_names[str(c)]
        c_tb = int((datasets["train_baseline_6subj"]["y"] == c).sum())
        c_tp = int((datasets["train_physics_30subj"]["y"] == c).sum())
        c_td = int((datasets["train_diffusion_aug"]["y"] == c).sum())
        c_va = int((datasets["val_clean"]["y"] == c).sum())
        c_te = int((datasets["test_clean"]["y"] == c).sum())
        print(f"| {c} | {c_name} | {c_tb:,} | {c_tp:,} | {c_td:,} | {c_va:,} | {c_te:,} |")

    if "diffusion_training" in meta:
        dt = meta["diffusion_training"]
        print("\n## Conditional 1D-UNet DDPM Training Summary")
        print(
            f"- **Mode**: `{dt['sampling_mode']}` | **Epochs**: {dt['epochs']} | "
            f"**Timesteps**: {dt['timesteps']} | **DDIM Steps**: {dt['ddim_steps']} | **CFG Scale**: {dt['cfg_scale']}"
        )
        print(
            f"- **Loss**: initial `{dt['initial_loss']:.5f}` -> final `{dt['final_loss']:.5f}` (min `{dt['min_loss']:.5f}`)"
        )
        print(
            f"- **Runtime**: train `{dt['train_seconds']:.1f}s`, sample `{dt['sample_seconds']:.1f}s` | "
            f"**Checkpoint**: `{dt['checkpoint']}`"
        )


def main() -> None:
    cfg = load_config()
    meta = load_meta(f"{cfg['output_dir']}/meta.json")
    datasets = run_assertions(cfg, meta)

    fig_dir = cfg["figures_dir"]
    plot_subject_class_coverage(cfg, meta, fig_dir)
    plot_distribution_pca_umap(datasets, meta, fig_dir, seed=int(cfg["seed"]))
    plot_psd_comparison(datasets, meta, fig_dir)

    print_markdown_summary(cfg, meta, datasets)


if __name__ == "__main__":
    main()
