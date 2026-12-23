"""Publication-grade 2D feature distribution plot (PCA + UMAP/t-SNE) for Walking across 4 data groups."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "v1_official"
OUT_PATH = PROJECT_ROOT / "reports" / "figures" / "distribution_pca_umap.png"
SEED = 42
MAX_SAMPLES_PER_GROUP = 500


def _assert_adaptivehar_env() -> None:
    if "adaptivehar" not in sys.executable.lower():
        raise RuntimeError(
            f"Expected execution inside 'adaptivehar' conda environment, got '{sys.executable}'."
        )


def _find_activity_label(meta: dict, target_name: str = "walking") -> int:
    for lbl_str, name in meta["label_names"].items():
        if str(name).strip().lower() == target_name.lower():
            return int(lbl_str)
    raise ValueError(f"Activity '{target_name}' not found in meta['label_names']: {meta['label_names']}")


def _subsample_activity(
    X: np.ndarray,
    y: np.ndarray,
    target_label: int,
    max_n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    idx = np.flatnonzero(y == target_label)
    if idx.size == 0:
        raise ValueError(f"Zero samples found for target_label={target_label}")
    if idx.size > max_n:
        idx = rng.choice(idx, size=max_n, replace=False)
    return X[idx].astype(np.float32, copy=False)


def _extract_126_features(X: np.ndarray) -> np.ndarray:
    """Extract 18 x 7 = 126 per-channel features: mean, std, rms, min, max, q25, q75."""
    mean = X.mean(axis=2)
    std = X.std(axis=2)
    rms = np.sqrt(np.mean(X ** 2, axis=2))
    xmin = X.min(axis=2)
    xmax = X.max(axis=2)
    q25 = np.percentile(X, 25, axis=2)
    q75 = np.percentile(X, 75, axis=2)
    return np.concatenate([mean, std, rms, xmin, xmax, q25, q75], axis=1).astype(np.float32)


def main() -> None:
    _assert_adaptivehar_env()

    meta_path = DATA_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found at {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    walk_label = _find_activity_label(meta, "walking")

    rng = np.random.default_rng(SEED)

    # Load and strictly filter each of the 4 groups
    with np.load(DATA_DIR / "train_baseline_6subj.npz") as d:
        x_real_train = _subsample_activity(d["X"], d["y"], walk_label, MAX_SAMPLES_PER_GROUP, rng)

    with np.load(DATA_DIR / "train_physics_30subj.npz") as d:
        virt_mask = (d["subject_id"] >= 200) & (d["subject_id"] < 300)
        x_phys_virt = _subsample_activity(
            d["X"][virt_mask], d["y"][virt_mask], walk_label, MAX_SAMPLES_PER_GROUP, rng
        )

    with np.load(DATA_DIR / "train_diffusion_aug.npz") as d:
        synth_mask = d["subject_id"] >= 300
        x_diff_synth = _subsample_activity(
            d["X"][synth_mask], d["y"][synth_mask], walk_label, MAX_SAMPLES_PER_GROUP, rng
        )

    with np.load(DATA_DIR / "test_clean.npz") as d:
        x_real_test = _subsample_activity(d["X"], d["y"], walk_label, MAX_SAMPLES_PER_GROUP, rng)

    groups: List[Tuple[str, np.ndarray, Dict[str, object]]] = [
        (
            "Real Train (6 Subj)",
            x_real_train,
            {"color": "#4C72B0", "marker": "o", "alpha": 0.55, "s": 18, "zorder": 3},
        ),
        (
            "Physics Virtual (24 Subj)",
            x_phys_virt,
            {"color": "#55A868", "marker": "o", "alpha": 0.35, "s": 14, "zorder": 1},
        ),
        (
            "Diffusion Synthetic",
            x_diff_synth,
            {"color": "#DD8452", "marker": "o", "alpha": 0.35, "s": 14, "zorder": 2},
        ),
        (
            "Locked Real Test (2 Subj)",
            x_real_test,
            {"color": "#B22222", "marker": "^", "alpha": 0.75, "s": 24, "zorder": 4},
        ),
    ]

    # Extract 126 window-level features and standardize strictly using Real Train
    raw_feats = {name: _extract_126_features(arr) for name, arr, _ in groups}
    scaler = StandardScaler().fit(raw_feats["Real Train (6 Subj)"])
    scaled_feats = {name: scaler.transform(feats) for name, feats in raw_feats.items()}

    # Left panel: PCA fitted strictly on Real Train
    pca = PCA(n_components=2, random_state=SEED).fit(scaled_feats["Real Train (6 Subj)"])
    pca_emb = {name: pca.transform(feats) for name, feats in scaled_feats.items()}
    var_r = pca.explained_variance_ratio_ * 100.0

    # Right panel: UMAP (with automatic t-SNE fallback)
    all_scaled = np.concatenate([scaled_feats[name] for name, _, _ in groups], axis=0)
    try:
        import umap  # type: ignore

        reducer = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.2, random_state=SEED)
        all_nl = reducer.fit_transform(all_scaled)
        nl_method = "UMAP"
        nl_title = "UMAP (2D Manifold)"
        nl_xlabel, nl_ylabel = "UMAP 1", "UMAP 2"
    except Exception:
        all_nl = TSNE(n_components=2, perplexity=30, random_state=SEED).fit_transform(all_scaled)
        nl_method = "t-SNE"
        nl_title = "t-SNE (2D Manifold)"
        nl_xlabel, nl_ylabel = "t-SNE 1", "t-SNE 2"

    nl_emb: Dict[str, np.ndarray] = {}
    cursor = 0
    for name, arr, _ in groups:
        cnt = arr.shape[0]
        nl_emb[name] = all_nl[cursor : cursor + cnt]
        cursor += cnt

    # Minimalist white academic figure (1x2, figsize=(10, 4.5), dpi=300)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=300, facecolor="white")

    for ax in axes:
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.25, color="#888888")
        ax.tick_params(labelsize=8.5, colors="#333333")

    for name, _, style in groups:
        axes[0].scatter(
            pca_emb[name][:, 0],
            pca_emb[name][:, 1],
            c=style["color"],
            marker=style["marker"],
            alpha=style["alpha"],
            s=style["s"],
            zorder=style["zorder"],
            edgecolors="none",
            label=name,
        )
        axes[1].scatter(
            nl_emb[name][:, 0],
            nl_emb[name][:, 1],
            c=style["color"],
            marker=style["marker"],
            alpha=style["alpha"],
            s=style["s"],
            zorder=style["zorder"],
            edgecolors="none",
            label=name,
        )

    axes[0].set_title("PCA (2D Projection)", fontsize=10.5, pad=8, color="#111111")
    axes[0].set_xlabel(f"PC1 ({var_r[0]:.1f}%)", fontsize=9.5, color="#222222")
    axes[0].set_ylabel(f"PC2 ({var_r[1]:.1f}%)", fontsize=9.5, color="#222222")

    axes[1].set_title(nl_title, fontsize=10.5, pad=8, color="#111111")
    axes[1].set_xlabel(nl_xlabel, fontsize=9.5, color="#222222")
    axes[1].set_ylabel(nl_ylabel, fontsize=9.5, color="#222222")

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=4,
        frameon=False,
        fontsize=8.5,
        handletextpad=0.4,
        columnspacing=1.2,
    )
    for h in leg.legend_handles:
        h.set_alpha(0.9)

    fig.suptitle(
        "Feature Manifold Alignment (Activity: Walking)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
        color="#111111",
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.85])

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="white")
    plt.close(fig)

    counts_str = ", ".join(f"{name}={arr.shape[0]}" for name, arr, _ in groups)
    print(f"Output path: {OUT_PATH}")
    print(f"Right-panel method: {nl_method}")
    print(f"Plotted sample counts: {counts_str}")


if __name__ == "__main__":
    main()
