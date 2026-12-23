"""Read train/val files, print sensitivity checks, and render the S101 exit comparison.
Run from the project root with python -B -m reports.route_review.check_routes.
"""
from pathlib import Path
from itertools import groupby
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from src.data.data_api import compute_quality_stats

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "processed" / "v1_official"


def w1(a, b):
    return np.mean([wasserstein_distance(x.ravel(), y.ravel())
                    for x, y in zip(a.swapaxes(0, 1), b.swapaxes(0, 1))])


def audit():
    with np.load(DATA / "train_baseline_6subj.npz") as data:
        real = {k: data[k] for k in data.files}
    train, labels, sid = (real[k] for k in ("X", "y", "subject_id"))
    for file in ("train_diffusion_aug.npz", "train_physics_30subj.npz"):
        with np.load(DATA / file) as data:
            n = len(labels)
            assert all(np.array_equal(data[k][:n], v) for k, v in real.items())
            print(file, "extra rows, mask rate", len(data["y"]) - n, data["missing_mask"][n:].mean())
    for s in np.unique(sid):
        print(s, np.bincount(labels[sid == s], minlength=12))
    with np.load(DATA / "val_clean.npz") as data:
        valid, y, mask = data["X"], data["y"], data["missing_mask"]
    print("Label runs", [(int(k), len(list(g))) for k, g in groupby(y)])
    assert (valid[:-1, :, 64:] == valid[1:, :, :64])[np.diff(y) == 0].all()
    rng = np.random.default_rng(42)
    distances = []
    for c in range(12):
        best = np.bincount(sid[labels == c]).argmax()
        a = train[(sid == best) & (labels == c)]
        perm = rng.permutation(len(a))
        h = len(a) // 2
        distances.append([w1(a[perm[:h]], a[perm[h:]]), w1(a[:h], a[h+1:]),
                          w1(train[labels == c], valid[y == c])])
    d = np.mean(distances, axis=0)
    print("W1 intra-random, intra-ordered (one gap), train-val, ratios", d, d[2] / d[:2])
    threshold = np.quantile(compute_quality_stats(train, real["missing_mask"])["hf_noise_rms"], .95)
    print("Training HF RMS p95", threshold)
    for file in sorted(DATA.glob("val_*.npz")):
        with np.load(file) as data:
            m, values = data["missing_mask"], data["X"]
            assert np.array_equal(y, data["y"])
        full_group = m.reshape(-1, 3, 6, 128).all(axis=2)
        high = compute_quality_stats(values, m)["hf_noise_rms"] > threshold
        print(file.stem, "HF flags (all, running, rope)", high.mean(), high[y == 4].mean(),
              high[y == 11].mean(), "same mask as clean", np.array_equal(m, mask),
              "missing channel-samples in whole-IMU gaps", 6*full_group.sum()/m.sum(),
              "full-window failures", full_group.all(axis=2).sum())


def plot(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.lines import Line2D

    def font(size, bold=False):
        path = Path("C:/Windows/Fonts") / ("msyhbd.ttc" if bold else "msyh.ttc")
        if path.exists():
            return FontProperties(fname=str(path), size=size)
        return FontProperties(family=["Noto Sans CJK SC", "sans-serif"], size=size,
                              weight="bold" if bold else "normal")

    models = df[df.arm == "joint_drop"].groupby("case")[["f1_e1", "f1_e3"]].mean() * 100
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.9), sharey=True)
    fig.subplots_adjust(left=.057, right=.98, wspace=.16, bottom=.22, top=.695)
    ink, sub, c1, c3 = "#172C43", "#526579", "#B04A13", "#006F76"
    fig.text(.028, .898, "继续计算到第三出口，收益取决于退化类型", fontproperties=font(18, True), color=ink)
    fig.text(.029, .808, "S101 验证集  /  Macro-F1（%）  /  双增强混合训练，整组屏蔽概率 0.30",
             fontproperties=font(10.8), color=sub)
    styles = [("f1_e1", "出口 1", c1, "o"), ("f1_e3", "出口 3", c3, "s")]
    handles = [Line2D([], [], color=color, marker=marker, lw=2.5, label=lab)
               for _, lab, color, marker in styles]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.978, .955), ncol=2,
               frameon=False, prop=font(11), labelcolor=ink)
    for ax, (name, title) in zip(axes, [("gaussian_noise", "高斯噪声"),
                                         ("missing_burst", "连续缺失"),
                                         ("sensor_failure", "单个 IMU 失效")]):
        names = ["clean"] + [f"{name}_{s}" for s in ("mild", "mid", "severe")]
        ax.set_title(title, fontproperties=font(12.4, True), color=ink, pad=10, loc="left")
        ax.set_xlim(-.16, 3.78)
        ax.set_ylim(44, 87)
        ax.set_xticks(range(4), ["干净", "轻度", "中度", "重度"], fontproperties=font(10.4))
        ax.set_yticks([50, 60, 70, 80])
        ax.tick_params(length=0, pad=6, colors=sub)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DAE2E8", lw=.8)
        for col, lab, color, marker in styles:
            ys = models.loc[names, col].to_numpy()
            ax.plot(range(4), ys, color=color, marker=marker, markersize=6.5,
                    markeredgecolor="white", lw=2.7, clip_on=False)
            ax.text(3.14, ys[-1], f"{ys[-1]:.1f}", color=color, va="center", fontproperties=font(10.6, True))
    fig.text(.029, .045, "各点取 3 个随机种子的均值。每个出口独立分类，图中没有执行动态早退，也没有测量延迟。",
             fontproperties=font(10.2), color=sub)
    fig.savefig(HERE / "s101_exits.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    audit()
    df = pd.concat([pd.read_csv(HERE / f) for f in ("s101_probe.csv", "s101_extra.csv")])
    assert not df.duplicated(["arm", "seed", "case"]).any()
    assert len(df) == 429 and df.arm.nunique() == 11
    assert (df.groupby(["arm", "seed"]).size() == 13).all()
    assert (df.groupby(["arm", "case"]).size() == 3).all()
    assert not df.isna().any().any()
    assert ((df.iloc[:, 3:] >= 0) & (df.iloc[:, 3:] <= 1)).all().all()
    for stat in ("mean", "std"):
        table = df.groupby(["arm", "case"]).f1_e3.agg(stat).unstack() * 100
        print(stat, table.round(2).to_string(), sep="\n")
    plot(df)


if __name__ == "__main__":
    main()
