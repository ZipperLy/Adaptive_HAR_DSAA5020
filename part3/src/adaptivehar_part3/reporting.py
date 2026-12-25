"""Export seed summaries and static figures only from completed execution artifacts."""
from collections import defaultdict
from pathlib import Path
import os
import numpy as np

from .data_io import read_json
from .experiments import write_csv


def aggregate_seeds(summaries):
    if not summaries or len({r["purpose"] for r in summaries}) != 1:
        raise ValueError("One nonempty result purpose required; never mix fixture/research results")
    # First collapse repeated timing rounds inside each training seed. Then
    # estimate cross-seed spread, never treat repeats as independent seeds.
    by_seed = defaultdict(list)
    for r in summaries:
        by_seed[(r["variant"], r["strategy_role"], r["condition_id"], r["training_seed"])].append(r)
    collapsed = []
    fields = ("accuracy", "macro_f1", "mean_latency_ms", "p95_latency_ms", "mean_macs",
              "exit1_fraction", "exit2_fraction", "exit3_fraction")
    for key, rows in by_seed.items():
        values = {f: float(np.mean([r[f] for r in rows])) if all(r[f] is not None for r in rows) else None for f in fields}
        collapsed.append((key, values))
    groups = defaultdict(list)
    for key, values in collapsed: groups[key[:3]].append(values)
    result = []
    for key, rows in sorted(groups.items()):
        item = dict(zip(("variant", "strategy_role", "condition_id"), key)); item["training_seeds"] = len(rows)
        item["purpose"] = summaries[0]["purpose"]
        for f in fields:
            values = [r[f] for r in rows]
            item[f+"_mean"] = float(np.mean(values)) if all(v is not None for v in values) else None
            item[f+"_std_across_seeds"] = float(np.std(values, ddof=1)) if len(values) > 1 and all(v is not None for v in values) else None
        result.append(item)
    return result


def plot_run(run_directory, output_directory):
    run = Path(run_directory)
    manifest = read_json(run/"run_manifest.json")
    if manifest["status"] != "completed": raise ValueError("Only completed runs can be plotted")
    summaries = read_json(run/"metrics.json")
    if not summaries: raise ValueError("No measured results to plot")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2]/".matplotlib-experiments"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    target = Path(output_directory); target.mkdir(parents=True, exist_ok=False)
    aggregated = aggregate_seeds(summaries)
    write_csv(target/"aggregate_by_seed.csv", aggregated)
    marker = "SYNTHETIC FUNCTIONAL FIXTURE — NOT HAR RESULTS" if manifest["purpose"] == "synthetic_fixture" else "Measured execution"
    # Plot every model/condition/repeat; retain the provenance in CSV/JSON.
    colors = {"full": "#334155", "confidence_only": "#2563eb", "quality_aware": "#ea580c"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for role, color in colors.items():
        rows = [r for r in summaries if r["strategy_role"] == role]
        for ax, metric in zip(axes, ("accuracy", "macro_f1")):
            valid = [r for r in rows if r["mean_macs"] is not None]
            ax.scatter([r["mean_macs"] for r in valid], [r[metric] for r in valid], color=color, label=role, alpha=.7)
            ax.set(xlabel="Estimated model MACs", ylabel=metric); ax.legend()
    cells = defaultdict(list)
    for row in summaries: cells[(row["model_id"],row["condition_id"],row["repeat_id"])].append(row)
    for rows in cells.values():
        ordered = sorted([r for r in rows if r["mean_macs"] is not None],key=lambda r:r["mean_macs"])
        for ax, metric in zip(axes,("accuracy","macro_f1")):
            ax.plot([r["mean_macs"] for r in ordered],[r[metric] for r in ordered],color="gray",alpha=.3,linewidth=.7)
    fig.suptitle(marker); fig.tight_layout(); fig.savefig(target/"performance_compute.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for role, color in colors.items():
        rows = [r for r in summaries if r["strategy_role"] == role]
        axes[0].scatter([r["mean_latency_ms"] for r in rows], [r["macro_f1"] for r in rows], label=role, color=color)
        axes[1].scatter([r["mean_latency_ms"] for r in rows], [r["p95_latency_ms"] for r in rows], label=role, color=color)
    axes[0].set(xlabel="Mean measured latency (ms)", ylabel="Macro-F1")
    axes[1].set(xlabel="Mean measured latency (ms)", ylabel="P95 measured latency (ms)")
    for ax in axes: ax.legend()
    fig.suptitle(marker); fig.tight_layout(); fig.savefig(target/"latency_tradeoff.png", dpi=160); plt.close(fig)
    conditions = sorted({r["condition_id"] for r in summaries})
    condition_labels = {r["condition_id"]:f'{r["condition"]}/{r["severity"]}' for r in summaries}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    # Separate lines per variant, seed, role; timing repeats averaged, no
    # interpolation or invented unmeasured anomaly strengths.
    for variant in sorted({r["variant"] for r in summaries}):
        for role in colors:
            rows = [r for r in summaries if r["variant"] == variant and r["strategy_role"] == role]
            values = [np.mean([r["macro_f1"] for r in rows if r["condition_id"] == c]) for c in conditions]
            axes[0].plot([condition_labels[c] for c in conditions], values, marker="o", label=f"{variant}/{role}")
    axes[0].set(ylabel="Macro-F1 (mean across available seeds/rounds)", xlabel="Condition / declared strength")
    fractions = [np.mean([r[f"exit{i}_fraction"] for r in summaries if r["strategy_role"] == role]) for role in colors for i in (1, 2, 3)]
    bottom = np.zeros(3)
    for i in range(3):
        values = fractions[i::3]; axes[1].bar(list(colors), values, bottom=bottom, label=f"Exit {i+1}"); bottom += values
    axes[1].set(ylabel="Mean exit fraction (equal cell weighting)"); axes[1].legend()
    axes[0].tick_params(axis="x", rotation=30); axes[0].legend(fontsize=6)
    fig.suptitle(marker); fig.tight_layout(); fig.savefig(target/"conditions_exits.png", dpi=160); plt.close(fig)
    return target
