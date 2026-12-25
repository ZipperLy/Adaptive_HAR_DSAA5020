"""Pure-evaluation diagnostics for AdaptiveHAR Part 2 checkpoints.

Produces three tables under <output-dir>/diagnostics/:
1. per_imu_failure.csv         -- Fixed single-IMU zeroing (Wrist / Chest / Ankle) on test_clean.
2. flatline_generalization.csv -- Zero vs. flatline sensor-failure generalization on test_clean.
3. val_all_metrics.csv         -- All 3 exits across all available val_* scenarios (Part 3 handoff).
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from train_part2 import (
    BATCH_SIZE,
    CLASSES,
    CORRUPTIONS,
    EXITS,
    SEVERITIES,
    extract_basic_features,
    load_windows,
    write_csv,
)


IMU_SLICES = (
    ("wrist", slice(0, 6)),
    ("chest", slice(6, 12)),
    ("ankle", slice(12, 18)),
)
FAILURE_WINDOW_PROBS = {
    "mild": 0.30,
    "mid": 0.65,
    "severe": 1.00,
}


def parse_checkpoint_name(path: Path):
    """Parse seed, dropout probability, and optional jitter std from checkpoint stem."""
    m = re.fullmatch(r"seed(\d+)_p(\d+)(?:_j(\d+))?", path.stem)
    if not m:
        raise ValueError(f"Unrecognized checkpoint filename: {path.name}")
    seed = int(m.group(1))
    dropout = int(m.group(2)) / 100.0
    jitter = int(m.group(3)) / 100.0 if m.group(3) else 0.0
    if dropout == 0.0 and jitter == 0.0:
        model_name = "liteattcnn"
    elif jitter > 0.0:
        model_name = "liteattcnn_group_dropout_jitter"
    else:
        model_name = "liteattcnn_group_dropout"
    return seed, dropout, jitter, model_name


def apply_sensor_failure_ntc(x_clean_ntc, window_prob, seed, failure_mode):
    """Replicate data_api._apply_corruption_np sensor_failure exactly on [N, 128, 18]."""
    x_out = np.array(x_clean_ntc, dtype=np.float32, copy=True)
    n = x_out.shape[0]
    rng = np.random.default_rng(int(seed))
    fail_hits = rng.random(n) < float(window_prob)
    if n > 0 and window_prob > 0.0 and not fail_hits.any():
        fail_hits[0] = True

    group_slices = [sl for _, sl in IMU_SLICES]
    failed_indices = np.flatnonzero(fail_hits)
    chosen_groups = rng.integers(0, len(group_slices), size=failed_indices.shape[0])
    for idx, g_idx in zip(failed_indices, chosen_groups):
        sl = group_slices[int(g_idx)]
        if failure_mode == "zero":
            x_out[idx, :, sl] = 0.0
        elif failure_mode == "flatline":
            x_out[idx, :, sl] = x_out[idx, 0:1, sl]
        else:
            raise ValueError(f"Unsupported failure_mode={failure_mode}")
    return x_out


def apply_fixed_imu_failure_ntc(x_clean_ntc, imu_slice, failure_mode):
    x_out = np.array(x_clean_ntc, dtype=np.float32, copy=True)
    if failure_mode == "zero":
        x_out[:, :, imu_slice] = 0.0
    elif failure_mode == "flatline":
        x_out[:, :, imu_slice] = x_out[:, 0:1, imu_slice]
    else:
        raise ValueError(f"Unsupported failure_mode={failure_mode}")
    return x_out


def metric_row(split, case, model, seed, dropout, jitter, exit_name, y, prediction):
    class_f1 = f1_score(y, prediction, labels=CLASSES, average=None, zero_division=0)
    return {
        "split": split,
        "case": case,
        "model": model,
        "seed": seed,
        "dropout_probability": dropout,
        "noise_jitter_std": jitter,
        "exit": exit_name,
        "n_windows": len(y),
        "macro_f1": float(class_f1.mean()),
        "accuracy": float(accuracy_score(y, prediction)),
        **{f"f1_{label}": float(val) for label, val in enumerate(class_f1)},
    }


def verify_stage_interface(model, name):
    layer_names = {layer.name for layer in model.layers}
    missing = [k for k in ("block1_pool", "block2_pool", "exit1", "exit2", "exit3") if k not in layer_names]
    if missing:
        raise ValueError(f"{name}: missing stage interface layers {missing}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--include-rf", action="store_true", help="Also evaluate 3-seed Random Forest")
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    if not use_cuda and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable. Pass --allow-cpu to run diagnostics on CPU.")
    torch.set_num_threads(4)
    if use_cuda:
        torch.cuda.set_per_process_memory_fraction(0.45)

    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    split = meta["split"]
    eval_meta = meta["eval_benchmarks"]

    models_dir = args.output_dir / "models"
    model_paths = sorted(models_dir.glob("*.keras"))
    if not model_paths:
        raise FileNotFoundError(f"No .keras checkpoints found in {models_dir}")

    diag_dir = args.output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    # Load test_clean and verify deterministic sensor_failure replication against official severe file
    x_test_clean, y_test, subj_test = load_windows(args.data_dir, "test_clean", split["test_subjects"])
    x_test_sf_severe, _, _ = load_windows(args.data_dir, "test_sensor_failure_severe", split["test_subjects"])
    repro_zero_severe = apply_sensor_failure_ntc(
        x_test_clean,
        FAILURE_WINDOW_PROBS["severe"],
        eval_meta["test_sensor_failure_severe"]["seed"],
        "zero",
    )
    np.testing.assert_allclose(repro_zero_severe, x_test_sf_severe, rtol=1e-6, atol=1e-6)
    print("Verified exact deterministic match with official test_sensor_failure_severe.npz", flush=True)

    # Build fixed per-IMU failure scenarios
    per_imu_cases = [("clean", x_test_clean)]
    for imu_name, sl in IMU_SLICES:
        per_imu_cases.append((f"fail_{imu_name}_zero", apply_fixed_imu_failure_ntc(x_test_clean, sl, "zero")))
        per_imu_cases.append((f"fail_{imu_name}_flatline", apply_fixed_imu_failure_ntc(x_test_clean, sl, "flatline")))

    # Build seeded zero vs flatline generalization scenarios
    flatline_cases = [("clean", x_test_clean)]
    for level in SEVERITIES:
        seed_val = eval_meta[f"test_sensor_failure_{level}"]["seed"]
        prob = FAILURE_WINDOW_PROBS[level]
        flatline_cases.append(
            (f"sensor_failure_zero_{level}", apply_sensor_failure_ntc(x_test_clean, prob, seed_val, "zero"))
        )
        flatline_cases.append(
            (f"sensor_failure_flatline_{level}", apply_sensor_failure_ntc(x_test_clean, prob, seed_val, "flatline"))
        )

    # Load all available validation scenarios for Part 3 handoff
    val_cases = []
    val_clean_x, val_clean_y, val_clean_subj = load_windows(args.data_dir, "val_clean", split["val_subjects"])
    val_cases.append(("clean", val_clean_x, val_clean_y))
    for kind in CORRUPTIONS:
        for level in SEVERITIES:
            case = f"{kind}_{level}"
            candidate = args.data_dir / f"val_{case}.npz"
            if candidate.is_file():
                vx, vy, vsubj = load_windows(args.data_dir, f"val_{case}", split["val_subjects"])
                if not np.array_equal(vy, val_clean_y) or not np.array_equal(vsubj, val_clean_subj):
                    raise ValueError(f"val_{case}: labels or subject order differ from val_clean")
                val_cases.append((case, vx, vy))
    print(f"Loaded {len(val_cases)} validation scenarios for Part 3 handoff", flush=True)

    per_imu_rows = []
    flatline_rows = []
    val_rows = []

    if args.include_rf:
        run_cfg_path = args.output_dir / "run_config.json"
        run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))
        train_name = run_cfg.get("train_dataset", "train_baseline_6subj")
        expected_train_subjects = meta["datasets"][train_name]["subjects"]
        x_tr, y_tr, _ = load_windows(args.data_dir, train_name, expected_train_subjects)
        train_feats = extract_basic_features(x_tr)
        seeds = run_cfg.get("seeds", [42, 43, 44])
        per_imu_rf_feats = {name: extract_basic_features(sig) for name, sig in per_imu_cases}
        flat_rf_feats = {name: extract_basic_features(sig) for name, sig in flatline_cases}
        for seed in seeds:
            rf = RandomForestClassifier(n_estimators=300, n_jobs=4, random_state=seed)
            rf.fit(train_feats, y_tr)
            for case, _ in per_imu_cases:
                pred = rf.predict(per_imu_rf_feats[case])
                per_imu_rows.append(metric_row("test", case, "random_forest", seed, None, 0.0, "full", y_test, pred))
            for case, _ in flatline_cases:
                pred = rf.predict(flat_rf_feats[case])
                flatline_rows.append(metric_row("test", case, "random_forest", seed, None, 0.0, "full", y_test, pred))
            print(f"Evaluated RF seed={seed} on per-IMU and flatline diagnostics", flush=True)

    for ckpt in model_paths:
        seed, dropout, jitter, model_name = parse_checkpoint_name(ckpt)
        keras.utils.clear_session()
        model = keras.saving.load_model(ckpt, compile=False, safe_mode=True)
        verify_stage_interface(model, ckpt.name)

        for case, signals in per_imu_cases:
            preds = model.predict(signals, batch_size=args.batch_size, verbose=0)
            for exit_name, probs in zip(EXITS, preds, strict=True):
                per_imu_rows.append(
                    metric_row("test", case, model_name, seed, dropout, jitter, exit_name, y_test, probs.argmax(axis=1))
                )

        for case, signals in flatline_cases:
            preds = model.predict(signals, batch_size=args.batch_size, verbose=0)
            for exit_name, probs in zip(EXITS, preds, strict=True):
                flatline_rows.append(
                    metric_row("test", case, model_name, seed, dropout, jitter, exit_name, y_test, probs.argmax(axis=1))
                )

        for case, signals, labels in val_cases:
            preds = model.predict(signals, batch_size=args.batch_size, verbose=0)
            for exit_name, probs in zip(EXITS, preds, strict=True):
                val_rows.append(
                    metric_row("val", case, model_name, seed, dropout, jitter, exit_name, labels, probs.argmax(axis=1))
                )

        print(f"Diagnostics finished for {ckpt.name}", flush=True)
        del model

    write_csv(diag_dir / "per_imu_failure.csv", per_imu_rows)
    write_csv(diag_dir / "flatline_generalization.csv", flatline_rows)
    write_csv(diag_dir / "val_all_metrics.csv", val_rows)
    print(
        f"Wrote diagnostics to {diag_dir}: "
        f"per_imu={len(per_imu_rows)}, flatline={len(flatline_rows)}, val_all={len(val_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
