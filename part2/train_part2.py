"""Train and evaluate the AdaptiveHAR Part 2 models across training splits."""

import argparse
import csv
import json
import os
import platform
import time
from importlib import metadata
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from efficienthar_lite.liteattcnn import LiteAttCNNConfig, build_liteattcnn_multi_exit


TRAIN_SPLITS = {
    "baseline": "train_baseline_6subj",
    "physics": "train_physics_30subj",
    "diffusion": "train_diffusion_aug",
}
SEEDS = (42, 43, 44)
DROPOUT_CANDIDATES = (0.30, 0.65)
SEVERITIES = ("mild", "mid", "severe")
CORRUPTIONS = ("gaussian_noise", "missing_burst", "sensor_failure")
EXITS = ("exit1", "exit2", "exit3")
CLASSES = np.arange(12)
BATCH_SIZE = 64
EPOCHS = 30
MIXUP_ALPHA = 0.2
START_FROM_EPOCH = 5


class TrainingBatches(keras.utils.PyDataset):
    """Pair the window order and mixup randomness across dropout conditions."""

    def __init__(self, x, y, seed, dropout, noise_jitter_std=0.0, batch_size=BATCH_SIZE):
        super().__init__()
        self.x = x
        self.y = np.eye(len(CLASSES), dtype=np.float32)[y]
        self.seed = seed
        self.dropout = dropout
        self.noise_jitter_std = float(noise_jitter_std)
        self.batch_size = int(batch_size)
        self.epoch = 0
        self.order = np.random.default_rng([seed, self.epoch, 0]).permutation(len(x))

    def __len__(self):
        return len(self.x) // self.batch_size

    def __getitem__(self, index):
        batch = self.order[index * self.batch_size : (index + 1) * self.batch_size]
        x, y = self.x[batch], self.y[batch]
        mix_rng = np.random.default_rng([self.seed, self.epoch, index, 1])
        partners = mix_rng.permutation(len(batch))
        weight = mix_rng.beta(MIXUP_ALPHA, MIXUP_ALPHA, size=len(batch)).astype("float32")
        weight = np.maximum(weight, 1 - weight)[:, None]
        x = weight[:, :, None] * x + (1 - weight[:, :, None]) * x[partners]
        y = weight * y + (1 - weight) * y[partners]

        keep_channels = None
        if self.dropout:
            # Apply the mask after mixup so its paired sample cannot refill the failed IMU.
            mask_rng = np.random.default_rng([self.seed, self.epoch, index, 2])
            affected = np.flatnonzero(mask_rng.random(len(batch)) < self.dropout)
            keep = np.ones((len(batch), 3), dtype=bool)
            keep[affected, mask_rng.integers(3, size=len(affected))] = False
            keep_channels = np.repeat(keep, 6, axis=1)[:, None, :]

        if self.noise_jitter_std > 0.0:
            # Optional compound robustness: sample per-window jitter sigma in [0, max_std]
            # on active channels while preserving exact 0.0 fill on dropped IMU groups.
            noise_rng = np.random.default_rng([self.seed, self.epoch, index, 3])
            sigmas = noise_rng.uniform(0.0, self.noise_jitter_std, size=(len(batch), 1, 1)).astype(
                np.float32
            )
            noise = noise_rng.normal(0.0, 1.0, size=x.shape).astype(np.float32) * sigmas
            x = x + noise

        if keep_channels is not None:
            x = x * keep_channels
        return x, {name: y for name in EXITS}

    def on_epoch_end(self):
        self.epoch += 1
        self.order = np.random.default_rng([self.seed, self.epoch, 0]).permutation(
            len(self.x)
        )


def load_windows(data_dir, name, expected_subjects, forbidden_subjects=()):
    with np.load(data_dir / f"{name}.npz", allow_pickle=False) as data:
        x, y, subject_id = (data[key] for key in ("X", "y", "subject_id"))
    if x.shape != (len(y), 18, 128) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"{name}: expected finite float32 X with shape [N, 18, 128]")
    observed_subjects = np.unique(subject_id).tolist()
    if (
        y.shape != (len(x),)
        or y.dtype != np.int64
        or not np.array_equal(np.unique(y), CLASSES)
        or subject_id.shape != y.shape
        or observed_subjects != sorted(expected_subjects)
        or not set(observed_subjects).isdisjoint(forbidden_subjects)
    ):
        raise ValueError(
            f"{name}: invalid labels or subject IDs "
            f"(observed={observed_subjects}, expected={sorted(expected_subjects)})"
        )
    return np.ascontiguousarray(x.transpose(0, 2, 1)), y, subject_id


def get_trials(data_dir, split, subjects, kinds, forbidden_subjects=()):
    clean_x, clean_y, clean_subject = load_windows(
        data_dir, f"{split}_clean", subjects, forbidden_subjects=forbidden_subjects
    )
    yield "clean", clean_x, clean_y
    for kind in kinds:
        for level in SEVERITIES:
            case = f"{kind}_{level}"
            x, y, subject_id = load_windows(
                data_dir, f"{split}_{case}", subjects, forbidden_subjects=forbidden_subjects
            )
            if not np.array_equal(y, clean_y) or not np.array_equal(subject_id, clean_subject):
                raise ValueError(f"{split}_{case}: labels or subject order differ from clean")
            yield case, x, y


def extract_basic_features(x):
    """Window statistics in the order used by the official bundle's data API."""
    return np.concatenate(
        [x.mean(1), x.std(1), x.min(1), x.max(1), np.mean(x ** 2, axis=1)], axis=1
    )


def checkpoint_stem(seed, dropout, noise_jitter_std=0.0):
    stem = f"seed{seed}_p{dropout:.2f}".replace(".", "")
    if noise_jitter_std > 0.0:
        stem += f"_j{noise_jitter_std:.2f}".replace(".", "")
    return stem


def fit_liteattcnn(
    x,
    y,
    x_val,
    y_val,
    seed,
    dropout,
    epochs,
    output,
    monitor="val_loss",
    start_from_epoch=START_FROM_EPOCH,
    noise_jitter_std=0.0,
    batch_size=BATCH_SIZE,
):
    stem = checkpoint_stem(seed, dropout, noise_jitter_std)
    path = output / "models" / f"{stem}.keras"
    if path.is_file():
        print(f"Reusing finished checkpoint {path.name}", flush=True)
        return path

    start = time.perf_counter()
    keras.utils.clear_session()
    keras.utils.set_random_seed(seed)
    train = TrainingBatches(
        x,
        y,
        seed,
        dropout,
        noise_jitter_std=noise_jitter_std,
        batch_size=batch_size,
    )
    config = LiteAttCNNConfig.DEFAULT.copy()
    config["final_dropout"] = config.pop("dropout_rate")
    model = build_liteattcnn_multi_exit((128, 18), len(CLASSES), **config)
    print(
        f"Training {stem} on {next(model.parameters()).device}: "
        f"{epochs} epochs x {len(train)} batches (bs={batch_size}), "
        f"{model.count_params():,} parameters, monitor={monitor} (start_ep={start_from_epoch})",
        flush=True,
    )
    warmup = min(5 * len(train), (epochs * len(train)) // 4)
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0,
        decay_steps=max(1, epochs * len(train) - warmup),
        alpha=0.001,
        warmup_target=0.001,
        warmup_steps=warmup,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(schedule, weight_decay=5e-4),
        loss={name: keras.losses.CategoricalCrossentropy(label_smoothing=0.1) for name in EXITS},
        loss_weights=dict(zip(EXITS, (0.3, 0.3, 0.4))),
        metrics={name: [keras.metrics.CategoricalAccuracy(name="accuracy")] for name in EXITS},
        jit_compile=False,
    )
    val_targets = np.eye(len(CLASSES), dtype=np.float32)[y_val]
    monitor_mode = "min" if "loss" in monitor else "max"
    effective_start = min(max(0, int(start_from_epoch)), max(0, epochs - 1))
    history_obj = model.fit(
        train,
        validation_data=(x_val, {name: val_targets for name in EXITS}),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[
            keras.callbacks.TerminateOnNaN(raise_error=True),
            keras.callbacks.EarlyStopping(
                monitor=monitor,
                mode=monitor_mode,
                patience=epochs,
                start_from_epoch=effective_start,
                restore_best_weights=True,
            ),
            keras.callbacks.CSVLogger(output / "history" / f"{stem}.csv"),
        ],
        verbose=2,
    )

    series = history_obj.history[monitor][effective_start:]
    best_offset = int(np.argmin(series) if monitor_mode == "min" else np.argmax(series))
    best_epoch = effective_start + best_offset + 1
    best_value = float(series[best_offset])

    temporary = path.with_suffix(".partial.keras")
    model.save(temporary)
    expected = model.predict(x_val[:16], batch_size=16, verbose=0)
    restored = keras.saving.load_model(temporary, compile=False, safe_mode=True)
    predictions = restored.predict(x_val[:16], batch_size=16, verbose=0)
    for before, after in zip(expected, predictions, strict=True):
        np.testing.assert_allclose(before, after, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(after.sum(axis=1), 1.0, atol=1e-5)
    # Verify stage cut points required by Part 3 staged inference
    layer_names = {layer.name for layer in restored.layers}
    for required_layer in ("block1_pool", "block2_pool", "exit1", "exit2", "exit3"):
        if required_layer not in layer_names:
            raise ValueError(f"{stem}: missing required stage layer {required_layer}")
    temporary.replace(path)
    print(
        f"Saved {path.name}; best_epoch={best_epoch} ({monitor}={best_value:.4f}); "
        f"{time.perf_counter() - start:.1f}s",
        flush=True,
    )
    return path


def metrics(split, case, model, seed, dropout, exit_name, y, prediction):
    class_f1 = f1_score(y, prediction, labels=CLASSES, average=None, zero_division=0)
    return {
        "split": split,
        "case": case,
        "model": model,
        "seed": seed,
        "dropout_probability": dropout,
        "exit": exit_name,
        "n_windows": len(y),
        "macro_f1": class_f1.mean(),
        "accuracy": accuracy_score(y, prediction),
        **{f"f1_{label}": f1 for label, f1 in enumerate(class_f1)},
    }


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def check_group_mask():
    x = np.linspace(1.0, 2.0, num=BATCH_SIZE * 128 * 18, dtype=np.float32)
    x = x.reshape(BATCH_SIZE, 128, 18)
    y = CLASSES[np.arange(BATCH_SIZE) % len(CLASSES)]
    reference, labels = TrainingBatches(x, y, 42, 0.0)[0]
    masked, masked_labels = TrainingBatches(x, y, 42, 1.0)[0]
    masked = masked.reshape(BATCH_SIZE, 128, 3, 6)
    reference = reference.reshape(BATCH_SIZE, 128, 3, 6)
    zero = (masked == 0).all(axis=(1, 3))
    np.testing.assert_array_equal(zero.sum(1), 1)
    np.testing.assert_array_equal(masked.transpose(0, 2, 1, 3)[~zero],
                                  reference.transpose(0, 2, 1, 3)[~zero])
    for name in EXITS:
        np.testing.assert_array_equal(labels[name], masked_labels[name])

    # Verify jitter keeps dropped IMU groups strictly zeroed
    jittered, _ = TrainingBatches(x, y, 42, 1.0, noise_jitter_std=0.2)[0]
    jittered = jittered.reshape(BATCH_SIZE, 128, 3, 6)
    zero_j = (jittered == 0).all(axis=(1, 3))
    np.testing.assert_array_equal(zero_j, zero)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--train-split",
        choices=tuple(TRAIN_SPLITS),
        default="baseline",
        help="Training dataset split: baseline (6 real), physics (30 subj), or diffusion (30 subj)",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--monitor",
        choices=("val_loss", "val_exit3_loss", "val_exit3_accuracy"),
        default="val_loss",
        help="Validation metric monitored for best checkpoint restoration",
    )
    parser.add_argument(
        "--start-from-epoch",
        type=int,
        default=START_FROM_EPOCH,
        help="Warmup epochs skipped before EarlyStopping starts tracking best weights",
    )
    parser.add_argument(
        "--dropout-candidates",
        type=float,
        nargs="+",
        default=list(DROPOUT_CANDIDATES),
        help="Sensor-group dropout probabilities tuned on validation sensor_failure",
    )
    parser.add_argument(
        "--fixed-dropout",
        type=float,
        default=None,
        help="Skip validation dropout sweep and train directly with this dropout probability",
    )
    parser.add_argument(
        "--noise-jitter-std",
        type=float,
        default=0.0,
        help="Optional max Gaussian jitter sigma applied to active channels on group-dropout runs",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(SEEDS),
        help="Random seeds to train and evaluate",
    )
    parser.add_argument(
        "--skip-baseline-cnn",
        action="store_true",
        help="Skip p=0.0 baseline CNN (useful for standalone compound-robustness ablations)",
    )
    parser.add_argument("--skip-rf", action="store_true", help="Skip Random Forest baseline")
    parser.add_argument("--smoke", action="store_true", help="Short smoke test with no test reads")
    parser.add_argument("--allow-cpu", action="store_true", help="Permit a run if CUDA is unavailable")
    args = parser.parse_args()

    use_cuda = torch.cuda.is_available()
    if not use_cuda and not args.allow_cpu:
        raise RuntimeError("CUDA is unavailable. Verify the Torch CUDA install or pass --allow-cpu.")
    torch.set_num_threads(4)
    if use_cuda:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.set_per_process_memory_fraction(0.45)

    meta = json.loads((args.data_dir / "meta.json").read_text(encoding="utf-8"))
    split = meta["split"]
    if meta["version"] != "v1_official" or meta["imu_groups"] != {
        "wrist": [0, 6], "chest": [6, 12], "ankle": [12, 18],
    }:
        raise ValueError("Expected the AdaptiveHAR v1_official data and 3 contiguous IMU groups")
    subject_splits = [subject for subjects in split.values() for subject in subjects]
    if len(set(subject_splits)) != len(subject_splits):
        raise ValueError("Data splits must be subject-disjoint")

    train_dataset_name = TRAIN_SPLITS[args.train_split]
    expected_train_subjects = meta["datasets"][train_dataset_name]["subjects"]
    val_and_test = set(split["val_subjects"]) | set(split["test_subjects"])
    if not set(expected_train_subjects).isdisjoint(val_and_test):
        raise ValueError(f"{train_dataset_name} subjects overlap with val/test splits")
    if not set(split["train_subjects"]).issubset(expected_train_subjects):
        raise ValueError(f"{train_dataset_name} missing real training subjects")

    x, y, _ = load_windows(
        args.data_dir,
        train_dataset_name,
        expected_train_subjects,
        forbidden_subjects=val_and_test,
    )
    x_val, y_val, _ = load_windows(
        args.data_dir,
        "val_clean",
        split["val_subjects"],
        forbidden_subjects=set(expected_train_subjects) | set(split["test_subjects"]),
    )

    seeds = tuple(args.seeds[:1] if args.smoke else args.seeds)
    dropout_candidates = (
        (float(args.fixed_dropout),)
        if args.fixed_dropout is not None
        else tuple(float(p) for p in args.dropout_candidates)
    )

    output = args.output_dir
    for directory in (output / "models", output / "history"):
        directory.mkdir(parents=True, exist_ok=True)
    config = {
        "mode": "smoke" if args.smoke else "formal",
        "os": platform.platform(),
        "python": platform.python_version(),
        "backend": keras.backend.backend(),
        "packages": {name: metadata.version(name) for name in ("keras", "torch", "numpy", "scikit-learn")},
        "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
        "cuda": torch.version.cuda if use_cuda else None,
        "data_version": meta["version"],
        "train_split": args.train_split,
        "train_dataset": train_dataset_name,
        "n_train_windows": int(len(y)),
        "train_subjects_observed": sorted(expected_train_subjects),
        "subjects": split,
        "imu_groups": meta["imu_groups"],
        "label_names": meta["label_names"],
        "input_layout": "NTC",
        "epochs": 1 if args.smoke else int(args.epochs),
        "batch_size": int(args.batch_size),
        "mixup_alpha": MIXUP_ALPHA,
        "seeds": list(seeds),
        "dropout_candidates": list(dropout_candidates),
        "fixed_dropout": args.fixed_dropout,
        "noise_jitter_std": float(args.noise_jitter_std),
        "dropout_fill_normalized": 0.0,
        "checkpoint_monitor": args.monitor,
        "start_from_epoch": int(args.start_from_epoch),
        "skip_baseline_cnn": bool(args.skip_baseline_cnn),
        "skip_rf": bool(args.skip_rf),
        "upstream_revision": "7f1e0738b7f143608634b9b612196d7aab4d282a",
    }
    config_path = output / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Existing results at {output} use a different configuration")
    write_json(config_path, config)
    print(f"{config['backend']} backend, GPU={config['gpu']}, CUDA={config['cuda']}", flush=True)
    print(
        f"Data ({train_dataset_name}): {len(y)} train windows, {len(y_val)} validation windows",
        flush=True,
    )

    if args.smoke:
        check_group_mask()
        train_rows = np.concatenate([np.flatnonzero(y == label)[:8] for label in CLASSES])
        val_rows = np.concatenate([np.flatnonzero(y_val == label)[:4] for label in CLASSES])
        smoke_runs = []
        if not args.skip_baseline_cnn:
            smoke_runs.append((0.0, 0.0))
        smoke_runs.append((dropout_candidates[-1], args.noise_jitter_std))
        for dropout, jitter in smoke_runs:
            fit_liteattcnn(
                x[train_rows],
                y[train_rows],
                x_val[val_rows],
                y_val[val_rows],
                seeds[0],
                dropout,
                1,
                output,
                monitor=args.monitor,
                start_from_epoch=0,
                noise_jitter_std=jitter,
                batch_size=args.batch_size,
            )
        print("Smoke test passed: paired mask, jitter, forward/backward, checkpoint reload.", flush=True)
        return

    tuning_seed = seeds[0]
    validation = list(
        get_trials(
            args.data_dir,
            "val",
            split["val_subjects"],
            ("sensor_failure",),
            forbidden_subjects=set(expected_train_subjects) | set(split["test_subjects"]),
        )
    )
    tuning = []
    checkpoints = {}

    if not args.skip_baseline_cnn:
        checkpoint = fit_liteattcnn(
            x,
            y,
            x_val,
            y_val,
            tuning_seed,
            0.0,
            args.epochs,
            output,
            monitor=args.monitor,
            start_from_epoch=args.start_from_epoch,
            noise_jitter_std=0.0,
            batch_size=args.batch_size,
        )
        checkpoints[tuning_seed, 0.0, 0.0] = checkpoint
        model = keras.saving.load_model(checkpoint, compile=False, safe_mode=True)
        for case, signals, labels in validation:
            exit3 = model.predict(signals, batch_size=args.batch_size, verbose=0)[2]
            tuning.append(
                metrics("val", case, "liteattcnn", tuning_seed, 0.0, "exit3", labels, exit3.argmax(axis=1))
            )
        del model

    for dropout in dropout_candidates:
        checkpoint = fit_liteattcnn(
            x,
            y,
            x_val,
            y_val,
            tuning_seed,
            dropout,
            args.epochs,
            output,
            monitor=args.monitor,
            start_from_epoch=args.start_from_epoch,
            noise_jitter_std=args.noise_jitter_std,
            batch_size=args.batch_size,
        )
        checkpoints[tuning_seed, dropout, args.noise_jitter_std] = checkpoint
        model = keras.saving.load_model(checkpoint, compile=False, safe_mode=True)
        model_label = (
            "liteattcnn_group_dropout_jitter" if args.noise_jitter_std > 0.0 else "liteattcnn"
        )
        for case, signals, labels in validation:
            exit3 = model.predict(signals, batch_size=args.batch_size, verbose=0)[2]
            tuning.append(
                metrics(
                    "val", case, model_label, tuning_seed, dropout, "exit3", labels, exit3.argmax(axis=1)
                )
            )
        del model

    failure_score = {
        str(dropout): float(
            np.mean(
                [
                    row["macro_f1"]
                    for row in tuning
                    if row["dropout_probability"] == dropout and row["case"] != "clean"
                ]
            )
        )
        for dropout in dropout_candidates
    }
    chosen = max(dropout_candidates, key=lambda p: (failure_score[str(p)], -p))
    write_csv(output / "validation.csv", tuning)
    write_json(
        output / "selection.json",
        {
            "train_split": args.train_split,
            "seed": tuning_seed,
            "criterion": "highest mean Exit 3 Macro-F1 over the three validation sensor_failure severities",
            "tie_break": "lower dropout probability",
            "validation_scores": failure_score,
            "selected_dropout_probability": chosen,
            "noise_jitter_std": float(args.noise_jitter_std),
        },
    )
    print(f"Validation selection: p={chosen}, candidate Macro-F1={failure_score}", flush=True)
    del validation

    for seed in seeds[1:]:
        if not args.skip_baseline_cnn:
            checkpoints[seed, 0.0, 0.0] = fit_liteattcnn(
                x,
                y,
                x_val,
                y_val,
                seed,
                0.0,
                args.epochs,
                output,
                monitor=args.monitor,
                start_from_epoch=args.start_from_epoch,
                noise_jitter_std=0.0,
                batch_size=args.batch_size,
            )
        checkpoints[seed, chosen, args.noise_jitter_std] = fit_liteattcnn(
            x,
            y,
            x_val,
            y_val,
            seed,
            chosen,
            args.epochs,
            output,
            monitor=args.monitor,
            start_from_epoch=args.start_from_epoch,
            noise_jitter_std=args.noise_jitter_std,
            batch_size=args.batch_size,
        )

    forests = {}
    if not args.skip_rf:
        print("Fitting random forest baselines before final evaluation", flush=True)
        train_features = extract_basic_features(x)
        for seed in seeds:
            forests[seed] = RandomForestClassifier(n_estimators=300, n_jobs=4, random_state=seed)
            forests[seed].fit(train_features, y)

    test = list(
        get_trials(
            args.data_dir,
            "test",
            split["test_subjects"],
            CORRUPTIONS,
            forbidden_subjects=set(expected_train_subjects) | set(split["val_subjects"]),
        )
    )
    forest_test_features = (
        {case: extract_basic_features(signals) for case, signals, _ in test} if forests else {}
    )
    rows = []
    for seed in seeds:
        if seed in forests:
            for case, _, labels in test:
                prediction = forests[seed].predict(forest_test_features[case])
                rows.append(
                    metrics("test", case, "random_forest", seed, None, "full", labels, prediction)
                )
        eval_specs = []
        if not args.skip_baseline_cnn:
            eval_specs.append((0.0, 0.0, "liteattcnn"))
        robust_name = (
            "liteattcnn_group_dropout_jitter"
            if args.noise_jitter_std > 0.0
            else "liteattcnn_group_dropout"
        )
        eval_specs.append((chosen, args.noise_jitter_std, robust_name))
        for dropout, jitter, model_name in eval_specs:
            checkpoint = checkpoints[seed, dropout, jitter]
            model = keras.saving.load_model(checkpoint, compile=False, safe_mode=True)
            for case, signals, labels in test:
                predictions = model.predict(signals, batch_size=args.batch_size, verbose=0)
                for name, probabilities in zip(EXITS, predictions, strict=True):
                    rows.append(
                        metrics(
                            "test",
                            case,
                            model_name,
                            seed,
                            dropout,
                            name,
                            labels,
                            probabilities.argmax(axis=1),
                        )
                    )
            print(f"Evaluated {checkpoint.name} on {len(test)} test scenarios", flush=True)
            del model
    write_csv(output / "metrics.csv", rows)
    print(f"Finished: wrote {len(rows)} metric rows to {output}", flush=True)


if __name__ == "__main__":
    main()
