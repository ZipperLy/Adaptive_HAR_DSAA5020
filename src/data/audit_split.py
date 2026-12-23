"""Step 1: 9-subject PAMAP2 class coverage audit and deterministic 6/1/2 split selection."""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Tuple

import numpy as np

from src.data.common import (
    CHANNEL_NAMES,
    IMU_GROUPS,
    assert_adaptivehar_env,
    load_config,
    load_subject_segments,
    save_meta,
    verify_raw_files,
    window_segments,
)


def audit_subjects(cfg: Dict[str, Any]) -> Tuple[Dict[int, Dict[int, int]], Dict[int, Dict[int, int]]]:
    """Compute per-subject 50 Hz sample counts and 128-step window counts across all 12 classes."""
    raw_dir = cfg["raw_data_dir"]
    subjects: List[int] = [int(s) for s in cfg["subjects"]]
    protocol_activities: List[int] = [int(a) for a in cfg["protocol_activities"]]
    win_size = int(cfg["window_size"])
    stride = int(cfg["window_stride"])

    verify_raw_files(raw_dir, subjects)

    sample_counts: Dict[int, Dict[int, int]] = {}
    window_counts: Dict[int, Dict[int, int]] = {}

    for sid in subjects:
        segments = load_subject_segments(raw_dir, sid, cfg)
        s_cnt = {a: 0 for a in protocol_activities}
        for seg in segments:
            s_cnt[int(seg["activity_id"])] += int(seg["signal"].shape[0])
        sample_counts[sid] = s_cnt

        _, y, _, _ = window_segments(segments, window_size=win_size, stride=stride)
        w_cnt = {}
        for label_idx, act_id in enumerate(protocol_activities):
            w_cnt[act_id] = int(np.sum(y == label_idx))
        window_counts[sid] = w_cnt

    return sample_counts, window_counts


def print_audit_table(
    counts: Dict[int, Dict[int, int]],
    protocol_activities: List[int],
    activity_names: Dict[Any, str],
    title: str,
) -> None:
    """Print a clean formatted table of subjects x 12 activities."""
    print(f"\n=== {title} ===")
    act_headers = [f"{a}:{str(activity_names.get(a, activity_names.get(str(a), a)))[:7]}" for a in protocol_activities]
    header = f"{'Subj':>6} | " + " | ".join(f"{h:>9}" for h in act_headers) + " |   Total | Cov"
    print(header)
    print("-" * len(header))
    for sid in sorted(counts.keys()):
        row_vals = [counts[sid][a] for a in protocol_activities]
        total = sum(row_vals)
        cov = sum(1 for v in row_vals if v > 0)
        vals_str = " | ".join(f"{v:>9d}" for v in row_vals)
        print(f"{sid:>6} | {vals_str} | {total:>7d} | {cov:>2d}/12")


def select_6_1_2_split(
    window_counts: Dict[int, Dict[int, int]],
    protocol_activities: List[int],
) -> Tuple[List[int], List[int], List[int]]:
    """Select deterministic 6 Train / 1 Val / 2 Test split with 12/12 coverage in every split."""
    subjects = sorted(window_counts.keys())
    full_cov_subjects = [
        sid for sid in subjects if all(window_counts[sid][a] > 0 for a in protocol_activities)
    ]

    if len(full_cov_subjects) < 3:
        raise RuntimeError(
            f"Need at least 3 full-coverage (12/12 classes) subjects for 1 Val + 2 Test, "
            f"but only found {len(full_cov_subjects)}: {full_cov_subjects}."
        )

    best_score = None
    best_split = None

    for val_sid in full_cov_subjects:
        remaining_full = [s for s in full_cov_subjects if s != val_sid]
        for test_pair in itertools.combinations(remaining_full, 2):
            test_set = set(test_pair) | {val_sid}
            train_subjs = [s for s in subjects if s not in test_set]

            train_min = min(
                sum(window_counts[s][a] for s in train_subjs) for a in protocol_activities
            )
            if train_min == 0:
                continue

            val_min = min(window_counts[val_sid][a] for a in protocol_activities)
            test_min = min(
                sum(window_counts[s][a] for s in test_pair) for a in protocol_activities
            )
            val_total = sum(window_counts[val_sid].values())
            test_total = sum(sum(window_counts[s].values()) for s in test_pair)

            # Maximize bottleneck class counts across val/test while keeping train strong
            score = (
                min(val_min, test_min),
                val_min + test_min,
                train_min,
                min(val_total, test_total),
                -val_sid,
                -test_pair[0],
                -test_pair[1],
            )
            if best_score is None or score > best_score:
                best_score = score
                best_split = (sorted(train_subjs), [val_sid], sorted(list(test_pair)))

    if best_split is None:
        raise RuntimeError("Could not find a valid 6/1/2 split covering all 12 classes.")

    train_subjs, val_subjs, test_subjs = best_split
    assert len(train_subjs) == 6
    assert len(val_subjs) == 1
    assert len(test_subjs) == 2
    assert set(train_subjs).isdisjoint(val_subjs)
    assert set(train_subjs).isdisjoint(test_subjs)
    assert set(val_subjs).isdisjoint(test_subjs)

    for name, grp in [("train", train_subjs), ("val", val_subjs), ("test", test_subjs)]:
        for a in protocol_activities:
            cnt = sum(window_counts[s][a] for s in grp)
            assert cnt > 0, f"Split '{name}' missing protocol activity {a}!"

    return train_subjs, val_subjs, test_subjs


def main() -> None:
    assert_adaptivehar_env()
    cfg = load_config()
    protocol_activities = [int(a) for a in cfg["protocol_activities"]]
    activity_names = {int(k): str(v) for k, v in cfg["activity_names"].items()}

    sample_counts, window_counts = audit_subjects(cfg)
    print_audit_table(
        sample_counts, protocol_activities, activity_names, "50 Hz Sample Counts (9 Subjects x 12 Classes)"
    )
    print_audit_table(
        window_counts,
        protocol_activities,
        activity_names,
        f"Window Counts ({cfg['window_size']} steps, stride {cfg['window_stride']})",
    )

    train_subjs, val_subjs, test_subjs = select_6_1_2_split(window_counts, protocol_activities)
    print(f"\nSelected 6/1/2 Split:")
    print(f"  Train (6): {train_subjs}")
    print(f"  Val   (1): {val_subjs}")
    print(f"  Test  (2): {test_subjs}")

    meta = {
        "version": "v1_official",
        "acc_scale": cfg["acc_scale"],
        "raw_fs_hz": int(cfg["raw_fs_hz"]),
        "target_fs_hz": int(cfg["target_fs_hz"]),
        "window_size": int(cfg["window_size"]),
        "window_stride": int(cfg["window_stride"]),
        "num_channels": 18,
        "channel_names": CHANNEL_NAMES,
        "imu_groups": {k: [v.start, v.stop] for k, v in IMU_GROUPS.items()},
        "protocol_activities": protocol_activities,
        "label_to_activity_id": {str(i): int(a) for i, a in enumerate(protocol_activities)},
        "activity_id_to_label": {str(a): int(i) for i, a in enumerate(protocol_activities)},
        "activity_names": {str(a): activity_names[a] for a in protocol_activities},
        "label_names": {str(i): activity_names[a] for i, a in enumerate(protocol_activities)},
        "split": {
            "train_subjects": train_subjs,
            "val_subjects": val_subjs,
            "test_subjects": test_subjs,
        },
        "audit": {
            "sample_counts_50hz": {str(s): {str(a): int(v) for a, v in d.items()} for s, d in sample_counts.items()},
            "window_counts": {str(s): {str(a): int(v) for a, v in d.items()} for s, d in window_counts.items()},
        },
        "seed": int(cfg["seed"]),
    }
    meta_path = save_meta(meta, f"{cfg['output_dir']}/meta.json")
    print(f"Saved metadata and split to: {meta_path}")


if __name__ == "__main__":
    main()
