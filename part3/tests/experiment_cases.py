"""Tiny generated fixtures. NEVER research data/checkpoints/results."""
import hashlib
from pathlib import Path
import numpy as np
from adaptivehar_part3.data_io import digest
from adaptivehar_part3.model_io import PreparedModel
from adaptivehar_part3.mock import MockStagedModel


def file_entry(path):
    return {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def fixture_plan(tmp_path, seeds=(1,)):
    schema = {"input_shape": [16, 6], "channels": [f"c{i}" for i in range(6)], "classes": ["a", "b", "c"]}
    datasets = {}
    for split in ("validation", "test"):
        datasets[split] = []
        x = np.random.default_rng(18).normal(size=(4, 16, 6)).astype(np.float32)
        for condition in ("clean", "missing"):
            observed = x.copy()
            if condition == "missing": observed[:, :, :2] = np.nan
            mask = np.isfinite(observed)
            path = tmp_path/f"{split}_{condition}.npz"
            np.savez(path, X=np.nan_to_num(observed), X_observed=observed, valid_mask=mask,
                y=np.array([0, 1, 2, 1], dtype=np.int64), sample_id=np.array([f"{split}-{condition}-{i}" for i in range(4)]),
                source_sample_id=np.array([f"{split}-source-{i}" for i in range(4)]),
                subject_id=np.array([split+"-subject"]*4), session_id=np.array([split+"-session"]*4))
            datasets[split].append({"id": condition, "split": split, "purpose": "synthetic_fixture", "file": file_entry(path),
                "schema_sha256": digest(schema), "condition": condition, "severity": 0 if condition == "clean" else 1,
                "corruption_instance": f"fixed-{split}-{condition}", "input_space": "physical_imputed", "quality_observation": "raw_observed"})
    models = []
    for seed in seeds:
        for variant in ("baseline", "physics", "diffusion"):
            path = tmp_path/f"fixture_{variant}_{seed}.txt"; path.write_text("mock parameters; not a real checkpoint", encoding="utf-8")
            cost = MockStagedModel(seed).cost_profile()
            models.append({"id": f"{variant}_{seed}", "seed": seed, "variant": variant,
                "purpose": "synthetic_fixture", "observer_enabled": False, "checkpoint": file_entry(path),
                "schema_sha256": digest(schema), "backend": "mock_fixture", "format": "mock_fixture",
                "normalization": {"mode": "identity", "input_space": "physical_imputed"},
                "controlled_training_settings": {"architecture": "mock", "group_dropout": {"enabled": False, "fixture_only": True}},
                "cost_profile": {"macs": dict(cost.macs), "source": cost.source, "excluded_operations": cost.excluded_operations}})
    return {"schema_version": 1, "schema": schema, "models": models, "data": datasets,
        "quality": {"groups": {"hand": [0, 1], "chest": [2, 3], "ankle": [4, 5]}, "suspected_failure_missing_ratio": .8},
        "search": {"confidence_grid": [0., 1.], "quality_candidates": [{"max_missing_ratio": 0., "max_group_missing_ratio": 0.}],
                   "macro_f1_tolerance": 0., "condition_weights": {"clean": 1., "missing": 1.}},
        "measurement": {"warmup_iterations": 1, "repeats": 2, "schedule_seed": 41, "threads": 1}}


def mock_loader(base, spec, schema):
    model = MockStagedModel(spec["seed"])
    return PreparedModel(spec, model, model.cost_profile())
