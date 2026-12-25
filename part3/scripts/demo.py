"""Run synthetic FUNCTIONAL TESTS, never PAMAP2 experiments."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.logging import write_functional_run
from adaptivehar_part3.mock import MockStagedModel
from adaptivehar_part3.policies import Policy, PolicyConfig
from adaptivehar_part3.quality import QualityConfig, QualityExtractor


def run_demo(config: dict, output: Path):
    rng = np.random.default_rng(config["seed"])
    shape = tuple(config["input_shape"])
    t = np.linspace(0, 2 * np.pi, shape[0])
    clean = np.repeat((0.02 * np.sin(t))[:, None], shape[1], axis=1)
    clean += rng.normal(0, 0.001, shape)
    missing = clean.copy()
    missing[:, :2] = np.nan
    noisy = clean + rng.normal(0, 4, shape)
    absent = np.full(shape, np.nan)
    signals = {"functional-clean": clean, "functional-missing": missing,
               "functional-noisy": noisy, "functional-all-missing": absent}
    qc = dict(config["quality"])
    qc["groups"] = {k: tuple(v) for k, v in qc["groups"].items()}
    extractor = QualityExtractor(QualityConfig(**qc))
    model = MockStagedModel(seed=config["seed"], input_shape=shape)
    thresholds = tuple(config["confidence_thresholds"])
    policies = [PolicyConfig(Policy.FULL), PolicyConfig(Policy.CONFIDENCE, thresholds),
                PolicyConfig(Policy.QUALITY, thresholds, **config["quality_policy"])]
    records = []
    for policy in policies:
        engine = InferenceEngine(model, policy, quality_extractor=extractor,
                                 cost_profile=model.cost_profile())
        for sample_id, observed in signals.items():
            # SYNTHETIC fixture repair only. Production preprocessing belongs
            # to Part 1; engine itself never fills missing model inputs.
            x = np.nan_to_num(observed, nan=0, posinf=0, neginf=0).astype(np.float32)
            records.append(engine.predict_one(x, sample_id=sample_id, observed=observed))
    # An extra, explicitly forced route makes Exit 2 visible in this demo.
    exit2 = InferenceEngine(model, PolicyConfig(Policy.CONFIDENCE, (1.0, 0.0)),
                            cost_profile=model.cost_profile())
    records.append(exit2.predict_one(clean.astype(np.float32), sample_id="functional-forced-exit2"))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    write_functional_run(output, records, metadata={
        "config": config, "config_sha256": digest, "seed": config["seed"],
        "model": "untrained_numpy_mock", "dataset": "synthetic_not_pamap2",
        "python": platform.python_version(), "numpy": np.__version__,
        "policy_configs": [asdict(p) for p in policies],
        "reproducibility": "Predictions/routes/features/MACs reproducible; wall-clock latency is not deterministic",
    })
    return records


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs" / "functional_demo.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config.get("purpose") != "synthetic_functional_test_only":
        parser.error("This entry point only accepts synthetic functional configurations")
    if args.seed is not None:
        config["seed"] = args.seed
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or root / "outputs" / f"functional_demo_{stamp}_{uuid4().hex[:8]}"
    records = run_demo(config, output)
    print("FUNCTIONAL TEST ONLY — synthetic signals + untrained NumPy mock; NOT PAMAP2 results")
    for r in records:
        print(f"{r.sample_id}: {r.policy}, exit={r.exit_id}, stages={r.executed_stages}, estimated_macs={r.estimated_macs}")
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
