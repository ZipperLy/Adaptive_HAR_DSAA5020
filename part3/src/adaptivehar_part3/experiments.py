"""Frozen-policy paired execution. No threshold search, corruption generation or observers."""
from collections import defaultdict
from dataclasses import asdict
import csv
import importlib.metadata
import json
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import platform
import sys
import re
import numpy as np

from .calibration import quality_config, validate_frozen
from .data_io import check_conditions, checked_file, digest, load_npz, model_inputs, read_json, validate_schema
from .engine import InferenceEngine
from .metrics import classification
from .policies import Policy, PolicyConfig
from .quality import QualityExtractor


VARIANTS = {"baseline", "physics", "diffusion"}


def validate_plan(plan, base, *, fixture=False, require_policies=False, calibration_only=False):
    if plan["schema_version"] != 1: raise ValueError("Expected experiment schema version 1")
    validate_schema(plan["schema"])
    expected_purpose = "synthetic_fixture" if fixture else "research_checkpoint"
    models = plan["models"]
    if not models or len({m["id"] for m in models}) != len(models): raise ValueError("Unique model ids required")
    seeds = defaultdict(set)
    for m in models:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", m["id"]) or m["id"] in (".", ".."):
            raise ValueError("Model id must be a safe single path component")
        if m["purpose"] != expected_purpose or m["observer_enabled"] is not False:
            raise ValueError("Purpose mismatch or runtime observer enabled")
        if type(m["seed"]) is not int or m["variant"] not in VARIANTS: raise ValueError("Invalid training seed/variant")
        if m["variant"] in seeds[m["seed"]]: raise ValueError("Duplicate variant/seed")
        seeds[m["seed"]].add(m["variant"])
        checked_file(base, m["checkpoint"])
        if m["normalization"]["mode"] == "zscore": checked_file(base, m["normalization"]["statistics"])
        if require_policies: checked_file(base, m["frozen_policy"])
    if any(v != VARIANTS for v in seeds.values()): raise ValueError("Each seed needs baseline/physics/diffusion: no partial nine-cell results")
    # Explicit metadata, not an assumed Group Dropout training setting.
    for seed in seeds:
        rows = [m for m in models if m["seed"] == seed]
        settings = [m["controlled_training_settings"] for m in rows]
        if any(not isinstance(s.get("group_dropout"), dict)
               or type(s["group_dropout"].get("enabled")) is not bool
               or (s["group_dropout"]["enabled"] and not isinstance(s["group_dropout"].get("config"), dict)) for s in settings):
            raise ValueError("Group Dropout settings must be supplied explicitly")
        if len({digest(s) for s in settings}) != 1:
            raise ValueError("Core matrix requires matched controlled training settings; use a separate study dimension")
    loaded = {}
    for split in (("validation",) if calibration_only else ("validation", "test")):
        specs = plan["data"][split]
        if not specs: raise ValueError(f"Required {split} data missing")
        bundles = [load_npz(base, s, plan["schema"], split) for s in specs]
        expected = "synthetic_fixture" if fixture else "research_data"
        if any(b.spec["purpose"] != expected for b in bundles): raise ValueError("Synthetic/real dataset mode mismatch")
        check_conditions(bundles)
        loaded[split] = bundles
    from .data_io import check_disjoint
    if not calibration_only: check_disjoint(loaded["validation"], loaded["test"])
    measurement = plan["measurement"]
    minimum = 1 if fixture else 50
    if type(measurement["warmup_iterations"]) is not int or measurement["warmup_iterations"] < minimum:
        raise ValueError(f"warmup_iterations must be >= {minimum}")
    if type(measurement["repeats"]) is not int or measurement["repeats"] < 1: raise ValueError("Positive repeats required")
    return loaded


def _assert_policy_sources(frozen, validation, testing):
    if {b.fingerprint for b in validation} != {v["fingerprint"] for v in frozen["validation"]}:
        raise ValueError("Current validation files differ from frozen calibration sources")
    sources = set().union(*(set(v["source_ids"]) for v in frozen["validation"]))
    groups = set().union(*(set(map(tuple, v["groups"])) for v in frozen["validation"]))
    if any(sources & b.source_ids or groups & b.groups for b in testing):
        raise ValueError("Test overlaps frozen policy validation provenance")


def execute_model(model, frozen, validation, testing, measurement, base):
    if model.observer_enabled: raise ValueError("Runtime observer forbidden in performance execution")
    validate_frozen(frozen, model, validation[0].schema)
    _assert_policy_sources(frozen, validation, testing)
    extractor = QualityExtractor(quality_config(frozen["quality"]))
    signal_only=frozen['quality'].get('signal_only',False)
    configs = {"full": PolicyConfig(Policy.FULL), **{role: PolicyConfig(**selection["config"])
                for role, selection in frozen["selected"].items()}}
    engines = {role: InferenceEngine(model.adapter, c, quality_extractor=extractor, cost_profile=model.cost)
               for role, c in configs.items()}
    warm = validation[0]
    wx = model_inputs(warm, model.spec["normalization"], base)
    # Prewarm EVERY stage/head irrespective of the deployed early-exit route.
    with model.adapter.inference_context():
        for i in range(measurement["warmup_iterations"]):
            j = i % warm.n
            f1 = model.adapter.stage1(wx[j:j+1]); model.adapter.to_numpy(model.adapter.head1(f1))
            f2 = model.adapter.stage2(f1); model.adapter.to_numpy(model.adapter.head2(f2))
            model.adapter.to_numpy(model.adapter.stage3(f2)); model.adapter.synchronize()
    for role, engine in engines.items():
        for i in range(measurement["warmup_iterations"]):
            j = i % warm.n
            engine.predict_one(wx[j], sample_id="warmup", observed=wx[j] if signal_only else (None if "X_observed" not in warm.arrays else warm.arrays["X_observed"][j]),
                valid_mask=None if signal_only or "valid_mask" not in warm.arrays else warm.arrays["valid_mask"][j])
    rows = []
    rng = np.random.default_rng(measurement["schedule_seed"])
    for b in testing:
        x = model_inputs(b, model.spec["normalization"], base)
        for repeat in range(measurement["repeats"]):
            for i in rng.permutation(b.n):
                # Identical read-only arrays for every strategy; ordering is
                # randomized/interleaved, no runtime anomaly regeneration.
                for role in rng.permutation(list(engines)):
                    r = engines[role].predict_one(x[i], sample_id=str(b.arrays["sample_id"][i]),
                        observed=x[i] if signal_only else (None if "X_observed" not in b.arrays else b.arrays["X_observed"][i]),
                        valid_mask=None if signal_only or "valid_mask" not in b.arrays else b.arrays["valid_mask"][i])
                    rows.append({**r.to_dict(), "strategy_role": str(role), "model_id": model.spec["id"],
                        "variant": model.spec["variant"], "training_seed": model.spec["seed"],
                        "repeat_id": repeat, "condition": b.spec["condition"], "severity": b.spec["severity"],
                        "condition_id": b.spec["id"], "corruption_instance": b.spec["corruption_instance"],
                        "data_fingerprint": b.fingerprint, "policy_bundle_sha256": frozen["sha256"],
                        "source_sample_id": str(b.arrays["source_sample_id"][i]), "y_true": int(b.arrays["y"][i]),
                        "purpose": model.spec["purpose"], "runtime_observer": False})
    return rows


def summarize_results(rows, num_classes):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model_id"], r["condition_id"], r["strategy_role"], r["repeat_id"])].append(r)
    summaries = []
    for _, values in sorted(groups.items()):
        r = values[0]
        if len({v["sample_id"] for v in values}) != len(values): raise ValueError("Repeated sample in one measurement round")
        metric = classification(np.array([v["y_true"] for v in values]), np.array([v["prediction"] for v in values]), num_classes)
        costs = [v["estimated_macs"] for v in values]
        summary = {key: r[key] for key in ["model_id", "variant", "training_seed", "condition", "severity", "condition_id", "strategy_role", "repeat_id", "purpose"]}
        summaries.append({**summary, **metric, "deployed_policy": r["policy"], "samples": len(values),
            "mean_latency_ms": float(np.mean([v["latency_ms"] for v in values])),
            "p95_latency_ms": float(np.percentile([v["latency_ms"] for v in values], 95, method="linear")),
            "mean_macs": float(np.mean(costs)) if all(c is not None for c in costs) else None,
            **{f"exit{i}_fraction": sum(v["exit_id"] == i for v in values) / len(values) for i in (1, 2, 3)}})
    # Check repeated rounds have identical predictions, do not count repeats
    # as extra independent labelled examples.
    predictions = {}
    for r in rows:
        key = (r["model_id"], r["condition_id"], r["strategy_role"], r["sample_id"])
        value = (r["prediction"], r["exit_id"])
        if key in predictions and predictions[key] != value: raise ValueError("Nondeterministic inference across repeats")
        predictions[key] = value
    return summaries


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows):
    if not rows: raise ValueError("Empty result")
    with Path(path).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader()
        for r in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in r.items()})


def execute_plan(plan, base, output, loader, *, fixture=False):
    if plan.get("final_test_authorized") is False:
        raise ValueError("Final test execution is awaiting user confirmation; validation artifacts only")
    bundles = validate_plan(plan, base, fixture=fixture, require_policies=True)
    # Parse/check frozen artifacts before model execution or creating outputs.
    frozen = {m["id"]: read_json(checked_file(base, m["frozen_policy"])) for m in plan["models"]}
    target = Path(output); target.mkdir(parents=True, exist_ok=False)
    summaries = []
    try:
        with (target/"samples.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            writer = None
            for spec in plan["models"]:
                model = loader(base, spec, plan["schema"])
                rows = execute_model(model, frozen[spec["id"]], bundles["validation"], bundles["test"], plan["measurement"], base)
                summaries.extend(summarize_results(rows, len(plan["schema"]["classes"])))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader()
                for row in rows:
                    writer.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
                del rows, model
        write_csv(target/"summary.csv", summaries)
        write_json(target/"metrics.json", summaries)
        write_json(target/"frozen_policies.json", frozen)
        write_json(target/"run_manifest.json", {"status": "completed", "purpose": "synthetic_fixture" if fixture else "research_execution",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(), "run_id": target.name,
            "plan": plan, "plan_sha256": digest(plan), "measurement": plan["measurement"], "runtime_observer": False,
            "python": sys.version, "platform": platform.platform(), "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
            "timing_scope": "preprocessed_in_memory_input; quality/router included; load/normalization/disk excluded",
            "implementation_sha256": {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")},
            "distinct_core_cells_per_training_seed": 9})
    except Exception as exc:
        write_json(target/"failed.json", {"status": "failed_not_a_completed_experiment", "error": str(exc)})
        raise
    return summaries
