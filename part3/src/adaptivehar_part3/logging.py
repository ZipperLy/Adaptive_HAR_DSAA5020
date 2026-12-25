"""Serializable budget records and exclusive, synthetic-labeled run artifacts."""

import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .engine import InferenceRecord


def summarize(records: list[InferenceRecord]) -> list[dict]:
    if not records:
        raise ValueError("Cannot summarize empty records")
    summaries = []
    # Different functional threshold settings are different strategies even
    # when their policy names agree; never pool their latency/cost summaries.
    groups = {}
    for record in records:
        key = (record.policy, json.dumps(record.policy_config, sort_keys=True))
        groups.setdefault(key, []).append(record)
    for (policy, configuration), subset in sorted(groups.items()):
        durations = np.array([r.latency_ms for r in subset])
        costs = [r.estimated_macs for r in subset]
        summaries.append({
            "policy": policy, "policy_config": json.loads(configuration),
            "policy_config_sha256": hashlib.sha256(configuration.encode()).hexdigest(),
            "samples": len(subset),
            "mean_latency_ms": float(durations.mean()),
            "p95_latency_ms": float(np.percentile(durations, 95, method="linear")),
            "exit_distribution": {str(i): sum(r.exit_id == i for r in subset) / len(subset) for i in (1, 2, 3)},
            "mean_estimated_macs": float(np.mean(costs)) if all(c is not None for c in costs) else None,
        })
    return summaries


def write_functional_run(directory: str | Path, records: list[InferenceRecord], *, metadata: dict):
    """This phase's writer cannot masquerade as a formal experiment writer."""
    if not records:
        raise ValueError("No records to write")
    keys = [(r.sample_id, r.policy) for r in records]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate sample_id/policy in a single functional run")
    # Validate serialization BEFORE creating an output directory.
    payload = {"metadata": {**metadata, "purpose": "synthetic_functional_test_only",
                            "is_pamap2_experiment": False},
               "records": [asdict(r) for r in records], "summary": summarize(records)}
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=False)
    with (path / "functional_records.json").open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    rows = []
    for record in records:
        row = {"purpose": "synthetic_functional_test_only", **asdict(record)}
        for key, value in row.items():
            if isinstance(value, (dict, list)):
                row[key] = json.dumps(value, ensure_ascii=False, allow_nan=False)
        rows.append(row)
    with (path / "functional_samples.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (path / "README.txt").open("x", encoding="utf-8") as stream:
        stream.write("仅为模拟模型与模拟信号的功能测试。不是 PAMAP2 实验，无准确率或加速结论。\n")
    return path
