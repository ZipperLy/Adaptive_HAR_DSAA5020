"""Validation-only finite search using the deployed deterministic decision rule."""
from dataclasses import asdict
from itertools import product
import json
from math import fsum
from pathlib import Path
import numpy as np

from .contracts import prediction_stats
from .data_io import digest, model_inputs
from .engine import InferenceEngine
from .metrics import classification
from .policies import Policy, PolicyConfig, decide
from .quality import QualityConfig, QualityExtractor


def quality_config(raw):
    config = dict(raw)
    config["groups"] = {k: tuple(v) for k, v in config["groups"].items()}
    if config.get("channel_scales") is not None: config["channel_scales"] = tuple(config["channel_scales"])
    return QualityConfig(**config)


def collect_validation(model, bundles, quality, base, batch_size=1):
    if not bundles or any(b.spec["split"] != "validation" for b in bundles):
        raise ValueError("Calibration accepts validation bundles only")
    extractor = QualityExtractor(quality_config(quality))
    cache = []
    for b in bundles:
        x = model_inputs(b, model.spec["normalization"], base)
        stats, qualities = [], []
        with model.adapter.inference_context():
            for start in range(0,b.n,batch_size):
                batch=x[start:start+batch_size]
                f1 = model.adapter.stage1(batch)
                p1 = model.adapter.head1(f1)
                f2 = model.adapter.stage2(f1)
                p2, p3 = model.adapter.head2(f2), model.adapter.stage3(f2)
                probabilities=[model.adapter.to_numpy(p) for p in (p1,p2,p3)]
                for row in range(len(batch)):
                    stats.append([prediction_stats(p[row],model.adapter.num_classes) for p in probabilities])
            for i in range(b.n):
                observed = x if quality.get('signal_only',False) else b.arrays.get("X_observed")
                qualities.append(None if observed is None else extractor.extract(observed[i],
                    None if quality.get('signal_only',False) or "valid_mask" not in b.arrays else b.arrays["valid_mask"][i]))
        cache.append((b, x, stats, qualities))
    return cache


def score(config, model, cache):
    conditions, routes = {}, {}
    for b, _, stats, qualities in cache:
        predictions, exits, costs = [], [], []
        for ss, q in zip(stats, qualities):
            for exit_id in (1, 2, 3):
                if decide(config, exit_id, ss[exit_id-1], q).exit_now: break
            components = ["stage1"]
            if exit_id >= 2: components.append("stage2")
            if exit_id == 3: components.append("stage3")
            if config.policy != Policy.FULL:
                components.append("head1")
                if exit_id >= 2: components.append("head2")
            cost = model.cost.estimate(components).estimated_macs
            if cost is None: raise ValueError("Unknown MACs cannot optimize a compute objective")
            predictions.append(ss[exit_id-1].prediction); exits.append(exit_id); costs.append(cost)
        conditions[b.spec["id"]] = {**classification(b.arrays["y"], np.array(predictions), model.adapter.num_classes),
                                  "mean_macs": float(np.mean(costs)),
                                  "exit_distribution":{str(j):float(np.mean(np.array(exits)==j)) for j in (1,2,3)}}
        routes[b.spec["id"]] = (predictions, exits)
    return conditions, routes


def candidate_configs(search):
    thresholds = search["confidence_grid"]
    if not thresholds or len(thresholds) != len(set(thresholds)): raise ValueError("Nonempty unique confidence_grid required")
    confidence = [PolicyConfig(Policy.CONFIDENCE, pair) for pair in product(thresholds, repeat=2)]
    gates = search["quality_candidates"]
    if not gates: raise ValueError("Explicit quality gate candidates required")
    quality = [PolicyConfig(Policy.QUALITY, c.confidence_thresholds, **gate) for c in confidence for gate in gates]
    # Exact confidence-only bypass is an explicit degeneration candidate;
    # selected deployment policy and requested strategy role are both saved.
    return {"confidence_only": confidence, "quality_aware": quality + confidence}


def calibrate(model, validation, quality, search, base, *, cache_sink=None):
    tolerance = search["macro_f1_tolerance"]
    if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("F1 tolerance is an absolute [0,1] fraction")
    candidates = candidate_configs(search)
    cache = collect_validation(model, validation, quality, base,search.get('prediction_batch_size',1))
    if cache_sink is not None:
        cache_sink(cache)
    if search.get('vectorized_search',False):
        from .calibration_fast import FastScorer
        evaluate=FastScorer(model,cache).score
    else:
        evaluate=lambda config:score(config,model,cache)
    weights = search["condition_weights"]
    ids = sorted(b.spec["id"] for b in validation)
    if set(weights) != set(ids) or any(not np.isfinite(w) or w <= 0 for w in weights.values()):
        raise ValueError("Explicit positive weights for every validation condition required")
    total = fsum(weights[k] for k in ids)
    weights = {k: w / total for k, w in weights.items()}
    full = PolicyConfig(Policy.FULL)
    baseline, _ = evaluate(full)
    full_cost=fsum(weights[k]*baseline[k]['mean_macs'] for k in ids)
    trace, selected = [], {}
    for role, configs in candidates.items():
        feasible = []
        for config in configs:
            values, _ = evaluate(config)
            eligible = all(values[k]["macro_f1"] >= baseline[k]["macro_f1"] - tolerance - 1e-12 for k in ids)
            mean_cost = fsum(weights[k] * values[k]["mean_macs"] for k in ids)
            f1 = fsum(weights[k] * values[k]["macro_f1"] for k in ids)
            row = {"role": role, "config": asdict(config), "conditions": values,
                   "eligible": eligible, "weighted_mean_macs": mean_cost, "weighted_macro_f1": f1,
                   "compute_gain":mean_cost < full_cost-1e-9}
            trace.append(row)
            if eligible and (not search.get('require_compute_gain',False) or mean_cost < full_cost-1e-9):
                feasible.append((mean_cost, -f1, digest(asdict(config)), config))
        chosen = min(feasible, key=lambda v: v[:3])[3] if feasible else full
        values, routes = evaluate(chosen)
        # Recheck selected cached behavior against actual staged inference.
        engine = InferenceEngine(model.adapter, chosen, quality_extractor=QualityExtractor(quality_config(quality)), cost_profile=model.cost)
        for b, x, _, _ in cache:
            limit=search.get('online_recheck_per_condition',b.n)
            indices=np.unique(np.linspace(0,b.n-1,min(limit,b.n),dtype=int))
            for i in indices:
                r = engine.predict_one(x[i], sample_id=str(b.arrays["sample_id"][i]),
                    observed=x[i] if quality.get('signal_only',False) else (None if "X_observed" not in b.arrays else b.arrays["X_observed"][i]),
                    valid_mask=None if quality.get('signal_only',False) or "valid_mask" not in b.arrays else b.arrays["valid_mask"][i])
                if (r.prediction, r.exit_id) != (routes[b.spec["id"]][0][i], routes[b.spec["id"]][1][i]):
                    raise ValueError("Offline and deployed staged policy disagree")
        selected[role] = {"config": asdict(chosen), "conditions": values,
                          "reason": "min_mean_macs_then_max_f1_then_config_hash" if feasible else "no_feasible_candidate_fallback_full",
                          "feasible_candidates":sum(r['eligible'] for r in trace if r['role']==role),
                          "feasible_compute_gain_candidates":sum(r['eligible'] and r['compute_gain'] for r in trace if r['role']==role),
                          "degenerated": chosen.policy.value != role,
                          "online_validation_rechecked": True,
                          "online_recheck_per_condition":search.get('online_recheck_per_condition','all')}
    frozen = {"schema_version": 1, "purpose": model.spec["purpose"], "model_identity": model.identity,
        "schema_sha256": digest(validation[0].schema), "quality": quality,
        "search": search, "full_validation": baseline, "selected": selected,
        "validation": [{"fingerprint": b.fingerprint, "spec": b.spec,
                         "source_ids": sorted(b.source_ids), "groups": sorted([list(g) for g in b.groups])} for b in validation]}
    frozen["sha256"] = digest(frozen)
    return frozen, trace


def validate_frozen(frozen, model, schema):
    body = {k: v for k, v in frozen.items() if k != "sha256"}
    if digest(body) != frozen["sha256"]: raise ValueError("Frozen policy content digest mismatch")
    if frozen["model_identity"] != model.identity or frozen["schema_sha256"] != digest(schema):
        raise ValueError("Frozen policy model/schema mismatch")
    if set(frozen["selected"]) != {"confidence_only", "quality_aware"}: raise ValueError("Incomplete frozen comparison")
    return frozen


def save_calibration(directory, frozen, trace):
    path = Path(directory); path.mkdir(parents=True, exist_ok=False)
    for name, data in (("frozen_policy.json", frozen), ("search.json", trace)):
        with (path/name).open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
