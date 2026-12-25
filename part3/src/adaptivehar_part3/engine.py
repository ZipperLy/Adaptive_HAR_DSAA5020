"""Single-window online control flow. No future stage is evaluated speculatively."""

from dataclasses import asdict, dataclass
from time import perf_counter_ns
from typing import Any

import numpy as np

from .budget import CostProfile
from .contracts import StagedModel, prediction_stats, validate_window
from .policies import Policy, PolicyConfig, decide
from .quality import QualityExtractor


@dataclass(frozen=True)
class InferenceRecord:
    sample_id: str
    policy: str
    policy_config: dict
    exit_id: int
    executed_stages: list[int]
    executed_heads: list[int]
    prediction: int
    confidence: float
    entropy: float
    normalized_entropy: float
    quality_features: dict
    decision_trace: list[dict]
    latency_ms: float
    quality_ms: float
    router_ms: float
    component_ms: dict[str, float | None]
    estimated_macs: int | None
    known_macs_subtotal: int
    cost_coverage: str
    cost_source: str
    cost_excluded_operations: str
    measurement_scope: str = "in_memory_preprocessed_window_to_materialized_prediction"

    def to_dict(self) -> dict:
        return asdict(self)


class InferenceEngine:
    def __init__(self, adapter: StagedModel, policy: PolicyConfig, *,
                 quality_extractor: QualityExtractor | None = None,
                 cost_profile: CostProfile | None = None):
        self.adapter = adapter
        self.policy = policy
        self.quality_extractor = quality_extractor
        self.cost_profile = cost_profile or CostProfile({}, "unknown_no_profile_provided")

    def predict_one(self, model_input: np.ndarray, *, sample_id: str,
                    observed: np.ndarray | None = None,
                    valid_mask: np.ndarray | None = None) -> InferenceRecord:
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("sample_id must be a nonempty string")
        # Flush earlier work outside this sample; adapter is responsible for
        # synchronizing its actual backend/device, not a generic enqueue timer.
        self.adapter.synchronize()
        start = perf_counter_ns()
        x = validate_window(model_input, self.adapter.input_shape)
        if observed is not None and np.asarray(observed).shape != self.adapter.input_shape:
            raise ValueError("Observed and model windows must have the same shape")
        if valid_mask is not None and observed is None:
            raise ValueError("valid_mask requires an observed window")
        quality = None
        quality_ms = 0.0
        quality_reason = "not_requested_by_policy"
        if self.policy.policy == Policy.QUALITY:
            quality_reason = "no_observable_quality_input"
            if observed is not None and self.quality_extractor is not None:
                qstart = perf_counter_ns()
                quality = self.quality_extractor.extract(observed, valid_mask)
                quality_ms = (perf_counter_ns() - qstart) / 1e6
                quality_reason = "observed_window"

        times: dict[str, float | None] = dict.fromkeys(["stage1", "head1", "stage2", "head2", "stage3"])
        executed: list[str] = []
        stages, heads, trace = [], [], []
        router_ms = 0.0

        def call(name: str, argument: Any, *, probabilities: bool = False):
            tick = perf_counter_ns()
            result = getattr(self.adapter, name)(argument)
            if probabilities:
                result = self.adapter.to_numpy(result)
            self.adapter.synchronize()
            times[name] = (perf_counter_ns() - tick) / 1e6
            executed.append(name)
            return result

        with self.adapter.inference_context():
            features = x
            for stage in (1, 2, 3):
                features = call(f"stage{stage}", features, probabilities=stage == 3)
                stages.append(stage)
                if stage < 3 and self.policy.policy == Policy.FULL:
                    continue
                probs = features if stage == 3 else call(f"head{stage}", features, probabilities=True)
                heads.append(stage)
                stats = prediction_stats(probs, self.adapter.num_classes)
                tick = perf_counter_ns()
                decision = decide(self.policy, stage, stats, quality)
                router_ms += (perf_counter_ns() - tick) / 1e6
                trace.append({"exit_id": stage, "exit_now": decision.exit_now,
                              "reason": decision.reason, "confidence": stats.confidence,
                              "entropy": stats.entropy, "normalized_entropy": stats.normalized_entropy})
                if decision.exit_now:
                    break
        self.adapter.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        cost = self.cost_profile.estimate(executed)
        quality_dict = {"available": quality is not None, "source": quality_reason,
                        "sensor": asdict(quality) if quality is not None else None,
                        "prediction_confidence": stats.confidence,
                        "prediction_entropy": stats.entropy,
                        "prediction_normalized_entropy": stats.normalized_entropy}
        return InferenceRecord(
            sample_id, self.policy.policy.value, asdict(self.policy), stage, stages, heads,
            stats.prediction, stats.confidence, stats.entropy, stats.normalized_entropy,
            quality_dict, trace, elapsed, quality_ms, router_ms, times,
            cost.estimated_macs, cost.known_macs_subtotal, cost.coverage,
            cost.source, cost.excluded_operations,
        )
