"""Declared BEFORE scoring S101; no feature-distribution-based grid changes."""
from copy import deepcopy


def signal_gates():
    common = {"signal_only": True, "block_suspected_failure": False,
              "max_missing_ratio": 1., "max_group_missing_ratio": 1.}
    gates = [common.copy()]
    grids = {
        "max_normalized_entropy": [.3, .6, .9],
        "max_zero_group_fraction": [0., .5, .99],
        "max_low_variance_groups": [0, 1, 2],
        "max_stuck_groups": [0, 1, 2],
        "max_unchanged_group_fraction": [.9, .99],
        "max_fluctuation_rms": [1., 4.],
        "max_noise_proxy_rms": [.5, 2.],
    }
    for name, values in grids.items():
        gates.extend({**common, name: value} for value in values)
    gates.append({**common, "max_fluctuation_rms": 4., "max_noise_proxy_rms": 2.})
    return gates


def make_plan(ready):
    plan = deepcopy(ready)
    if len(plan["models"]) != 9 or {(m["variant"], m["seed"]) for m in plan["models"]} != {
        (v,s) for v in ("baseline","physics","diffusion") for s in (42,43,44)}:
        raise ValueError("Exactly nine main p000 model specifications required")
    if any(m['handoff']['kind'] != 'p000_main' for m in plan['models']):
        raise ValueError("Supplementary models excluded")
    plan["status"] = "validation_only_signal_protocol_declared_before_scoring"
    plan["final_test_authorized"] = False
    plan["quality"].update(signal_only=True, zero_epsilon=1e-6, low_variance_std=1e-3, stuck_epsilon=1e-6)
    plan["search"].update(confidence_grid=[.5,.6,.7,.8,.9,.95,.99,1.],
        quality_candidates=signal_gates(), macro_f1_tolerance=.01,
        condition_weights={b['id']:.1 for b in plan['data']['validation']},
        require_compute_gain=True, vectorized_search=True, prediction_batch_size=128,
        online_recheck_per_condition=3)
    if len(plan['search']['condition_weights']) != 10:
        raise ValueError("Ten validation conditions required")
    plan['readiness'].update(quality_main_study_released=True, frozen_policies_available=False,
        reason="Signal-only proxies from finite standardized model input; no telemetry/masks or injection metadata")
    plan['protocol'] = {
        'id':'s101_signal_only_v1', 'calibration_subjects':['S101'],
        'test_subjects_not_evaluated':['S102','S108'],
        'constraint':'Each condition Macro-F1 >= SAME model Full Macro-F1 - 0.01 (absolute); fixed 12-class mean, absent classes zero',
        'objective':'Equal 0.1 weight per condition; minimum mean executed MODEL MACs, then maximum weighted Macro-F1, then canonical config SHA256',
        'fallback':'Full unless a candidate satisfies every condition AND has strictly lower mean MACs than Full',
        'quality_search':'20 explicit gates x 64 threshold pairs, plus 64 confidence-only degeneration candidates; no Cartesian product across quality caps',
        'proxy_space':'Already standardized finite NTC model input, identity normalization; no repeated z-score',
        'quality_definitions':{
            'zero_fraction':'Per-group mean(abs(x)<=1e-6); cap applied to each of 3 IMU groups',
            'low_variance':'Per-group max temporal channel std <= 1e-3 (ddof=0); cap on number of groups',
            'stuck':'Per-group max temporal channel range <= 1e-6; cap on number of groups',
            'unchanged_fraction':'Per-group mean(abs(x[t+1]-x[t])<=1e-6); cap applied to every group',
            'fluctuation_rms':'sqrt(mean(first difference squared)) over all channels/time pairs',
            'noise_proxy_rms':'sqrt(mean(second difference squared)/6)',
            'entropy':'-sum(p log p)/log(12), evaluated independently at each candidate exit',
            'missing_ratio':'Unavailable (null), never inferred from repaired values or injection masks'},
        'online_inputs':['normalized X window','exit prediction probabilities'],
        'forbidden_online_inputs':['y','condition','severity','subject ID','packaged missing_mask','hidden injection mask','test results'],
        'costs':{'exit1':1579040,'exit2':2444000,'late_exit3':4122720,'full':4113280,
                 'control':'Excluded from model MAC objective; actual quality/router time included only in future live measured latency'},
        'latency':'No deployment latency inferred from batched caching, search, or sampled correctness rechecks',
        'selection_scope':'One policy per model per strategy shared by all ten conditions; no condition-dependent online routing',
        'comparison_caveat':'Quality search includes confidence degeneration and more candidates; superiority is not assumed and validation search is not test generalization',
        'online_recheck':'3 fixed evenly spaced S101 windows per condition per selected role, actual staged batch=1 routes vs cached batch=128; disagreement aborts',
        'no_posthoc_grid_changes':True,
    }
    return plan
