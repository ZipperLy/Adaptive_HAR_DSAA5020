"""Untimed full-cohort inference with conditional active-row compaction.

Uses the existing shared adapter and EXACT deployed decide function. Timing
remains exclusively the existing batch=1 engine, never this throughput path.
"""
from collections import Counter
import numpy as np
from .contracts import prediction_stats
from .policies import Policy, decide


def predict_bulk(engine, x, *, batch_size=128, boundary_epsilon=1e-5):
    adapter=engine.adapter;config=engine.policy;n=len(x)
    if x.shape[1:]!=adapter.input_shape or not np.isfinite(x).all() or batch_size<1:
        raise ValueError('Finite matching batch required')
    fields=('prediction','exit_id','confidence','entropy','normalized_entropy','estimated_macs')
    result={k:np.zeros(n,dtype=np.int64 if k in ('prediction','exit_id','estimated_macs') else np.float64) for k in fields}
    guarded=np.zeros(n,dtype=bool);counts=Counter();reasons=Counter()
    with adapter.inference_context():
        for start in range(0,n,batch_size):
            window=x[start:start+batch_size];active=np.arange(len(window))
            qualities=[engine.quality_extractor.extract(row) for row in window] if config.policy==Policy.QUALITY else [None]*len(window)
            features=window
            for stage in (1,2,3):
                if not len(active):break
                features=getattr(adapter,f'stage{stage}')(features)
                counts[f'stage{stage}']+=len(active)
                if config.policy==Policy.FULL and stage<3:continue
                probabilities=features if stage==3 else getattr(adapter,f'head{stage}')(features)
                if stage<3:counts[f'head{stage}']+=len(active)
                p=adapter.to_numpy(probabilities);keep=[]
                for j,local in enumerate(active):
                    stats=prediction_stats(p[j],adapter.num_classes)
                    ordered=np.partition(p[j],-2)
                    if ordered[-1]-ordered[-2]<=boundary_epsilon:guarded[start+local]=True
                    if stage<3 and config.policy!=Policy.FULL:
                        if abs(stats.confidence-config.confidence_thresholds[stage-1])<=boundary_epsilon:guarded[start+local]=True
                        cap=config.max_normalized_entropy
                        if cap is not None and abs(stats.normalized_entropy-cap)<=boundary_epsilon:guarded[start+local]=True
                    decision=decide(config,stage,stats,qualities[local]);reasons[decision.reason]+=1
                    if decision.exit_now:
                        idx=start+local
                        for key in ('prediction','confidence','entropy','normalized_entropy'):result[key][idx]=getattr(stats,key)
                        result['exit_id'][idx]=stage
                        components=['stage1']+(['stage2'] if stage>=2 else [])+(['stage3'] if stage==3 else [])
                        if config.policy!=Policy.FULL:components+=['head1']+(['head2'] if stage>=2 else [])
                        cost=engine.cost_profile.estimate(components).estimated_macs
                        if cost is None:raise ValueError('Known executed-path MACs required')
                        result['estimated_macs'][idx]=cost
                    else:keep.append(j)
                if stage<3 and keep:
                    # Copy/index FEATURES, never recompute their ancestors.
                    features=features[keep]
                    active=active[keep]
                else:active=np.array([],dtype=np.int64)
    corrections=0
    for i in np.flatnonzero(guarded):
        scalar=engine.predict_one(x[i],sample_id='numerical_boundary_recheck',observed=x[i])
        corrections+=int((scalar.prediction,scalar.exit_id)!=(result['prediction'][i],result['exit_id'][i]))
        for key in fields:result[key][i]=getattr(scalar,key)
    if not (result['exit_id']>0).all():raise ValueError('Unresolved sample')
    return result,{'bulk_component_row_counts':dict(counts),'bulk_decision_reasons':dict(reasons),
        'scalar_boundary_rechecks':int(guarded.sum()),'scalar_route_or_prediction_corrections':corrections,
        'boundary_epsilon':boundary_epsilon,'diagnostic_recheck_cost_not_deployment_model_MACs':True}
