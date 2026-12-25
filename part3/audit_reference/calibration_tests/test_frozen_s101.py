"""Explicit REAL VALIDATION audit. No model inference; no test files/metrics."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from math import fsum
import os
from pathlib import Path
import numpy as np
import pytest

from adaptivehar_part3.contracts import PredictionStats
from adaptivehar_part3.data_io import digest
from adaptivehar_part3.policies import Policy, PolicyConfig, decide
from adaptivehar_part3.quality import GroupQuality, QualityFeatures

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=Path(os.environ.get('PART3_S101_CALIBRATION',ROOT/'outputs/s101_calibration_v2'))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def routes(config,z):
    result=[]
    names=z['feature_names'].tolist()
    for i in range(len(z['prediction'])):
        groups={}
        for j,g in enumerate(z['group_names']):
            v=dict(zip(names,z['group_features'][i,j].tolist()))
            groups[str(g)]=GroupQuality(None,None,v['fluctuation_rms'],v['noise_proxy_rms'],762,756,
                v['zero_fraction'],bool(v['low_variance']),bool(v['stuck']),v['unchanged_fraction'])
        quality=QualityFeatures(None,groups,float(z['fluctuation_rms'][i]),float(z['noise_proxy_rms'][i]),'observation_units',True)
        for exit_id in (1,2,3):
            stats=PredictionStats(int(z['prediction'][i,exit_id-1]),float(z['confidence'][i,exit_id-1]),
                float(z['entropy'][i,exit_id-1]),float(z['normalized_entropy'][i,exit_id-1]))
            if decide(config,exit_id,stats,quality).exit_now:break
        result.append(exit_id)
    exits=np.array(result)
    pred=z['prediction'][np.arange(len(exits)),exits-1]
    return exits,pred


def test_frozen_search_constraints_hashes_and_actual_route_differences():
    complete=read(OUTPUT/'COMPLETE.json');plan=read(OUTPUT/'frozen_plan.json')
    assert complete['final_test_executed'] is False and plan['final_test_authorized'] is False
    assert sha(OUTPUT/'frozen_plan.json')==complete['frozen_plan_file_sha256']
    body=deepcopy(plan);del body['freeze']['content_sha256']
    assert digest(body)==plan['freeze']['content_sha256']
    for name,value in plan['freeze']['code']['part3_source_files_sha256'].items():
        assert sha(ROOT/name)==value
    validation={b['id']:b for b in plan['data']['validation']}
    assert len(validation)==10
    labels={}
    for key,spec in validation.items():
        assert spec['split']=='validation' and sha(spec['file']['path'])==spec['file']['sha256']
        with np.load(spec['file']['path'],allow_pickle=False) as z:
            assert set(z['subject_id'])=={'101'} and len(z['y'])==1932
            assert 'valid_mask' not in z and 'X_observed' not in z
            labels[key]=z['y'].copy()
    results=[];total_trace=0
    for model in plan['models']:
        assert sha(model['checkpoint']['path'])==model['checkpoint']['sha256']
        assert sha(model['frozen_policy']['path'])==model['frozen_policy']['sha256']
        frozen=read(model['frozen_policy']['path'])
        assert digest({k:v for k,v in frozen.items() if k!='sha256'})==frozen['sha256']
        trace=read(OUTPUT/model['id']/'search.json');assert len(trace)==1408;total_trace+=len(trace)
        selected={role:PolicyConfig(**frozen['selected'][role]['config']) for role in ('confidence_only','quality_aware')}
        ungated=PolicyConfig(Policy.CONFIDENCE,selected['quality_aware'].confidence_thresholds)
        candidate=[r for r in trace if r['role']=='confidence_only' and r['config']['confidence_thresholds']==list(ungated.confidence_thresholds)]
        assert len(candidate)==1
        ungated_row=candidate[0]
        model_result={'model_id':model['id'],'conditions':[],
            'quality_same_thresholds_ungated_eligible':ungated_row['eligible'],
            'quality_same_thresholds_ungated_worst_f1_change':min(ungated_row['conditions'][k]['macro_f1']-frozen['full_validation'][k]['macro_f1'] for k in validation)}
        for role in selected:
            rows=[r for r in trace if r['role']==role]
            for row in rows:
                assert row['eligible']==all(row['conditions'][k]['macro_f1']>=frozen['full_validation'][k]['macro_f1']-.01-1e-12 for k in validation)
                assert row['weighted_mean_macs']==pytest.approx(fsum(.1*row['conditions'][k]['mean_macs'] for k in sorted(validation)),abs=1e-8,rel=0)
                assert row['compute_gain']==(row['weighted_mean_macs']<4113280-1e-9)
            feasible=[r for r in rows if r['eligible'] and r['compute_gain']]
            selection=frozen['selected'][role]
            assert selection['feasible_candidates']==sum(r['eligible'] for r in rows)
            assert selection['feasible_compute_gain_candidates']==len(feasible)
            if feasible:
                best=min(feasible,key=lambda r:(r['weighted_mean_macs'],-r['weighted_macro_f1'],digest(r['config'])))
                assert best['config']==selection['config']
            else:assert selection['config']['policy']=='full'
        cache_index=read(OUTPUT/(model['id']+'_cache')/'index.json')
        cache_by_name={Path(f['path']).stem:f for f in cache_index['files']}
        for key in validation:
            file=cache_by_name[key];assert sha(file['path'])==file['sha256']
            assert file['subject_ids']==['101']
            with np.load(file['path'],allow_pickle=False) as z:
                assert not {'y','missing_mask','valid_mask','severity','condition'} & set(z.files)
                # NPZ is lazy: materialize ONCE, never decompress per window.
                arrays={name:z[name] for name in z.files}
            c_exit,c_pred=routes(selected['confidence_only'],arrays)
            q_exit,q_pred=routes(selected['quality_aware'],arrays)
            u_exit,u_pred=routes(ungated,arrays)
            for role,exits,pred in [('confidence_only',c_exit,c_pred),('quality_aware',q_exit,q_pred)]:
                values=frozen['selected'][role]['conditions'][key]
                cm=np.bincount(labels[key]*12+pred,minlength=144).reshape(12,12)
                denom=cm.sum(axis=0)+cm.sum(axis=1)
                f1=np.divide(2*cm.diagonal(),denom,out=np.zeros(12),where=denom!=0).mean()
                assert values['macro_f1']==pytest.approx(f1,abs=1e-12,rel=0)
                assert values['accuracy']==pytest.approx(np.mean(labels[key]==pred),abs=1e-12,rel=0)
                costs=np.array([1579040,2444000,4122720])[exits-1]
                mean_cost=4113280 if selected[role].policy==Policy.FULL else float(costs.mean())
                assert values['mean_macs']==pytest.approx(mean_cost,abs=1e-8,rel=0)
                assert all(values['exit_distribution'][str(j)]==pytest.approx(np.mean(exits==j),abs=1e-12,rel=0) for j in (1,2,3))
            model_result['conditions'].append({'id':key,'samples':1932,
                'q_vs_c_changed_exits':int(np.sum(q_exit!=c_exit)),
                'q_vs_c_changed_predictions':int(np.sum(q_pred!=c_pred)),
                'q_vs_same_thresholds_ungated_changed_exits':int(np.sum(q_exit!=u_exit)),
                'q_vs_same_thresholds_ungated_changed_predictions':int(np.sum(q_pred!=u_pred)),
                'q_minus_c_macro_f1':frozen['selected']['quality_aware']['conditions'][key]['macro_f1']-frozen['selected']['confidence_only']['conditions'][key]['macro_f1']})
        for field in ('q_vs_c_changed_exits','q_vs_c_changed_predictions','q_vs_same_thresholds_ungated_changed_exits','q_vs_same_thresholds_ungated_changed_predictions'):
            model_result[field]=sum(c[field] for c in model_result['conditions'])
        results.append(model_result)
    assert total_trace==12672
    report={'purpose':'real_S101_validation_freeze_audit_not_final_test','models':9,'total_search_rows':total_trace,
        'test_npz_opened':False,'model_inference_executed':False,'frozen_plan_sha256':sha(OUTPUT/'frozen_plan.json'),
        'audit_source_sha256':sha(__file__),'results':results}
    target=os.environ.get('PART3_S101_AUDIT')
    if target:
        with Path(target).open('x',encoding='utf-8') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
