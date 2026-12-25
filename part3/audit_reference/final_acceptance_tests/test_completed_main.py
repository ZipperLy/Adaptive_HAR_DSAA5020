"""Explicit read-only final experiment audit; no model inference or policy fitting."""
from collections import Counter,defaultdict
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'outputs/final_main_v1'


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_completed_main_files_routes_metrics_timing_and_freeze():
    done=read(RUN/'COMPLETE.json');assert done['status']=='completed'
    for name,value in done['artifact_hashes'].items():assert sha(RUN/name)==value
    protocol=read(RUN/'measurement_protocol.json');original=read(ROOT/'outputs/s101_calibration_v2/frozen_plan.json')
    authorized=read(RUN/'authorized_plan.json');expected=deepcopy(original);expected['final_test_authorized']=True
    assert authorized==expected
    for name,value in protocol['calibration_files'].items():assert sha(ROOT/'outputs/s101_calibration_v2'/name)==value
    data={}
    for spec in original['data']['test']:
        assert sha(spec['file']['path'])==spec['file']['sha256']
        with np.load(spec['file']['path'],allow_pickle=False) as z:data[spec['id']]={k:z[k] for k in ('y','sample_id','source_sample_id','subject_id')}
    rng=np.random.default_rng(20261224);selected=[]
    for subject in ('102','108'):
        ids=sorted(data['clean']['source_sample_id'][data['clean']['subject_id']==subject].tolist())
        selected+=sorted(rng.choice(ids,size=32,replace=False).tolist())
    assert selected==protocol['timing_source_ids'] and len(set(selected))==64
    metrics={(r['model_id'],r['condition_id'],r['strategy_role'],r['subject']):r for r in read(RUN/'metrics.json')}
    total=0;timed=0;rounds=defaultdict(list)
    for model in original['models']:
        assert sha(model['checkpoint']['path'])==model['checkpoint']['sha256']
        policies=read(model['frozen_policy']['path'])['selected'];cache={}
        for condition,truth in data.items():
            for role in ('full','confidence_only','quality_aware'):
                with np.load(RUN/model['id']/(condition+'_'+role+'.npz'),allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
                cache[(condition,role)]=arrays;total+=len(arrays['prediction'])
                np.testing.assert_array_equal(arrays['sample_id'],truth['sample_id'])
                np.testing.assert_array_equal(arrays['source_sample_id'],truth['source_sample_id'])
                exits=arrays['exit_id'];assert np.isin(exits,[1,2,3]).all()
                deployed='full' if role=='full' else policies[role]['config']['policy']
                costs=np.full(4064,4113280) if deployed=='full' else np.array([1579040,2444000,4122720])[exits-1]
                np.testing.assert_array_equal(costs,arrays['estimated_macs'])
                if deployed=='full':assert (exits==3).all()
                for subject in ('pooled','102','108'):
                    mask=np.ones(4064,dtype=bool) if subject=='pooled' else truth['subject_id']==subject
                    y=truth['y'][mask];p=arrays['prediction'][mask];row=metrics[(model['id'],condition,role,subject)]
                    cm=np.bincount(y*12+p,minlength=144).reshape(12,12);denom=cm.sum(0)+cm.sum(1)
                    f1=np.divide(2*cm.diagonal(),denom,out=np.zeros(12),where=denom!=0).mean()
                    assert row['macro_f1']==pytest.approx(f1,abs=1e-12,rel=0)
                    assert row['accuracy']==pytest.approx(np.mean(y==p),abs=1e-12,rel=0)
                    assert row['mean_macs']==pytest.approx(costs[mask].mean(),abs=1e-8,rel=0)
                    for j in (1,2,3):assert row[f'exit{j}_fraction']==pytest.approx(np.mean(exits[mask]==j),abs=1e-12,rel=0)
        with (RUN/model['id']/'timing_samples.csv').open(encoding='utf-8-sig',newline='') as f:
            seen=defaultdict(set)
            for r in csv.DictReader(f):
                timed+=1;condition=r['condition_id'];role=r['strategy_role'];repeat=int(r['repeat_id'])
                key=(condition,role,repeat);assert r['source_sample_id'] not in seen[key];seen[key].add(r['source_sample_id'])
                assert r['source_sample_id'] in selected and int(r['batch_size'])==1 and r['runtime_observer']=='False'
                truth=data[condition];ref=cache[(condition,role)];idx=np.flatnonzero(truth['sample_id']==r['sample_id']);assert len(idx)==1;i=idx[0]
                assert (int(r['prediction']),int(r['exit_id']),int(r['estimated_macs']))==(ref['prediction'][i],ref['exit_id'][i],ref['estimated_macs'][i])
                stages=json.loads(r['executed_stages']);heads=json.loads(r['executed_heads']);exit_id=int(r['exit_id'])
                assert stages==list(range(1,exit_id+1)) and heads==([3] if r['policy']=='full' else stages)
                component=json.loads(r['component_ms']);pieces=[v for v in component.values() if v is not None]
                assert sum(pieces)+float(r['quality_ms'])+float(r['router_ms'])<=float(r['latency_ms'])+1e-9
                if r['policy']=='quality_aware':
                    q=json.loads(r['quality_features'])['sensor'];assert q['signal_only'] and q['missing_ratio'] is None
                    assert all(g['missing_ratio'] is None and g['suspected_failure'] is None for g in q['groups'].values())
                else:assert float(r['quality_ms'])==0
                for subject in ('pooled',r['subject_id']):rounds[(model['id'],condition,role,repeat,subject)].append(r)
            assert len(seen)==10*3*5 and all(ids==set(selected) for ids in seen.values())
    assert total==1097280 and timed==86400
    for row in read(RUN/'timing_rounds.json'):
        group=rounds[(row['model_id'],row['condition_id'],row['strategy_role'],row['repeat_id'],row['subject'])]
        latency=[float(r['latency_ms']) for r in group]
        assert len(group)==(64 if row['subject']=='pooled' else 32)
        for field,value in [('mean_latency_ms',np.mean(latency)),('p50_latency_ms',np.percentile(latency,50,method='linear')),('p95_latency_ms',np.percentile(latency,95,method='linear'))]:
            assert row[field]==pytest.approx(value,abs=1e-12,rel=0)
    report={'purpose':'completed_E1_E9_readonly_audit','full_predictions_verified':total,'timing_invocations_verified':timed,
        'calibration_files_unchanged':True,'authorization_only_flag_changed':True,'model_inference_during_audit':False,
        'source_complete_sha256':sha(RUN/'COMPLETE.json'),'audit_source_sha256':sha(__file__)}
    target=os.environ.get('PART3_FINAL_AUDIT')
    if target:
        with Path(target).open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
