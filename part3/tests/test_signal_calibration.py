from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pytest

from adaptivehar_part3.calibration import collect_validation, score, calibrate, candidate_configs
from adaptivehar_part3.calibration_fast import FastScorer
from adaptivehar_part3.contracts import prediction_stats
from adaptivehar_part3.experiments import validate_plan, execute_plan
from adaptivehar_part3.policies import Policy, PolicyConfig, decide
from adaptivehar_part3.quality import QualityConfig, QualityExtractor
from adaptivehar_part3.validation_protocol import signal_gates, make_plan
from experiment_cases import fixture_plan, mock_loader


def extractor():
    return QualityExtractor(QualityConfig({'a':(0,1),'b':(2,3)},.8,signal_only=True))


def test_signal_proxies_zero_and_stuck_not_claimed_missing():
    x=np.arange(128,dtype=float)[:,None]*np.ones((1,4))
    x[:,:2]=0
    q=extractor().extract(x)
    assert q.missing_ratio is None and q.groups['a'].missing_ratio is None
    assert q.groups['a'].suspected_failure is None
    assert q.groups['a'].zero_fraction==1 and q.groups['a'].low_variance and q.groups['a'].stuck
    assert q.groups['a'].unchanged_fraction==1
    assert not q.groups['b'].stuck and q.groups['b'].unchanged_fraction==0


def test_nonzero_constant_and_low_variance_are_distinct():
    x=np.ones((128,4))*3
    x[:,2:]+=np.arange(128)[:,None]*1e-5
    q=extractor().extract(x)
    assert q.groups['a'].stuck and q.groups['a'].zero_fraction==0
    assert q.groups['b'].low_variance and not q.groups['b'].stuck


@pytest.mark.parametrize('bad',['mask','nan','inf'])
def test_signal_only_rejects_hidden_mask_and_nonfinite(bad):
    x=np.ones((128,4))
    mask=np.ones_like(x,dtype=bool) if bad=='mask' else None
    if bad!='mask':x[0,0]=np.nan if bad=='nan' else np.inf
    with pytest.raises(ValueError,match='NO mask'):extractor().extract(x,mask)


def test_analytic_variation_and_entropy_gates():
    x=np.arange(128,dtype=float)[:,None]*np.ones((1,4))
    q=extractor().extract(x)
    assert q.fluctuation_rms==1 and q.noise_proxy_rms==0
    stats=prediction_stats(np.array([.9,.1]),2)
    assert decide(PolicyConfig(Policy.QUALITY,(.5,.5),signal_only=True,max_fluctuation_rms=1),1,stats,q).exit_now
    assert not decide(PolicyConfig(Policy.QUALITY,(.5,.5),signal_only=True,max_fluctuation_rms=.9),1,stats,q).exit_now
    assert not decide(PolicyConfig(Policy.QUALITY,(.5,.5),signal_only=True,max_normalized_entropy=.1),1,stats,q).exit_now


@pytest.mark.parametrize('gate',[{'max_zero_group_fraction':.99},{'max_low_variance_groups':0},
    {'max_stuck_groups':0},{'max_unchanged_group_fraction':.99}])
def test_signal_gates_block_zero_group(gate):
    q=extractor().extract(np.zeros((128,4)))
    stats=prediction_stats(np.array([.99,.01]),2)
    assert not decide(PolicyConfig(Policy.QUALITY,(.5,.5),signal_only=True,**gate),1,stats,q).exit_now
    assert decide(PolicyConfig(Policy.CONFIDENCE,(.5,.5)),1,stats,q).exit_now
    assert decide(PolicyConfig(Policy.QUALITY,(.5,.5),signal_only=True,**gate),3,stats,q).exit_now


def test_fast_and_scalar_identical_for_every_declared_gate(tmp_path):
    plan=fixture_plan(tmp_path)
    bundles=validate_plan(plan,tmp_path,fixture=True,calibration_only=True)['validation']
    quality={**plan['quality'],'signal_only':True}
    model=mock_loader(tmp_path,plan['models'][0],plan['schema'])
    cache=collect_validation(model,bundles,quality,tmp_path)
    fast=FastScorer(model,cache)
    search={**plan['search'],'quality_candidates':signal_gates(),'confidence_grid':[0.,.5,1.]}
    for config in [PolicyConfig(Policy.FULL)]+sum(candidate_configs(search).values(),[]):
        assert fast.score(config)==score(config,model,cache)
    # Full skips heads, late adaptive executes both; never reuse cumulative Full cost.
    cost=model.cost.macs
    full=fast.score(PolicyConfig(Policy.FULL))[0]['clean']['mean_macs']
    late=fast.score(PolicyConfig(Policy.CONFIDENCE,(1.,1.)))[0]['clean']['mean_macs']
    assert late-full==cost['head1']+cost['head2']


def test_no_compute_gain_falls_back_even_with_feasible_f1(tmp_path):
    plan=fixture_plan(tmp_path)
    bundles=validate_plan(plan,tmp_path,fixture=True,calibration_only=True)['validation']
    model=mock_loader(tmp_path,plan['models'][0],plan['schema'])
    search={**plan['search'],'confidence_grid':[1.],'require_compute_gain':True,'vectorized_search':True,
            'quality_candidates':signal_gates()}
    frozen,_=calibrate(model,bundles,{**plan['quality'],'signal_only':True},search,tmp_path)
    for result in frozen['selected'].values():
        assert result['feasible_candidates']>0 and result['feasible_compute_gain_candidates']==0
        assert result['config']['policy']=='full'


def test_main_protocol_grid_and_final_test_guard(tmp_path):
    root=Path(__file__).resolve().parents[1]
    plan=make_plan(json.loads((root/'configs/ready_plan.json').read_text(encoding='utf-8')))
    assert len(plan['search']['quality_candidates'])==20
    candidates=candidate_configs(plan['search'])
    assert len(candidates['confidence_only'])==64 and len(candidates['quality_aware'])==1344
    assert set(plan['search']['condition_weights'].values())=={.1}
    assert plan['quality']['signal_only'] and plan['final_test_authorized'] is False
    with pytest.raises(ValueError,match='awaiting user confirmation'):
        execute_plan(plan,tmp_path,tmp_path/'forbidden',lambda *a:pytest.fail('must not load model'))


def test_signal_cache_never_reads_hidden_observed_or_mask(tmp_path):
    plan=fixture_plan(tmp_path)
    bundles=validate_plan(plan,tmp_path,fixture=True,calibration_only=True)['validation']
    quality={**plan['quality'],'signal_only':True}
    model=mock_loader(tmp_path,plan['models'][0],plan['schema'])
    before=collect_validation(model,bundles,quality,tmp_path)
    for b in bundles:
        b.arrays['X_observed']=np.full_like(b.arrays['X'],999)
        b.arrays['valid_mask']=np.zeros_like(b.arrays['X'],dtype=bool)
        b.arrays['y']=np.full(b.n,2,dtype=np.int64)
    after=collect_validation(model,bundles,quality,tmp_path)
    for (_,_,s1,q1),(_,_,s2,q2) in zip(before,after):
        assert s1==s2 and q1==q2


def test_condition_order_does_not_change_selected_policy(tmp_path):
    plan=fixture_plan(tmp_path)
    bundles=validate_plan(plan,tmp_path,fixture=True,calibration_only=True)['validation']
    model=mock_loader(tmp_path,plan['models'][0],plan['schema'])
    quality={**plan['quality'],'signal_only':True}
    search={**plan['search'],'vectorized_search':True,'quality_candidates':signal_gates()}
    first,trace1=calibrate(model,bundles,quality,search,tmp_path)
    search2={**search,'condition_weights':dict(reversed(list(search['condition_weights'].items())))}
    second,trace2=calibrate(model,list(reversed(bundles)),quality,search2,tmp_path)
    assert first['selected']==second['selected']
    assert trace1==trace2
