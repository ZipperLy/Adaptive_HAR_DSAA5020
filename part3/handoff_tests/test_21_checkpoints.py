from pathlib import Path
import json,os
import numpy as np
import keras,torch,pytest
from support import LayerObserver,component
from adaptivehar_part3.model_io import load_keras
from adaptivehar_part3.team_data import TeamV1Adapter
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.policies import PolicyConfig,Policy,Decision
import adaptivehar_part3.engine as engine_module

ROOT=Path(__file__).resolve().parents[1]
CATALOG=json.loads((ROOT/'provenance/part2_model_inventory.json').read_text(encoding='utf-8'))

@pytest.fixture(scope='session')
def validation():
    adapter=TeamV1Adapter(Path(os.environ.get('PART3_PART1_DATA',ROOT.parent/'Adaptive_HAR_DSAA5020/data/processed/v1_official')),ROOT/'provenance/team_data_acceptance/team_v1_inventory.json')
    b=adapter.load('val_clean.npz').bundle
    return b.arrays['X'][[0,100,500]].copy()

@pytest.mark.parametrize('spec',CATALOG['models'],ids=[m['id'] for m in CATALOG['models']])
def test_trained_weight_acceptance(spec,validation,evidence,monkeypatch):
    captured=[];load_original=keras.models.load_model
    def capture(*args,**kwargs):
        model=load_original(*args,**kwargs);captured.append(model);return model
    with monkeypatch.context() as patch:
        patch.setattr(keras.models,'load_model',capture)
        prepared=load_keras(ROOT,spec,CATALOG['schema'])
    a=prepared.adapter;original=captured[0]
    views={name:getattr(a,name).__defaults__[0] for name in ['stage1','head1','stage2','head2','stage3']}
    weights={id(w) for view in views.values() for w in view.weights}
    # Compare against the actual deserialized full graph, not a graph rebuilt
    # from cut views (Keras intermediate tensor clones need not reconnect).
    assert original.count_params()==93836
    assert weights=={id(w) for w in original.weights}
    assert all(any(w is ow for ow in original.weights) for view in views.values() for w in view.weights)
    before=[keras.ops.convert_to_numpy(w).copy() for w in original.weights]
    errors=[]
    synthetic=np.random.default_rng(42).normal(size=(3,128,18)).astype(np.float32)
    synthetic[1,:,:6]=0;synthetic[2,:,12:]=synthetic[2,:1,12:]
    with torch.inference_mode():
        for x in (synthetic,validation):
            reference=original(x,training=False)
            f1=a.stage1(x);f2=a.stage2(f1)
            outputs=[a.head1(f1),a.head2(f2),a.stage3(f2)]
            for p,r in zip(outputs,reference):
                p,r=a.to_numpy(p),a.to_numpy(r)
                np.testing.assert_allclose(p,r,atol=1e-6,rtol=1e-5)
                errors.append(float(np.max(np.abs(p-r))))
    observer=LayerObserver(original);paths={}
    for target,full in [(1,False),(2,False),(3,False),(3,True)]:
        observer.reset()
        with observer.observe(),torch.inference_mode():
            ref=original(validation[:1],training=False)
            assert all(observer.counts[l.name]==1 for l in observer.layers)
            assert dict(observer.macs)==dict(prepared.cost.macs)
            observer.reset()
            with monkeypatch.context() as patch:
                # Force routes only for execution correctness, NOT real policy
                # selection; trained softmax may equal 1 at an earlier exit.
                if not full:patch.setattr(engine_module,'decide',lambda cfg,j,stats,q:Decision(j==target,'forced_acceptance_route'))
                record=InferenceEngine(a,PolicyConfig(Policy.FULL if full else Policy.CONFIDENCE),cost_profile=prepared.cost).predict_one(validation[0],sample_id='software-verification')
            visited={'stage1'}
            if target>=2:visited.add('stage2')
            if target==3:visited.add('stage3')
            if not full:
                visited.add('head1')
                if target>=2:visited.add('head2')
            assert record.exit_id==target
            for l in observer.layers:assert observer.counts[l.name]==int(component(l.name) in visited),l.name
            if target>=2:
                assert observer.inputs['block2_sepconv1'] is observer.outputs['block1_pool']
                assert observer.inputs['block2_proj'] is observer.outputs['block1_pool']
            if target==3:
                assert observer.inputs['block3_sepconv1'] is observer.outputs['block2_pool']
                assert observer.inputs['block3_proj'] is observer.outputs['block2_pool']
            actual=a.to_numpy(observer.outputs[f'exit{target}']);expected=a.to_numpy(ref[target-1])
            np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-5)
            assert record.estimated_macs==sum(observer.macs.values())
            paths['full' if full else f'forced_e{target}']={'macs':record.estimated_macs,
                'counts':{l.name:observer.counts[l.name] for l in observer.layers},
                'max_abs_error':float(np.max(np.abs(actual-expected)))}
    for old,w in zip(before,original.weights):np.testing.assert_array_equal(old,a.to_numpy(w))
    evidence['models'][spec['id']]={'checkpoint_sha256':spec['checkpoint']['sha256'],'parameter_count':93836,
        'shared_weight_state_objects':len(weights),'probability_max_abs_errors_synthetic_then_validation':errors,
        'validation_indices':[0,100,500],'paths':paths,'weights_bn_unchanged':True,
        'test_files_or_metrics_used':False,'latency_not_benchmarked':True}
