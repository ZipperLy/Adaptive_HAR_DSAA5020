import numpy as np
import pytest
from adaptivehar_part3.mock import MockStagedModel
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.policies import Policy,PolicyConfig
from adaptivehar_part3.quality import QualityConfig,QualityExtractor
from adaptivehar_part3.final_bulk import predict_bulk
from adaptivehar_part3.adapters import SharedComponentsAdapter
from adaptivehar_part3.budget import CostProfile


@pytest.mark.parametrize('policy,thresholds,expected',[(Policy.FULL,(1.,1.),3),(Policy.CONFIDENCE,(0.,0.),1),
    (Policy.CONFIDENCE,(1.,0.),2),(Policy.CONFIDENCE,(1.,1.),3),(Policy.QUALITY,(0.,0.),1)])
def test_bulk_conditional_and_scalar_parity(policy,thresholds,expected):
    model=MockStagedModel(42);x=np.random.default_rng(1).normal(size=(7,16,6)).astype(np.float32)
    extractor=QualityExtractor(QualityConfig({'a':(0,1),'b':(2,3),'c':(4,5)},.8,signal_only=True))
    engine=InferenceEngine(model,PolicyConfig(policy,thresholds,signal_only=policy==Policy.QUALITY),quality_extractor=extractor,cost_profile=model.cost_profile())
    got,diag=predict_bulk(engine,x,batch_size=4,boundary_epsilon=0)
    assert (got['exit_id']==expected).all()
    if expected==1:assert model.calls['stage2']==model.calls['stage3']==0
    if expected==2:assert model.calls['stage3']==0
    assert model.calls['stage1']==2
    for i in range(7):
        scalar=engine.predict_one(x[i],sample_id=str(i),observed=x[i])
        for key in ('prediction','exit_id','estimated_macs'):assert getattr(scalar,key)==got[key][i]
        assert scalar.confidence==pytest.approx(got['confidence'][i],abs=1e-6)


def test_mixed_batch_only_passes_surviving_features():
    seen={}
    def block(name):
        def call(f):seen[name]=f[:,0,0].tolist();return f
        return call
    def head(f,target):
        ok=f[:,0,0]==target
        return np.array([[.9,.1] if yes else [.6,.4] for yes in ok])
    adapter=SharedComponentsAdapter((4,1),2,block('b1'),lambda f:head(f,0),block('b2'),lambda f:head(f,1),block('b3'))
    adapter.stage3=lambda f:(block('b3')(f),np.tile([.9,.1],(len(f),1)))[1]
    engine=InferenceEngine(adapter,PolicyConfig(Policy.CONFIDENCE,(.8,.8)),cost_profile=CostProfile(dict.fromkeys(('stage1','stage2','stage3','head1','head2'),10),'fixture'))
    x=np.repeat(np.arange(3,dtype=np.float32)[:,None,None],4,axis=1)
    result,_=predict_bulk(engine,x)
    assert result['exit_id'].tolist()==[1,2,3]
    assert seen=={'b1':[0.,1.,2.],'b2':[1.,2.],'b3':[2.]}
