from dataclasses import replace
import numpy as np
import keras
import torch
from support import build_original_function,LayerObserver
from adaptivehar_part3.adapters import bind_keras_liteattcnn
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.budget import CostProfile
from adaptivehar_part3.policies import Policy,PolicyConfig
from adaptivehar_part3.final_bulk import predict_bulk


def test_real_bulk_compaction_and_batch1_parity():
    build,_=build_original_function();keras.utils.set_random_seed(1)
    original=build(input_shape=(16,6),num_classes=3,filters=[4,8,12],kernel_sizes=[3,3,3],exit_hidden_dims=[4,8],attention_type='none');original.eval()
    adapter=bind_keras_liteattcnn(original,model_factory=keras.Model,to_numpy=keras.ops.convert_to_numpy,inference_context=torch.inference_mode)
    cost=CostProfile({'stage1':2304,'head1':28,'stage2':1312,'head2':88,'stage3':1620},'fixture')
    x=np.random.default_rng(12).normal(size=(9,16,6)).astype(np.float32)
    for thresholds in ((0.,0.),(1.,0.),(1.,1.),(.5,.5)):
        engine=InferenceEngine(adapter,PolicyConfig(Policy.CONFIDENCE,thresholds),cost_profile=cost)
        sizes={name:[] for name in ('stage1','stage2','stage3')}
        def wrap(name,fn):
            def call(v):sizes[name].append(int(v.shape[0]));return fn(v)
            return call
        observed=replace(adapter,**{k:wrap(k,getattr(adapter,k)) for k in sizes})
        result,diag=predict_bulk(InferenceEngine(observed,engine.policy,cost_profile=cost),x,batch_size=9,boundary_epsilon=0)
        assert sizes['stage1']==[9]+[1]*diag['scalar_boundary_rechecks']
        if thresholds==(0.,0.):assert sizes['stage2']==sizes['stage3']==[]
        if thresholds==(1.,0.):assert sizes['stage2']==[9]+[1]*diag['scalar_boundary_rechecks'] and sizes['stage3']==[]
        # Exact random-model probability ties trigger declared scalar diagnostics.
        # First call is the compact batch; later calls (if any) are size one.
        for stage in (2,3):
            count=diag['bulk_component_row_counts'].get(f'stage{stage}',0)
            assert count==int(np.sum(result['exit_id']>=stage))
            if count:assert sizes[f'stage{stage}'][0]==count and all(v==1 for v in sizes[f'stage{stage}'][1:])
        for i in range(9):
            r=engine.predict_one(x[i],sample_id=str(i))
            assert (r.prediction,r.exit_id,r.estimated_macs)==(result['prediction'][i],result['exit_id'][i],result['estimated_macs'][i])
            assert abs(r.confidence-result['confidence'][i])<1e-6
