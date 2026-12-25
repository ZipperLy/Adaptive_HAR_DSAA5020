"""Vectorized finite search; gates use the SAME deployed decide function."""
from dataclasses import asdict,replace
import numpy as np
from .data_io import digest
from .policies import Policy,decide
from .metrics import classification


class FastScorer:
    def __init__(self,model,cache):
        self.model=model;self.cache=cache;self.arrays={};self.gates={}
        for b,_,stats,_ in cache:
            self.arrays[b.spec['id']]=(np.array([[s.prediction for s in row] for row in stats]),
              np.array([[s.confidence for s in row] for row in stats]))

    def score(self,config):
        result={};routes={};cost=self.model.cost.macs
        path_cost=np.array([cost['stage1']+cost['head1'],cost['stage1']+cost['head1']+cost['stage2']+cost['head2'],sum(cost.values())])
        for b,_,stats,quality in self.cache:
            key=b.spec['id'];pred,confidence=self.arrays[key]
            if config.policy==Policy.FULL:
                exits=np.full(b.n,2);macs=np.full(b.n,cost['stage1']+cost['stage2']+cost['stage3'])
            else:
                gate=np.ones((b.n,2),dtype=bool)
                if config.policy==Policy.QUALITY:
                    neutral=replace(config,confidence_thresholds=(0.,0.))
                    gate_key=(key,digest(asdict(neutral)))
                    if gate_key not in self.gates:
                        self.gates[gate_key]=np.array([[decide(neutral,j+1,row[j],q).exit_now for j in range(2)] for row,q in zip(stats,quality)])
                    gate=self.gates[gate_key]
                accepted=(confidence[:,:2]>=np.asarray(config.confidence_thresholds)) & gate
                exits=np.where(accepted[:,0],0,np.where(accepted[:,1],1,2))
                macs=path_cost[exits]
            selected=pred[np.arange(b.n),exits]
            result[key]={**classification(b.arrays['y'],selected,self.model.adapter.num_classes),'mean_macs':float(macs.mean()),
                         'exit_distribution':{str(j):float(np.mean(exits==j-1)) for j in (1,2,3)}}
            routes[key]=(selected.tolist(),(exits+1).tolist())
        return result,routes
