"""Offline motion-matched mask replay. Activity labels enter scoring only."""
import numpy as np
import pandas as pd
from .protocol import data, folds, rng_for, generate, fidelity, OUT, SEEDS, win, index

def energy(s):
    acc=s['signal'].reshape(-1,3,2,3)[:,:,0,:].astype('f8')
    return np.r_[0.,np.cumsum(((np.linalg.norm(acc,axis=2)-9.81)**2).mean(1))]

def matched(train,tst,seed,n_candidates=64):
    # A block target uses the native linearly completed input, before adding holes.
    rng=rng_for(tst[0]['subject_id'],seed,'motion')
    masks=[s['m'] for s in train]
    cumulative=[energy(s) for s in train]
    lens=np.array([len(m) for m in masks])
    out=[]
    for s in tst:
        E=energy(s)
        n=len(E)-1
        a=np.zeros((n,3),bool)
        for start in range(0,n,1024):
            L=min(1024,n-start)
            counts=np.maximum(lens-L+1,0)
            offsets=np.r_[0,counts.cumsum()]
            k=rng.integers(offsets[-1],size=n_candidates)
            donors=np.searchsorted(offsets,k,side='right')-1
            loc=k-offsets[donors]
            target=np.sqrt((E[start+L]-E[start])/L)
            scores=np.sqrt(np.array([cumulative[j][t+L]-cumulative[j][t] for j,t in zip(donors,loc)])/L)
            best=np.argmin(abs(scores-target))
            p,j=loc[best],donors[best]
            a[start:start+L]=masks[j][p:p+L]
        out.append(a)
    return out

def main():
    rows=[]; spec=[]; detail=[]
    for held,tr,tst,mu,sd in folds(data()):
        labels=index(tst).groupby('segment',sort=False).label.first()
        y=np.concatenate([np.full(len(s['m'])//128, s['label']) for s in tst])
        ref=win([s['m'] for s in tst],128).any((1,2))
        assert len(y)==len(ref) and set(np.unique(y))<=set(labels)
        for seed in SEEDS:
            for mode in ['iid','markov','replay','motion']:
                ms=matched(tr,tst,seed) if mode=='motion' else generate(tr,tst,seed,mode)
                if mode=='motion':
                    spec.extend(fidelity(held,tst,ms,mode,seed))
                sim=win(ms,128).any((1,2))
                base=dict(held=held,seed=seed,model=mode)
                errs=[]
                for c in np.unique(y):
                    r=ref[y==c].mean(); p=sim[y==c].mean()
                    errs.append(abs(r-p))
                    detail.append(dict(**base,label=c,n=(y==c).sum(),native=r,simulated=p,ae=errs[-1]))
                def contrast(x):
                    if not (y==3).any() or not (y<3).any():return np.nan
                    return x[y==3].mean()-x[y<3].mean()
                rows.append(dict(**base,activity_mae=np.mean(errs),observed=ref.mean(),sim=sim.mean(),
                                 reference_delta=contrast(ref),sim_delta=contrast(sim)))
        print(held,flush=True)
    for k,d in [('conditioning',rows),('conditioning_class',detail),('simulator_motion',spec)]:
        pd.DataFrame(d).to_csv(OUT/(k+'.csv'),index=False)
    print(pd.DataFrame(rows).query('103 <= held <= 107').groupby('model').mean(numeric_only=True).to_string())

if __name__=='__main__':main()
