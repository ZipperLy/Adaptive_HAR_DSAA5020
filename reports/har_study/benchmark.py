"""Fixed random-forest probes. Three paired seeds, one subject held out per fold."""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.data.common import scale_windows
from src.data.data_api import compute_quality_stats
from reports.data_feature_review.feature_audit import noise_features,auc
from reports.data_feature_review.paired_study import paired_blocks
from .protocol import OUT,SEEDS,SITES,win,index,folds,generate,fill,perturb,data

GAPS=('iid','markov','replay','burst10','burst35','burst65')
STRESS=('rotate','impulse','white','local','colored','drift','stuck','failure','mixed')
BLOCKS=('axis90','mag30','freq30','robust30','mag39','hybrid39','axis_hybrid129','original150')

def blocks(x,mu,sd):
    f=paired_blocks(x,mu,sd)
    f['axis_hybrid129']=np.column_stack([f['axis90'],f['hybrid39']])
    f['original150']=np.column_stack([f['axis90'],f['mag30'],f['freq30']])
    return f

def quality(x,m):
    return compute_quality_stats(x,m)|noise_features(x)

def scenario(train,tst,seed,case,mu,sd):
    native=[s["m"] for s in tst]
    if case=="clean":
        return [s["signal"] for s in tst],native,[np.zeros_like(a) for a in native]
    if case in GAPS or case=='motion':
        from .conditional import matched
        m=matched(train,tst,seed) if case=='motion' else generate(train,tst,seed,case)
        sig=fill(tst,m,'linear',mu)
        return sig,[a|b for a,b in zip(native,m)],[b&~a for a,b in zip(native,m)]
    sig,m=perturb(tst,seed,case,sd,mu)
    observed=[a.copy() for a in native]
    if case=='failure':
        observed=[a|b for a,b in zip(native,m)]
    if case=='mixed':
        observed=[a|(b&np.roll(b,1,axis=1)) for a,b in zip(native,m)]
    return sig,observed,m

def forest(seed):
    return RandomForestClassifier(n_estimators=64,max_features='sqrt',min_samples_leaf=2,
        class_weight='balanced_subsample',random_state=seed,n_jobs=5)

def assess(sid,seed,case,k,labels,guess,drift,hit):
    cm=np.bincount(12*labels+guess,minlength=144).reshape(12,12)
    f1=2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))
    n=cm.sum(1)
    ids=dict(held=sid,seed=seed,case=case,block=k)
    stats=dict(**ids,n=len(labels),classes=(n>0).sum(),macro=f1[n>0].mean(),
         accuracy=np.trace(cm)/cm.sum(),drift=drift.mean(),p95=np.percentile(drift,95),
         n_hit=hit.sum(),affected_drift=drift[hit].mean() if hit.any() else np.nan)
    per=[]
    for c in np.flatnonzero(n):
        z=drift[labels==c]
        per.append(dict(**ids,label=c,n=n[c],hits=cm[c,c],predicted=cm[:,c].sum(),f1=f1[c],
                        recall=cm[c,c]/n[c],drift=z.mean(),p95=np.percentile(z,95)))
    return stats,per

def noise_metrics(sid,seed,case,x,m,marked,ref,q95,y):
    q=quality(x,m)
    active=marked.any(1)
    if not active.any(): return []
    out=[]
    for key in ['hf_noise_rms','q25_all','q25_max','flat_channel_count','missing_rate']:
        cut=q95[key]
        row=dict(held=sid,seed=seed,case=case,metric=key,p95_train=cut,
             auc=auc(ref[key][active],q[key][active]),clean_fpr=(ref[key]>cut).mean(),
             detection=(q[key][active]>cut).mean(),n=active.sum())
        for c in (0,3,4,11):
            if np.any(y==c):row['fpr_'+str(c)]=(ref[key][y==c]>cut).mean()
        out.append(row)
    return out

def main(motion_only=False):
    D=data()
    start=time.perf_counter()
    for sid,tr,tst,mu,sd in folds(D):
        scores=[]; classes=[]; qual=[]; loc=[]
        train=win([s['signal'] for s in tr]); yt=index(tr).label.to_numpy()
        f=blocks(train,mu,sd); y=index(tst).label.to_numpy()
        base=win([s['signal'] for s in tst])
        b=blocks(base,mu,sd)
        scales={k:np.maximum(v.std(0),1e-8) for k,v in f.items()}
        q95={k:np.quantile(v,.95) for k,v in quality(scale_windows(train,mu,sd),win([s['missing_mask'] for s in tr])).items()}
        qref=quality(scale_windows(base,mu,sd),win([s['missing_mask'] for s in tst]))
        del train
        for seed in SEEDS:
            models={k:forest(seed).fit(f[k],yt) for k in BLOCKS}
            for case in (('motion',) if motion_only else ('clean',)+GAPS+STRESS+('motion',)):
                if case=='clean':
                    g=b; hit=np.zeros(len(y),bool)
                else:
                    signals,m,marks=scenario(tr,tst,seed,case,mu,sd)
                    xr=win(signals)
                    g=blocks(xr,mu,sd)
                    marked=win(marks).any(2)
                    hit=marked.any(1)
                    if case in ['impulse','white','colored','local','drift','stuck','failure','mixed','motion','replay','burst35']:
                        x=scale_windows(xr,mu,sd); mask=win(m).repeat(6,axis=1)
                        qual.extend(noise_metrics(sid,seed,case,x,mask,marked,qref,q95,y))
                        if case in ['local','colored','stuck','impulse','drift']:
                            q=noise_features(x)
                            z=np.stack([q['q25_'+s] for s in SITES],axis=1)
                            chosen=z.argmin(1) if case=='stuck' else z.argmax(1)
                            only=marked.sum(1)==1
                            for i in range(3):
                                ix=only&marked[:,i]
                                if ix.any():loc.append(dict(held=sid,seed=seed,case=case,site=SITES[i],
                                                             n=ix.sum(),correct=(chosen[ix]==i).sum()))
                for k in BLOCKS:
                    pred=models[k].predict(g[k])
                    drift=np.sqrt(np.mean(((g[k]-b[k])/scales[k])**2,axis=1))
                    r,p=assess(sid,seed,case,k,y,pred,drift,hit)
                    scores.append(r);classes.extend(p)
            print(sid,seed,round(time.perf_counter()-start,1),flush=True)
        for name,rows in [('features',scores),('per_class',classes),('quality',qual),('location',loc)]:
            path=OUT/f'{name}_{sid}.csv'
            out=pd.DataFrame(rows)
            if motion_only:
                if name=='location':continue
                prev=pd.read_csv(path)
                out=pd.concat([prev.loc[prev.case!='motion'],out],ignore_index=True)
                if name=='features':
                    out.loc[out.case=='clean','n_hit']=0
                    out.loc[out.case=='clean','affected_drift']=np.nan
            out.to_csv(path,index=False)

if __name__=='__main__':main()
