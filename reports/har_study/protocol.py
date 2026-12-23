"""Subject-isolated continuous sensor study. Run from project root as a module."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import wasserstein_distance
from scipy.spatial.transform import Rotation
from src.data.common import load_subject_segments, load_config, load_meta

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=HERE/"results"
OUT.mkdir(exist_ok=True)
HAND=ROOT/"exports"/"AdaptiveHAR_Features_v2_dev"
TRAIN=(103,104,105,106,107,109)
DEV=TRAIN+(101,)
SITES=("wrist","chest","ankle")
SEEDS=(42,43,44)
META=load_meta(ROOT/"data/processed/v1_official/meta.json")
NAMES=[META["label_names"][str(c)] for c in range(12)]
assert set(META['split']['train_subjects'])==set(TRAIN)
assert META['split']['val_subjects']==[101]

def win(xs, step=64):
    return np.concatenate([np.lib.stride_tricks.sliding_window_view(a,128,axis=0)[::step]
                           for a in xs if len(a)>=128]).copy()

def data():
    cfg=load_config(ROOT/"configs/data_config.yaml")
    assert cfg['window_size']==128 and cfg['window_stride']==64 and cfg['target_fs_hz']==50
    cfg['raw_data_dir']=str(next((ROOT/'Experiment').rglob('Protocol/subject103.dat')).parent.parent)
    out={}
    for sid in DEV:
        segs=load_subject_segments(cfg['raw_data_dir'],sid,cfg)
        for j,s in enumerate(segs):
            s['j']=j
            m=s['missing_mask'].reshape(-1,3,6)
            assert np.array_equal(m.any(-1),m.all(-1))
            s['m']=m[...,0]
        out[sid]=segs
    for ids,fn in [(TRAIN,'train_baseline_6subj'),((101,),'val_clean')]:
        with np.load(ROOT/f'data/processed/v1_official/{fn}.npz') as d:
            segs=[s for sid in ids for s in out[sid]]
            assert np.array_equal(win([s['signal'] for s in segs]),d['X_raw'])
            assert np.array_equal(win([s['missing_mask'] for s in segs]),d['missing_mask'])
            assert np.array_equal(index(segs).label,d['y'])
    return out

def index(segs):
    return pd.DataFrame([(s['subject_id'],s['j'],i,s['label']) for s in segs
                         for i in range(0,len(s['signal'])-127,64)],
                        columns=['subject','segment','start_50hz','label'])

def folds(D):
    for held in (101,)+TRAIN:
        train=[s for sid in TRAIN if sid!=held for s in D[sid]]
        tst=D[held]
        assert all(s['subject_id']!=held for s in train)
        x=win([s['signal'] for s in train])
        mu=x.mean((0,2))
        sd=x.std((0,2))
        assert (sd>0).all()
        if held==101:
            np.testing.assert_allclose(mu,META['scaler']['mean'],atol=1e-5)
            np.testing.assert_allclose(sd,META['scaler']['std'],atol=1e-5)
        yield held,train,tst,mu,sd

def runs(m):
    e=np.diff(np.r_[0,m,0].astype(np.int8))
    on,off=np.flatnonzero(e==1),np.flatnonzero(e==-1)
    return off-on,on[1:]-off[:-1]

def get_stats(ms):
    total=sum(map(len,ms))
    n=np.sum([a.sum(0) for a in ms],axis=0)
    on=np.sum([((~a[:-1])&a[1:]).sum(0) for a in ms],axis=0)
    off=np.sum([(a[:-1]&(~a[1:])).sum(0) for a in ms],axis=0)
    prev=np.sum([a[:-1].sum(0) for a in ms],axis=0)
    return n/total, on/np.maximum(1,total-len(ms)-prev), off/np.maximum(1,prev)

def audit(D):
    rows=[]
    for sid,segs in D.items():
        for c in sorted(set(s['label'] for s in segs)):
            sub=[s for s in segs if s['label']==c]
            ms=[s['m'] for s in sub]
            for g,site in enumerate((*SITES,'any')):
                masks=[a[:,g] if g<3 else a.any(1) for a in ms]
                wr=win(masks,128) if max(map(len,masks))>=128 else np.empty((0,128),bool)
                lens=np.concatenate([runs(a)[0] for a in masks])
                n=sum(map(len,masks))
                rows.append(dict(subject=sid,label=c,activity=NAMES[c],site=site,samples=n,
                    missing=sum(a.sum() for a in masks),events=len(lens),n_windows=len(wr),
                    intact=(~wr.any(1)).sum(),missing_rate=np.concatenate(masks).mean(),
                    affected=wr.any(1).mean() if len(wr) else np.nan))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'activity_by_person_site.csv',index=False)
    a=df[(df.subject!=101)&(df.site=='any')&(df.n_windows>0)]
    r=a.groupby(['label','activity']).agg(people=('subject','size'),n=('n_windows','sum'),
        intact=('intact','sum'),mean_person=('affected','mean'),sd_person=('affected','std'),
        mean_time=('missing_rate','mean')).reset_index()
    r['pooled']=1-r.intact/r.n
    r.to_csv(OUT/'activity_train.csv',index=False)
    from itertools import product
    # Within-user comparisons, equal weight per person. No window-level p-values.
    contrasts=[]
    for name,codes in [('walk',[3]),('run',[4]),('rope',[11]),('locomotion',[3,4,5,6,7,8,11])]:
        pair=[]
        for sid,t in a.groupby('subject'):
            u=t[t.label.isin([0,1,2])]; v=t[t.label.isin(codes)]
            if len(u) and len(v):
                pair.append([sid,1-u.intact.sum()/u.n_windows.sum(),1-v.intact.sum()/v.n_windows.sum()])
        z=np.array(pair); d=z[:,2]-z[:,1]
        p=np.mean(abs(np.array(list(product([-1,1],repeat=len(d))))@d)>=abs(d.sum())-1e-10)
        for sid,s,b in pair:
            contrasts.append(dict(contrast=name,subject=sid,posture=s,active=b,delta=b-s,
                                  n=len(d),mean_delta=d.mean(),exact_two_sided=p))
    pd.DataFrame(contrasts).to_csv(OUT/'activity_contrasts.csv',index=False)

def rng_for(held,seed,mode):
    return np.random.default_rng([held,seed,*mode.encode('ascii')])

def generate(train,tst,seed,mode):
    """Produce masks before windowing. Held labels never enter the generators."""
    donor=[s['m'] for s in train]
    rate,p,q=get_stats(donor)
    rng=rng_for(tst[0]['subject_id'],seed,mode)
    out=[]
    for s in tst:
        n=len(s['m'])
        a=np.zeros((n,3),bool)
        if mode=='iid':
            a=rng.random(a.shape)<rate
        elif mode=='markov':
            for g in range(3):
                i=0
                state=rng.random()<p[g]/(p[g]+q[g])
                while i<n:
                    L=rng.geometric(q[g] if state else p[g])
                    a[i:i+L,g]=state
                    state=not state
                    i+=L
        elif mode=='replay':
            # Random 1024-frame snippets, uniform among legal training starts.
            for i in range(0,n,1024):
                L=min(1024,n-i)
                weights=np.maximum([len(v)-L+1 for v in donor],0)
                j=rng.choice(len(donor),p=weights/weights.sum())
                k=rng.integers(weights[j])
                a[i:i+L]=donor[j][k:k+L]
        elif mode.startswith('burst'):
            L=int(mode[5:])
            # One site per 384-frame interval, at least one endpoint each side.
            for i in range(0,n-L-1,384):
                start=i+rng.integers(1,min(384,n-i)-L)
                a[start:start+L,rng.integers(3)]=1
        else: raise ValueError(mode)
        out.append(a)
    return out

def fidelity(sid,tst,ms,mode,seed):
    native=[s['m'] for s in tst]
    for g,site in enumerate(SITES):
        def summary(seq):
            lengths,gaps=zip(*(runs(a[:,g]) for a in seq))
            lens=np.concatenate(lengths); wait=np.concatenate(gaps)
            dist=win([a[:,g] for a in seq],128).mean(1)
            return (np.concatenate(seq)[:,g].mean(),(dist>0).mean(),lens,wait,dist)
        r,w,l,t,d=summary(native); R,W,L,T,D=summary(ms)
        wd=lambda a,b:wasserstein_distance(a,b) if min(len(a),len(b)) else np.nan
        yield dict(subject=sid,site=site,model=mode,seed=seed,rate_ref=r,rate=R,incidence_ref=w,
                   incidence=W,incidence_AE=abs(w-W),rate_AE=abs(r-R),runs_ref=len(l),runs=len(L),
                   duration_W1=wd(l,L),gap_W1=wd(t,T),window_W1=wd(d,D))

def fill(tst,ms,method,mu):
    # Discard all native imputations at missing points before fitting interpolants.
    out=[]
    for s,m in zip(tst,ms):
        x=s['signal'].copy()
        bad=s['m']|m
        for g in range(3):
            ix=np.flatnonzero(bad[:,g]); ok=np.flatnonzero(~bad[:,g])
            if not len(ix): continue
            col=slice(6*g,6*g+6)
            if not len(ok) or method=='mean':
                x[ix,col]=mu[col]
            elif method=='forward':
                prev=np.searchsorted(ok,ix)-1
                x[ix,col]=x[ok[np.maximum(0,prev)],col]
                x[ix[prev<0],col]=mu[col]
            elif method=='linear' or len(ok)<2:
                for c in range(6*g,6*g+6):
                    x[ix,c]=np.interp(ix,ok,x[ok,c])
            elif method=='pchip':
                f=PchipInterpolator(ok,x[ok,col],axis=0)
                x[ix,col]=f(np.clip(ix,ok[0],ok[-1]))
            else: raise ValueError(method)
        assert np.isfinite(x).all()
        out.append(x)
    return out

def perturb(tst,seed,case,sd,mu):
    rng=rng_for(tst[0]['subject_id'],seed,case)
    signals=[]; affected=[]
    for s in tst:
        x=s['signal'].copy(); n=len(x)
        marks=np.zeros((n,3),bool)
        if case=='rotate':
            a=rng.normal(size=(3,3)); a*=np.deg2rad(15)/np.linalg.norm(a,axis=1,keepdims=True)
            r=Rotation.from_rotvec(a).as_matrix()
            x=np.einsum('gij,tgmj->tgmi',r,x.reshape(n,3,2,3)).reshape(n,18).astype('f4')
            marks[:]=True
        elif case=='impulse':
            for t in range(0,n,128):
                u=rng.integers(t,min(t+128,n)); g=rng.integers(3)
                col=slice(g*6,g*6+6)
                x[u,col]+=sd[col]*5*rng.choice([-1,1],6)
                marks[u,g]=1
        elif case in ['white','colored','drift','stuck','mixed','failure','local']:
            for t in range(0,n,512):
                L=min(512,n-t); g=rng.integers(3)
                col=slice(g*6,g*6+6); sub=x[t:t+L,col]
                if case=='white':
                    x[t:t+L]+=rng.normal(size=(L,18))*.2*sd
                    marks[t:t+L]=1
                    continue
                marks[t:t+L,g]=1
                if case in ['colored','mixed','local']:
                    z=rng.normal(size=(L,6))
                    if case!='local':
                        from scipy.signal import lfilter
                        z=lfilter([.6],[1,-.8],z,axis=0,zi=.8*rng.normal(size=(1,6)))[0]
                    sub+=.5*z*sd[col]
                if case=='drift': sub+=np.linspace(0,1,L)[:,None]*sd[col]*rng.choice([-1,1],6)
                if case=='stuck': sub[:]=sub[0].copy()
                if case in ['failure','mixed']:
                    h=(g+1)%3 if case=='mixed' else g
                    marks[t:t+L,h]=1
                    x[t:t+L,h*6:h*6+6]=mu[h*6:h*6+6]
        else: raise ValueError(case)
        signals.append(x); affected.append(marks)
    return signals,affected
