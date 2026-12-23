"""Independent trajectory simulations and interpolation comparisons."""
from .conditional import matched
import time
import numpy as np
import pandas as pd
from .protocol import (OUT, SEEDS, SITES, data, audit, folds, win, index, get_stats,
                       generate, fidelity, fill)

def spectrum(x):
    # Demeaned magnitude, Hann taper, remove DC. Each row sums to 1 if nonconstant.
    m=np.linalg.norm(x.astype('f8'),axis=1)
    p=abs(np.fft.rfft((m-m.mean(1,keepdims=True))*np.hanning(128),axis=1)[:,1:])**2
    s=p.sum(1,keepdims=True)
    return p/np.maximum(s,1e-14),s[:,0]

def main():
    D=data();audit(D)
    frows=[]; sc=[]; detectors=[]; params=[]; dr=[]; start=time.perf_counter()
    for sid,tr,tst,mu,sd in folds(D):
        y=index(tst).label.to_numpy()
        orig=np.concatenate([s['signal'] for s in tst])
        native=[s['m'] for s in tst]
        ref_native=win(native).any(2)
        original=win([s['signal'] for s in tst]).reshape(len(y),3,2,3,128)
        for site,r,p,q in zip(SITES,*get_stats([s['m'] for s in tr])):
            params.append(dict(held=sid,site=site,rate=r,p=p,q=q))
        for seed in SEEDS:
            for mode in ('iid','markov','replay','motion','burst10','burst35','burst65'):
                ms=matched(tr,tst,seed) if mode=='motion' else generate(tr,tst,seed,mode)
                if mode in ('iid','markov','replay'):
                    frows.extend(fidelity(sid,tst,ms,mode,seed))
                extra=[m&~s['m'] for m,s in zip(ms,tst)]
                all_new=np.concatenate(extra)
                a=win(extra).any(2)
                i,g=np.where(a)
                h=np.repeat(all_new,6,1)
                if not len(i): continue
                r=original[i,g].reshape(-1,3,128)
                power,energy=spectrum(r)
                intact=~ref_native[i,g]
                base=dict(held=sid,mode=mode,seed=seed)
                for c in np.unique(y):
                    affected=(y==c)
                    dr.append(dict(**base,label=c,windows=affected.sum(),native=ref_native[affected].any(1).sum(),
                        added=a[affected].any(1).sum(),native_and_added=(ref_native[affected].any(1)&a[affected].any(1)).sum()))
                for method in ('mean','forward','linear','pchip'):
                    signal=fill(tst,ms,method,mu)
                    pred=np.concatenate(signal)
                    err=((pred-orig)/sd)[h].astype('f8')
                    assert np.isfinite(err).all()
                    z=win(signal).reshape(len(y),3,2,3,128)[i,g].reshape(-1,3,128)
                    hp,en=spectrum(z)
                    tv=.5*np.abs(hp-power).sum(1)
                    tv[en<=1.e-14]=1.0
                    delta=(np.abs(hp.argmax(1)-power.argmax(1))*50/128)
                    centroid=np.abs(((hp-power)*np.arange(1,65)).sum(1))*50/128
                    band=np.abs(np.add.reduceat(hp-power,[0,7,20],axis=1)).sum(1)/2
                    good=(energy>1e-14)
                    sc.append(dict(**base,method=method,removed=h.sum(),added_fraction=h.mean(),
                         affected_windows=a.any(1).sum(),site_windows=len(i),intact_site_windows=intact.sum(),
                         nrmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),tv=tv[good].mean(),
                         intact_tv=tv[good&np.repeat(intact,2)].mean() if (good&np.repeat(intact,2)).any() else np.nan,
                         flat_pred=(en<=1e-14).sum(),peak_hz=delta[good].mean(),centroid_hz=centroid[good].mean(),
                         band_tv=band[good].mean()))
                    for k,site in enumerate(SITES):
                        b=all_new[:,k]
                        if not b.any(): continue
                        sl=slice(6*k,6*k+6)
                        zz=(pred[b,sl]-orig[b,sl])/sd[sl]
                        for v in [0,1]:
                            idx=good&(np.repeat(g,2)==k)&(np.arange(len(tv))%2==v)
                            if not idx.any(): continue
                            detectors.append(dict(**base,method=method,site=site,modality=('acc','gyro')[v],
                                n=idx.sum(),nrmse=np.sqrt(np.mean(zz[:,v*3:v*3+3]**2)),tv=tv[idx].mean(),
                                peak_hz=delta[idx].mean(),centroid_hz=centroid[idx].mean(),band_tv=band[idx].mean()))
        print(sid,round(time.perf_counter()-start,1),flush=True)
    for fn,rows in [('simulator',frows),('interpolation',sc),('spectrum_site',detectors),
                    ('simulator_params',params),('coverage_added',dr)]:
        pd.DataFrame(rows).to_csv(OUT/(fn+'.csv'),index=False)

if __name__=='__main__': main()
