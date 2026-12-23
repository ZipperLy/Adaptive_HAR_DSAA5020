"""Predefined S101-only check of the frozen v1 augmentations at equal label counts."""
from .protocol import HAND, OUT, SEEDS
from .benchmark import forest
import pandas as pd
import numpy as np

def read(name):
    with np.load(HAND/'inputs'/(name+'.npz')) as z:
        return z['axis90'],z['y']

def main():
    sources={key:read(name) for key,name in [('real','train_clean'),('physics','extra_physics'),
                                            ('diffusion','extra_diffusion')]}
    valid={p.stem:read(p.stem) for p in sorted((HAND/'inputs').glob('v1_*.npz'))}
    valid['val_clean']=read('val_clean')
    assert len(valid)==10
    x,y=sources['real']
    rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        extra={}
        for name,(xs,ys) in sources.items():
            ids=np.empty(len(y),int)
            for c in range(12):
                ids[y==c]=rng.choice(np.flatnonzero(ys==c),size=(y==c).sum(),replace=True)
            assert np.array_equal(ys[ids],y)
            extra[name]=xs[ids]
        extra['mixed']=np.where((rng.random((len(y),1))<.5),extra['physics'],extra['diffusion'])
        for name,add in extra.items():
            model=forest(seed).fit(np.vstack([x,add]),np.tile(y,2))
            for case,(signal,labels) in valid.items():
                pred=model.predict(signal)
                cm=np.bincount(labels*12+pred,minlength=144).reshape(12,12)
                f1=2*cm.diagonal()/(cm.sum(0)+cm.sum(1))
                rows.append(dict(seed=seed,source=name,condition=case,macro=f1.mean(),
                    **{f"f1_{c}":z for c,z in enumerate(f1)}))
            print(seed,name,flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'augmentation.csv',index=False)
    print(table.pivot_table(index='condition',columns='source',values='macro').round(4))

if __name__=='__main__':main()
