"""Cross-check schema, paired identities and temporal coherence in the handoff."""
from .protocol import HAND,ROOT,OUT,TRAIN
from .benchmark import GAPS,STRESS
import numpy as np
import pandas as pd
import json,hashlib,zipfile

def main():
    m=json.loads((HAND/'manifest.json').read_text())
    src=ROOT/'data/processed/v1_official'
    assert len(m)==50
    with zipfile.ZipFile(HAND.with_suffix('.zip')) as z:
        assert set(z.namelist())=={HAND.name+'/'+name for name in list(m)+['manifest.json']}
        for name,sha in m.items():
            assert hashlib.sha256(z.read(HAND.name+'/'+name)).hexdigest()==sha
            assert hashlib.sha256((HAND/name).read_bytes()).hexdigest()==sha
    idx=pd.read_csv(HAND/'val_index.csv')
    assert set(idx.subject)=={101}
    same=idx.segment.values[:-1]==idx.segment.values[1:]
    assert ((idx.start_50hz.diff().to_numpy()[1:])[same]==64).all()
    # Equality is exact on double-covered samples within each continuous segment.
    rows=[]
    with np.load(HAND/'inputs/val_clean.npz') as a:
        base=a['X']; y=a['y']; m0=a['missing_mask']
    assert np.array_equal(idx.label,y)
    for k in GAPS+STRESS+('motion',):
        with np.load(HAND/'inputs'/('stream_'+k+'.npz')) as a,np.load(HAND/'evaluation_only'/(k+'.npz')) as b:
            ex=b['affected_site_time']
            x=a['X']; mask=a['missing_mask']
            assert x.shape==(1932,18,128) and np.array_equal(a['y'],y)
            assert np.isfinite(x).all() and ex.shape==(1932,3,128)
            for v in (x,mask,ex):
                assert np.array_equal(v[:-1,:,64:][same],v[1:,:,:64][same])
            if k in GAPS+('motion',):
                new=np.repeat(ex,6,axis=1)
                assert (mask==(m0|new)).all() and not (m0&new).any()
                assert np.array_equal(x[~mask],base[~mask])
            else:
                unmarked=~ex.repeat(6,axis=1)
                assert np.array_equal(x[unmarked],base[unmarked])
                if k in ('failure','mixed'):
                    assert (x[mask&~m0]==0).all()
                else:assert np.array_equal(mask,m0)
            rows.append(dict(case=k,n=len(x),paired_overlaps=same.sum(),affected=ex.any((1,2)).sum(),
                             affected_sites=ex.any(2).sum(),native_or_flagged=mask.any((1,2)).sum()))
    for p in src.glob('val_*.npz'):
        with np.load(p) as a:
            h='val_clean' if p.stem=='val_clean' else 'v1_'+p.stem[4:]
            with np.load(HAND/'inputs'/(h+'.npz')) as b:
                for k in ('subject_id','X','y','missing_mask'):assert np.array_equal(a[k],b[k])
    with np.load(HAND/'inputs/train_clean.npz') as a:
        assert set(a['subject_id'])==set(TRAIN) and len(a['y'])==9027
    pd.DataFrame(rows).to_csv(OUT/'handoff_check.csv',index=False)
    print(len(m),'hashes and',len(rows),'continuous scenarios checked against',same.sum(),'overlap pairs each.')

if __name__=='__main__':main()
