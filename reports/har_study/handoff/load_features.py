"""NumPy-only loader. Does not load evaluation masks into model inputs."""
from pathlib import Path
import json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
SCHEMA=json.loads((ROOT/'schema.json').read_text(encoding='utf8'))
def load(name,feature='hybrid39'):
    if name not in {p.stem for p in (ROOT/'inputs').glob('*.npz')}:
        raise ValueError('Unknown split or case')
    with np.load(ROOT/'inputs'/(name+'.npz'),allow_pickle=False) as a:
        blocks={'original150':['axis90','mag30','freq30'],'axis_hybrid129':['axis90','hybrid39']}
        keys=blocks.get(feature,[feature])
        return np.hstack([a[k] for k in keys]),a['y'],a['subject_id']
if __name__=='__main__':
    manifest=json.loads((ROOT/'manifest.json').read_text(encoding='utf8'))
    for file,digest in manifest.items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest
    yval=load('val_clean')[1]
    for file in sorted((ROOT/'inputs').glob('*.npz')):
        with np.load(file,allow_pickle=False) as a:
            y=a['y']; ids=a['subject_id']
            assert set(ids).isdisjoint({102,108})
            for k,d in [('axis90',90),('mag30',30),('freq30',30),('robust30',30),('mag39',39),('hybrid39',39),('quality',11)]:
                arr=a[k]
                assert arr.shape==(len(y),d) and np.isfinite(arr).all()
            if file.stem.startswith('extra_'):
                assert (ids>=200).all()
            else:
                assert a['X'].shape==a['missing_mask'].shape==(len(y),18,128)
                assert np.isfinite(a['X']).all()
                if file.stem!='train_clean':
                    assert set(ids)=={101} and np.array_equal(y,yval)
            assert load(file.stem,'axis_hybrid129')[0].shape==(len(y),129)
    print('All hashes, dimensions, identities and validation labels verified.')
