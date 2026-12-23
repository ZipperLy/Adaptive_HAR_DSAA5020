"""Build a read-only exchange snapshot of training/validation features and signals."""
import json, shutil, zipfile, hashlib
from pathlib import Path
import numpy as np
from .protocol import data, folds, HAND, META, ROOT, HERE, SEEDS, win, index
from src.data.common import scale_windows
from .benchmark import blocks, quality, scenario, GAPS, STRESS

def save(path, kind, x, xr, mask, y, sid, mu, sd, raw=True):
    fields={'y':y, 'subject_id':sid}
    if raw:
        fields.update(X=x,missing_mask=mask)
    feats=[]
    for start in range(0,len(y),512):
        ix=slice(start,start+512)
        feat=blocks(xr[ix],mu,sd)
        q=quality(x[ix],mask[ix])
        feat['quality']=np.column_stack(list(q.values()))
        feats.append(feat)
    for k in ('axis90','mag30','freq30','robust30','mag39','hybrid39','quality'):
        fields[k]=np.concatenate([a[k] for a in feats]).astype('f4')
        assert np.isfinite(fields[k]).all()
    np.savez(path/(kind+'.npz'),**fields)
    return list(q)

def main():
    D=data()
    held,tr,t,mu,sd=next(folds(D))
    assert held==101
    inputs=HAND/'inputs'; truth=HAND/'evaluation_only'
    inputs.mkdir(parents=True,exist_ok=True);truth.mkdir(exist_ok=True)
    for name,segs in [('train',tr),('val',t)]:
        df=index(segs)
        df.to_csv(HAND/(name+'_index.csv'),index=False)
        sig=win([s['signal'] for s in segs])
        m=win([s['missing_mask'] for s in segs])
        y=df.label.to_numpy(); ids=df.subject.to_numpy()
        qnames=save(inputs,name+'_clean',scale_windows(sig,mu,sd),sig,m,y,ids,mu,sd)
    valid_rng=(df.segment.to_numpy()[1:]==df.segment.to_numpy()[:-1])
    for case in GAPS+STRESS+('motion',):
        signals,masked,marks=scenario(tr,t,SEEDS[0],case,mu,sd)
        xr=win(signals);m=win(masked).repeat(6,axis=1)
        x=scale_windows(xr,mu,sd)
        for mat in [x,m,win(marks)]:
            assert np.array_equal(mat[:-1,:,64:][valid_rng],mat[1:,:,:64][valid_rng])
        save(inputs,'stream_'+case,x,xr,m,y,ids,mu,sd)
        np.savez(truth/(case+'.npz'),affected_site_time=win(marks))
    src=ROOT/'data/processed/v1_official'
    for p in sorted(src.glob('val_*.npz')):
        if p.stem=='val_clean': continue
        with np.load(p) as a:
            assert np.array_equal(a['y'],y) and np.array_equal(a['subject_id'],ids)
            save(inputs,'v1_'+p.stem[4:],a['X'],a['X_raw'],a['missing_mask'],y,ids,mu,sd)
    for name,lower,source in [('physics',200,'train_physics_30subj'),('diffusion',300,'train_diffusion_aug')]:
        with np.load(src/(source+'.npz')) as a:
            s=a['subject_id']; ix=s>=lower
            assert ix.sum() in (35739,36108)
            save(inputs,'extra_'+name,a['X'][ix],a['X_raw'][ix],a['missing_mask'][ix],
                 a['y'][ix],s[ix],mu,sd,False)
    info={k:META[k] for k in ('label_names','channel_names','scaler','window_size','window_stride','target_fs_hz')}
    info.update(quality_order=qnames,seed=42,training=sorted(set(index(tr).subject.tolist())),
                validation=[101],snapshot='AdaptiveHAR_Features_v2_dev')
    (HAND/'schema.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    for p in ('README.md','load_features.py'):
        shutil.copyfile(HERE/'handoff'/p,HAND/p)
    files=sorted(p for p in HAND.rglob('*') if p.is_file() and p.name!='manifest.json' and '__pycache__' not in p.parts)
    manifest={p.relative_to(HAND).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (HAND/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    package=HAND.with_suffix('.zip')
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files+[HAND/'manifest.json']: z.write(p,p.relative_to(HAND.parent).as_posix())
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
        for name,sha in manifest.items():
            assert hashlib.sha256(z.read(HAND.name+'/'+name)).hexdigest()==sha
    print('Package verified',len(files)+1,'files',package.stat().st_size,'bytes')

if __name__=='__main__':main()
