"""Integrity/schema/source acceptance only. No models, metrics or policy fitting."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from adaptivehar_part3.team_data import file_sha256


def write(path,data):
    with Path(path).open("x",encoding="utf-8") as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def accept(repo,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    repo=Path(repo).resolve();manifest=json.loads((repo/"release/team-manifest.json").read_text(encoding="utf-8"))
    archive=repo/"exports/github"/manifest["archive"]["name"]
    assert archive.stat().st_size==manifest["archive"]["size"]
    whole=hashlib.sha256();parts=[]
    with archive.open("rb") as f:
        for item in manifest["parts"]:
            part=hashlib.sha256();remaining=item["size"]
            while remaining:
                b=f.read(min(1024*1024,remaining));assert b
                remaining-=len(b);part.update(b);whole.update(b)
            assert part.hexdigest()==item["sha256"];parts.append(item["name"])
    assert whole.hexdigest()==manifest["archive"]["sha256"]
    mappings={"data/processed/v1_official/":repo/"data/processed/v1_official",
       "exports/AdaptiveHAR_Features_v2_dev/":repo/"exports/AdaptiveHAR_Features_v2_dev",
       "Experiment/PAMAP2_Dataset/":repo/"Experiment/Dataset/pamap2+physical+activity+monitoring/PAMAP2_Dataset/PAMAP2_Dataset"}
    installed=[]
    with ZipFile(archive) as z:
        listing=z.read("AdaptiveHAR_Team/SHA256SUMS.txt").decode("utf-8")
        hashes={"AdaptiveHAR_Team/"+name:sha for sha,name in (line.split("  ",1) for line in listing.splitlines())}
        infos=[i for i in z.infolist() if not i.is_dir()]
        assert len({i.filename for i in infos})==len(infos),"Duplicate archive members"
        for item in infos:
            for prefix,dest in mappings.items():
                anchor="AdaptiveHAR_Team/02_Project/"+prefix
                if item.filename.startswith(anchor):
                    target=dest/item.filename[len(anchor):]
                    assert target.resolve().is_relative_to(dest.resolve())
                    assert target.stat().st_size==item.file_size
                    sha=file_sha256(target);assert sha==hashes[item.filename],str(target)
                    installed.append({"path":str(target.relative_to(repo)),"bytes":item.file_size,"sha256":sha})
        candidates=[{"name":i.filename,"bytes":i.file_size} for i in infos
                    if i.filename.lower().endswith((".keras",".h5",".hdf5",".pt",".pth",".onnx",".tflite",".ckpt"))]
        write(output/"archive_inventory.json",{"archive_sha256":whole.hexdigest(),"verified_parts":parts,
            "members":[{"name":i.filename,"bytes":i.file_size} for i in infos],
            "total_uncompressed_bytes":sum(i.file_size for i in infos),"installed_files":installed,
            "installed_bytes":sum(i["bytes"] for i in installed),"weight_candidates":candidates,
            "remaining_free_bytes":shutil.disk_usage(repo).free})
    print(f"Verified ZIP and {len(installed)} installed files; weight candidates {len(candidates)}",flush=True)
    directory=repo/"data/processed/v1_official";meta=json.loads((directory/"meta.json").read_text(encoding="utf-8"))
    inventory={"purpose":"data_acceptance_not_har_performance", "meta_sha256":file_sha256(directory/"meta.json"),"files":{},
       "test_scope":"schema/normalization/source/pairing_only_no_predictions_or_policy_selection"}
    mu=np.array(meta["scaler"]["mean"],dtype=np.float32).reshape(1,18,1)
    sd=np.array(meta["scaler"]["std"],dtype=np.float32).reshape(1,18,1)
    assert np.isfinite(mu).all() and np.isfinite(sd).all() and (sd>0).all()
    files=sorted(directory.glob("*.npz"));assert len(files)==23
    clean={}
    for split in ("val","test"):
        p=directory/f"{split}_clean.npz"
        with np.load(p,allow_pickle=False) as z:clean[split]={k:z[k] for k in z.files}
    with np.load(directory/"train_baseline_6subj.npz",allow_pickle=False) as z:baseline={k:z[k] for k in z.files}
    required={"X","X_raw","y","subject_id","missing_mask"}
    expected_n={"train_baseline_6subj.npz":9027,"train_physics_30subj.npz":44766,"train_diffusion_aug.npz":45135}
    for path in files:
        name=path.name
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==required
            arrays={k:z[k] for k in z.files}
        x,raw,y,sid,mask=[arrays[k] for k in ("X","X_raw","y","subject_id","missing_mask")]
        assert x.dtype==raw.dtype==np.float32 and y.dtype==sid.dtype==np.int64 and mask.dtype==np.bool_
        assert x.shape==raw.shape==mask.shape==(len(y),18,128) and sid.shape==y.shape
        assert set(y.tolist())==set(range(12)) and np.isfinite(x).all() and np.isfinite(raw).all()
        error=0.
        for start in range(0,len(y),512):
            expected=(raw[start:start+512]-mu)/sd
            error=max(error,float(np.max(np.abs(expected-x[start:start+512]))))
            np.testing.assert_allclose(expected,x[start:start+512],rtol=1e-5,atol=1e-4)
        is_train=name.startswith("train_")
        split="train" if is_train else ("validation" if name.startswith("val_") else "test")
        if is_train:
            assert len(y)==expected_n[name]
            assert set(sid[sid<200].tolist())=={103,104,105,106,107,109}
            for k in required:assert np.array_equal(arrays[k][:9027],baseline[k]),(name,k)
            if "physics" in name:assert set(sid[sid>=200].tolist())==set(range(201,225))
            if "diffusion" in name:assert set(sid[sid>=200].tolist())==set(range(301,325))
            anchor=file_sha256(path);condition="training";level=None;condition_id=name[:-4]
        else:
            short="val" if split=="validation" else "test";base=clean[short]
            assert len(y)==(1932 if short=="val" else 4064)
            assert set(sid.tolist())==({101} if short=="val" else {102,108})
            assert np.array_equal(y,base["y"]) and np.array_equal(sid,base["subject_id"])
            assert (mask | ~base["missing_mask"]).all(),"Native flags must not disappear"
            if "gaussian_noise" in name:assert np.array_equal(mask,base["missing_mask"])
            if "missing_burst" in name or "sensor_failure" in name:
                valid=~mask;assert np.array_equal(x[valid],base["X"][valid]),"Unmasked coordinates changed/order differs"
            if "sensor_failure" in name:
                added=mask & ~base["missing_mask"]
                assert (x[added]==0).all(),"Injected missing flags must align to standardized zero fill"
            stem=name[len(short)+1:-4]
            condition,level=("clean",0) if stem=="clean" else stem.rsplit("_",1)
            condition_id=stem;anchor=file_sha256(directory/f"{short}_clean.npz")
        inventory["files"][name]={"sha256":file_sha256(path),"samples":len(y),"shape":list(x.shape),
            "dtypes":{k:str(v.dtype) for k,v in arrays.items()},"subjects":sorted(set(sid.tolist())),
            "class_counts":np.bincount(y,minlength=12).tolist(),"missing_fraction":float(mask.mean()),
            "normalization_max_abs_error":error,"split":split,"condition":condition,"severity":level,
            "condition_id":condition_id,"source_anchor_sha256":anchor,"pairing_verified":True,
            "pairing_scope":"fixed_generation_row_order+y/subject+unchanged_coordinates; no original timestamps in v1"}
        print(f"Accepted {name}: {x.shape} normalization error {error:.3g}",flush=True)
        del arrays,x,raw,y,sid,mask
    actual_mean=baseline["X_raw"].mean(axis=(0,2));actual_std=baseline["X_raw"].std(axis=(0,2))
    actual_std=np.where(actual_std<1e-6,1.,actual_std)
    np.testing.assert_allclose(actual_mean,mu.ravel(),rtol=1e-5,atol=1e-4)
    np.testing.assert_allclose(actual_std,sd.ravel(),rtol=1e-5,atol=1e-4)
    inventory["baseline_scaler_recomputed_from_training_only"]=True
    assert set(clean["val"]["subject_id"]).isdisjoint(set(clean["test"]["subject_id"]))
    write(output/"team_v1_inventory.json",inventory)
    write(output/"accepted_meta.json",meta)
    print("Data acceptance complete. No model/threshold/performance experiment performed.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--repo",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();accept(a.repo,a.output)
