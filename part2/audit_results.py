"""Check recorded observations and aggregates. Optionally inspect exported Keras configs."""
import csv, json, math, sys
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

root = Path(__file__).resolve().parent / "records"
v2 = root / "outputs_v2"
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
meta = read(root/"meta.json")
manifest = read(v2/"part3_handoff_manifest.json")
matrix = rows(v2/"summary_matrix.csv")
splits = [*manifest["splits"], "physics_compound"]
cfg = {s:read(v2/s/"run_config.json") for s in splits}
sel = {s:read(v2/s/"selection.json") for s in splits}
prob = {s:sel[s]["selected_dropout_probability"] for s in splits}
rf, cnn, drop, jitter = "random_forest", "liteattcnn", "liteattcnn_group_dropout", "liteattcnn_group_dropout_jitter"
sf, noise, burst, flat = "sensor_failure_severe", "gaussian_noise_severe", "missing_burst_severe", "sensor_failure_flatline_severe"
b,p,d,j = "baseline","physics","diffusion","physics_compound"
files = [path for s in manifest["splits"].values() for key in ("baseline_checkpoints","group_dropout_checkpoints") for path in s[key]] + manifest["compound_robust_ablation"]["checkpoints"]
index = {(r["train_split"],r["model"],r["case"],r["exit"]):r for r in matrix}
def score(s,m,c,e="exit3",field="macro_f1_mean"):
    return index[s,m,c,"full" if m==rf else e][field]
def diagnostic(s,m,c,field="macro_f1",kind="per_imu_failure"):
    sub = [r for r in rows(v2/s/"diagnostics"/(kind+".csv")) if r["case"]==c and r["model"]==m and r["exit"]==("full" if m==rf else "exit3") and (m==rf or float(r["dropout_probability"])==(0 if m==cnn else prob[s]))]
    assert sorted(int(r["seed"]) for r in sub)==[42,43,44]
    values = [float(r[field]) for r in sub]
    return mean(values), stdev(values)
def audit():
    assert len(index)==len(matrix)==240 and len(set(files))==len(files)==21
    assert (meta["acc_scale"],meta["target_fs_hz"],meta["window_size"],meta["window_stride"])==("16g",50,128,64)
    assert meta["split"]==dict(train_subjects=[103,104,105,106,107,109],val_subjects=[101],test_subjects=[102,108])
    assert meta["imu_groups"]==dict(wrist=[0,6],chest=[6,12],ankle=[12,18])
    assert len(meta["label_names"])==manifest["num_classes"]==12
    assert manifest["input_shape"]==[128,18] and manifest["input_layout"]=="NTC"
    co=meta["corruptions_config"]
    levels=["mild","mid","severe"]
    assert [co["gaussian_noise"][l]["sigma"] for l in levels]==[0.2,0.5,1.]
    assert [co["sensor_failure"][l]["window_prob"] for l in levels]==[0.30,0.65,1.]
    assert [round(100*meta["eval_benchmarks"]["test_missing_burst_"+l]["missing_rate"],1) for l in levels]==[2.2,9.9,30.8]
    assert list(prob.values())==[.3,.65,.65,.65]
    nref=nraw=0
    for s in splits:
        c=cfg[s]
        assert c["subjects"]==meta["split"] and c["imu_groups"]==meta["imu_groups"] and c["label_names"]==meta["label_names"]
        assert c["data_version"]==meta["version"]=="v1_official"
        train=meta["datasets"][c["train_dataset"]]
        assert c["n_train_windows"]==train["n"]=={b:9027,p:44766,d:45135,j:44766}[s]
        extra=[] if s==b else list(range(301,325) if s==d else range(201,225))
        assert sorted(c["train_subjects_observed"])==sorted(train["subjects"])==meta["split"]["train_subjects"]+extra
        assert [c[k] for k in ("epochs","batch_size","mixup_alpha","seeds","checkpoint_monitor","start_from_epoch","noise_jitter_std","dropout_fill_normalized","input_layout")]==[30,64,.2,[42,43,44],"val_loss",5,.3 if s==j else 0,0,"NTC"]
        assert all(c[k]==cfg[b][k] for k in ["packages","gpu","cuda","python","upstream_revision"])
        tune=rows(v2/s/"validation.csv")
        for a,target in sel[s]["validation_scores"].items():
            vals=[float(r["macro_f1"]) for r in tune if r["case"].startswith("sensor_failure_") and float(r["dropout_probability"])==float(a) and r["seed"]=="42" and r["exit"]=="exit3"]
            assert len(vals)==3 and math.isclose(mean(vals),target)
        assert float(max(sel[s]["validation_scores"], key=sel[s]["validation_scores"].get))==prob[s]
        data=rows(v2/s/"metrics.csv")
        assert all(r["n_windows"]=="4064" and r["split"]=="test" for r in data)
        for key,r in index.items():
            if key[0]!=s: continue
            sample=[t for t in data if (t["model"],t["case"],t["exit"])==key[1:] and t["dropout_probability"]==r["dropout_probability"]]
            assert sorted(int(t["seed"]) for t in sample)==c["seeds"] and r["n_seeds"]=="3"
            for metric in ("accuracy","macro_f1"):
                vals=[float(t[metric]) for t in sample]
                for suffix,fn in (("_mean",mean),("_std",stdev)):
                    assert round(fn(vals),6)==float(r[metric+suffix]),(key,metric,suffix)
            nraw+=len(sample)
        val=rows(v2/s/"diagnostics"/"val_all_metrics.csv")
        assert all(r["n_windows"]=="1932" and r["split"]=="val" for r in val+tune)
        refs={jitter:manifest["compound_robust_ablation"]["validation_exit_macro_f1"]} if s==j else manifest["splits"][s]["validation_exit_macro_f1"]
        for m,cases in refs.items():
            for case,exits in cases.items():
                for ex,ref in exits.items():
                    vals=[float(r["macro_f1"]) for r in val if r["model"]==m and r["exit"]==ex and r["case"]==case and float(r["dropout_probability"])==(0 if m==cnn else prob[s])]
                    assert len(vals)==3 and round(mean(vals),4)==ref["mean"] and round(stdev(vals),4)==ref["std"]
                    nref+=1
        for f in (v2/s/"history").glob("*.csv"):
            h=rows(f)
            assert len(h)==30
            if s==b and "p030" in f.name:
                print(f.stem,"best epoch",int(min(h[5:],key=lambda r:float(r["val_loss"]))["epoch"])+1)
    assert nref==84 and nraw==720
    for case in {r["case"] for r in matrix}:
        assert float(score(j,jitter,case))>max(float(score(p,m,case)) for m in (cnn,drop))
    assert diagnostic(j,jitter,flat,kind="flatline_generalization")[0]>diagnostic(p,drop,flat,kind="flatline_generalization")[0]
    hist=rows(root/"outputs/seed43_p065.csv")
    assert int(max(hist,key=lambda r:float(r["val_exit3_accuracy"]))["epoch"])+1==3
    print("720 test rows, 240 summaries, 84 validation references, selection, split and history checks passed.")

def audit_models(folder):
    for file in files:
        with ZipFile(folder/file) as archive:
            a=json.loads(archive.read("config.json"))
        compile_cfg=a["compile_config"]
        opt=compile_cfg["optimizer"]
        assert opt["class_name"]=="AdamW" and opt["config"]["weight_decay"]==.0005
        lr=opt["config"]["learning_rate"]
        assert lr["class_name"]=="CosineDecay" and lr["config"]["warmup_steps"]*5==lr["config"]["decay_steps"]
        assert compile_cfg["loss_weights"]==dict(exit1=.3,exit2=.3,exit3=.4)
        assert all(v["config"]["label_smoothing"]==.1 for v in compile_cfg["loss"].values())
        costs=[0,0,0]
        for l in a["config"]["layers"]:
            t=l["class_name"]
            if t not in ("Conv1D","SeparableConv1D","Dense"): continue
            x=l["build_config"]["input_shape"]
            k=l["config"]
            if t=="Dense":
                costs[int(l["name"][4])-1]+=x[-1]*k["units"]
            else:
                i=int(l["name"][5])-1
                f=k["filters"]
                w=k["kernel_size"][0]
                assert f==[40,80,160][i] and w==(1 if "proj" in l["name"] else 5)
                costs[i]+=x[1]*x[2]*(w*f if t=="Conv1D" else w+f)
    print("21 model configs, cumulative MACs",[sum(costs[:i]) for i in (1,2,3)])
if __name__=="__main__":
    audit()
    if len(sys.argv)>1: audit_models(Path(sys.argv[1]))
