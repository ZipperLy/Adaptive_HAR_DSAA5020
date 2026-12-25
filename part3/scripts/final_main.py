"""Authorized E1-E9 only. Frozen policies, full conditional inference, paired BS1 timing."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime,timezone
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from adaptivehar_part3.data_io import read_json,digest,checked_file,model_inputs
from adaptivehar_part3.calibration import quality_config,validate_frozen
from adaptivehar_part3.experiments import validate_plan,_assert_policy_sources,write_json,write_csv
from adaptivehar_part3.model_io import load_keras
from adaptivehar_part3.engine import InferenceEngine
from adaptivehar_part3.policies import Policy,PolicyConfig
from adaptivehar_part3.quality import QualityExtractor
from adaptivehar_part3.metrics import classification
from adaptivehar_part3.final_bulk import predict_bulk
from calibrate_s101 import code_snapshot,file_hash
from adaptivehar_part3.delivery_integrity import calibration_hashes_match

CALIBRATION=ROOT/'outputs/s101_calibration_v2'
AUTHORIZED=ROOT/'configs/final_test_authorized.json'
MEASUREMENT=ROOT/'configs/final_measurement.json'


def directory_hashes(directory):
    return {str(p.relative_to(directory)):file_hash(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def prepare():
    frozen=read_json(CALIBRATION/'frozen_plan.json')
    assert file_hash(CALIBRATION/'frozen_plan.json')==read_json(CALIBRATION/'COMPLETE.json')['frozen_plan_file_sha256']
    approved=deepcopy(frozen);approved['final_test_authorized']=True
    bundles=validate_plan(approved,AUTHORIZED.parent,require_policies=True)
    clean=next(b for b in bundles['test'] if b.spec['id']=='clean')
    assert set(clean.arrays['subject_id'])=={'102','108'}
    rng=np.random.default_rng(20261224);selected=[]
    for subject in ('102','108'):
        ids=sorted(clean.arrays['source_sample_id'][clean.arrays['subject_id']==subject].tolist())
        selected+=sorted(rng.choice(ids,size=32,replace=False).tolist())
    assert len(set(selected))==64
    measurement={'purpose':'preregistered_final_test_measurement_not_policy_calibration',
        'declared_at_utc':datetime.now(timezone.utc).isoformat(),'authorization':'User approved final E1-E9 execution; only final_test_authorized changed',
        'source_frozen_plan':{'path':str((CALIBRATION/'frozen_plan.json').resolve()),'sha256':file_hash(CALIBRATION/'frozen_plan.json')},
        'measurement':approved['measurement'],'performance_batch_size':128,'timing_batch_size':1,
        'timing_subset_seed':20261224,'timing_samples_per_subject':32,'timing_samples_per_condition':64,
        'timing_source_ids':selected,'timing_subject_weighting':'32 S102 + 32 S108, balanced subset; not population-weighted full-cohort latency',
        'subset_pairing':'Same source windows across all ten corruption conditions, all nine models and three strategies',
        'selection_before_test_inference':True,'performance_coverage':'All 4064 windows x 10 conditions x 9 models x 3 policies',
        'full_inference_mode':'True conditional active-row batching, intermediate features reused; no offline speculative routing',
        'boundary_epsilon':1e-5,'boundary_rule':'If probability argmax, confidence threshold, or entropy threshold is within epsilon, rerun that policy/window via scalar engine; diagnostic work excluded from deployment MACs',
        'timing_parity_rule':'Every timed scalar prediction/exit/MAC must match saved full-cohort route; mismatch aborts, no threshold changes',
        'timing_scope':'Existing BS1 engine; preprocessed memory input to materialized prediction; quality/router included; model load/disk/normalization/CSV excluded',
        'quantiles':'linear per round; mean of five round P50/P95 is explicitly labelled; also retain individual timing observations',
        'threads':1,'device':'cpu','backend':'keras3_torch','observer_enabled':False,
        'calibration_files':directory_hashes(CALIBRATION)}
    write_json(AUTHORIZED,approved);write_json(MEASUREMENT,measurement)
    print('Authorized copy + fixed paired timing membership saved; NO test model inference performed.',flush=True)


def metric_rows(spec,b,outputs):
    rows=[]
    for role,result in outputs.items():
        for subject in ('pooled','102','108'):
            mask=np.ones(b.n,dtype=bool) if subject=='pooled' else b.arrays['subject_id']==subject
            metric=classification(b.arrays['y'][mask],result['prediction'][mask],12)
            rows.append({'model_id':spec['id'],'variant':spec['variant'],'training_seed':spec['seed'],
                'experiment_id':'E'+str(('baseline','physics','diffusion').index(spec['variant'])*3+('full','confidence_only','quality_aware').index(role)+1),
                'condition_id':b.spec['id'],'condition':b.spec['condition'],'severity':b.spec['severity'],
                'subject':subject,'strategy_role':role,'samples':int(mask.sum()),**metric,
                'mean_macs':float(result['estimated_macs'][mask].mean()),
                **{f'exit{j}_fraction':float(np.mean(result['exit_id'][mask]==j)) for j in (1,2,3)}})
    return rows


def timing_summary(spec,b,role,repeat,records):
    rows=[]
    for subject in ('pooled','102','108'):
        selected=records if subject=='pooled' else [r for r in records if r['subject_id']==subject]
        latency=np.array([r['latency_ms'] for r in selected])
        rows.append({'model_id':spec['id'],'variant':spec['variant'],'training_seed':spec['seed'],
            'condition_id':b.spec['id'],'subject':subject,'strategy_role':role,'repeat_id':repeat,'timing_samples':len(selected),
            'mean_latency_ms':float(latency.mean()),'p50_latency_ms':float(np.percentile(latency,50,method='linear')),
            'p95_latency_ms':float(np.percentile(latency,95,method='linear')),
            'mean_router_ms':float(np.mean([r['router_ms'] for r in selected])),
            'mean_quality_ms':float(np.mean([r['quality_ms'] for r in selected])),
            'mean_quality_plus_router_ms':float(np.mean([r['quality_ms']+r['router_ms'] for r in selected]))})
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.prepare:prepare();return
    if args.output is None:parser.error('--output required')
    original=read_json(CALIBRATION/'frozen_plan.json');plan=read_json(AUTHORIZED);measurement=read_json(MEASUREMENT)
    expected=deepcopy(original);expected['final_test_authorized']=True
    if plan!=expected or plan['final_test_authorized'] is not True:raise ValueError('Only authorization flag may change')
    if not calibration_hashes_match(CALIBRATION,measurement['calibration_files']):raise ValueError('Original calibration artifacts changed')
    os.environ.update(KERAS_BACKEND='torch',KERAS_HOME=str(ROOT/'.keras-experiments'),MPLCONFIGDIR=str(ROOT/'.matplotlib-experiments'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    import keras,torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);keras.utils.set_random_seed(20261224)
    code=code_snapshot();bundles=validate_plan(plan,AUTHORIZED.parent,require_policies=True)
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    write_json(output/'authorized_plan.json',plan);write_json(output/'measurement_protocol.json',measurement)
    write_json(output/'start_manifest.json',{'purpose':'formal_test_E1_E9','started_at_utc':datetime.now(timezone.utc).isoformat(),
        'code':code,'authorized_plan_sha256':file_hash(AUTHORIZED),'measurement_sha256':file_hash(MEASUREMENT),
        'runtime':{'python':sys.version,'platform':platform.platform(),'processor':platform.processor(),'cpu_identifier':os.environ.get('PROCESSOR_IDENTIFIER'),
            'logical_cpus':os.cpu_count(),'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
            'backend':keras.backend.backend(),'torch_threads':torch.get_num_threads(),'cuda_build':torch.version.cuda,
            'power_plan':'not_modified_or_controlled','background_load':'not_controlled; paired randomized interleaving and five rounds'},
        'observer_enabled':False})
    metrics=[];timing=[];differences=[];diagnostics=[]
    try:
        for pos,spec in enumerate(plan['models']):
            print(f"[{pos+1}/9] {spec['id']}: full cohort conditional inference",flush=True)
            child=output/spec['id'];child.mkdir(exist_ok=False)
            frozen=read_json(checked_file(AUTHORIZED.parent,spec['frozen_policy']));model=load_keras(AUTHORIZED.parent,spec,plan['schema'])
            assert model.observer_enabled is False
            validate_frozen(frozen,model,plan['schema']);_assert_policy_sources(frozen,bundles['validation'],bundles['test'])
            configs={'full':PolicyConfig(Policy.FULL),**{k:PolicyConfig(**v['config']) for k,v in frozen['selected'].items()}}
            extractor=QualityExtractor(quality_config(frozen['quality']))
            engines={role:InferenceEngine(model.adapter,config,quality_extractor=extractor,cost_profile=model.cost) for role,config in configs.items()}
            warm=model_inputs(bundles['validation'][0],spec['normalization'],AUTHORIZED.parent)
            with model.adapter.inference_context():
                for j in range(plan['measurement']['warmup_iterations']):
                    f1=model.adapter.stage1(warm[j:j+1]);model.adapter.to_numpy(model.adapter.head1(f1))
                    f2=model.adapter.stage2(f1);model.adapter.to_numpy(model.adapter.head2(f2));model.adapter.to_numpy(model.adapter.stage3(f2))
            for engine in engines.values():
                for j in range(plan['measurement']['warmup_iterations']):engine.predict_one(warm[j],sample_id='warmup',observed=warm[j])
            outputs={};csv_fields=['condition_id','strategy_role','sample_id','source_sample_id','subject_id','y_true','prediction','exit_id','confidence','entropy','normalized_entropy','estimated_macs','executed_stages','executed_heads']
            import csv
            with (child/'predictions.csv').open('x',encoding='utf-8-sig',newline='') as fp:
                writer=csv.DictWriter(fp,fieldnames=csv_fields);writer.writeheader()
                for b in bundles['test']:
                    x=model_inputs(b,spec['normalization'],AUTHORIZED.parent);outputs[b.spec['id']]={}
                    for role,engine in engines.items():
                        result,diag=predict_bulk(engine,x,batch_size=measurement['performance_batch_size'],boundary_epsilon=measurement['boundary_epsilon'])
                        outputs[b.spec['id']][role]=result
                        diagnostics.append({'model_id':spec['id'],'condition_id':b.spec['id'],'strategy_role':role,**diag})
                        np.savez_compressed(child/(b.spec['id']+'_'+role+'.npz'),**result,sample_id=b.arrays['sample_id'],source_sample_id=b.arrays['source_sample_id'])
                        for i in range(b.n):
                            exit_id=int(result['exit_id'][i]);heads=[3] if configs[role].policy==Policy.FULL else list(range(1,exit_id+1))
                            writer.writerow({'condition_id':b.spec['id'],'strategy_role':role,'sample_id':b.arrays['sample_id'][i],
                                'source_sample_id':b.arrays['source_sample_id'][i],'subject_id':b.arrays['subject_id'][i],'y_true':int(b.arrays['y'][i]),
                                **{k:result[k][i].item() for k in result},'executed_stages':str(list(range(1,exit_id+1))),'executed_heads':str(heads)})
                    rows=metric_rows(spec,b,outputs[b.spec['id']]);metrics.extend(rows)
                    c=outputs[b.spec['id']]['confidence_only'];q=outputs[b.spec['id']]['quality_aware']
                    for subject in ('pooled','102','108'):
                        mask=np.ones(b.n,dtype=bool) if subject=='pooled' else b.arrays['subject_id']==subject
                        differences.append({'model_id':spec['id'],'variant':spec['variant'],'training_seed':spec['seed'],'condition_id':b.spec['id'],'subject':subject,
                            'samples':int(mask.sum()),'different_predictions':int(np.sum(c['prediction'][mask]!=q['prediction'][mask])),
                            'different_exits':int(np.sum(c['exit_id'][mask]!=q['exit_id'][mask])),
                            'quality_gate_config':frozen['selected']['quality_aware']['config'],
                            'attribution_caveat':'Frozen strategies also differ in confidence thresholds; this is not a causal gate ablation'})
                    print('  cohort '+b.spec['id']+' complete',flush=True)
            print('  BS1 paired timing: 64 windows/condition x5 rounds x3 policies',flush=True)
            rng=np.random.default_rng(plan['measurement']['schedule_seed']);timing_writer=None
            with (child/'timing_samples.csv').open('x',encoding='utf-8-sig',newline='') as fp:
                for b in bundles['test']:
                    x=model_inputs(b,spec['normalization'],AUTHORIZED.parent)
                    mapping={str(v):i for i,v in enumerate(b.arrays['source_sample_id'])}
                    indices=np.array([mapping[v] for v in measurement['timing_source_ids']])
                    for repeat in range(plan['measurement']['repeats']):
                        records={role:[] for role in engines}
                        for i in rng.permutation(indices):
                            for role in rng.permutation(list(engines)):
                                r=engines[role].predict_one(x[i],sample_id=str(b.arrays['sample_id'][i]),observed=x[i]);reference=outputs[b.spec['id']][role]
                                if (r.prediction,r.exit_id,r.estimated_macs)!=(reference['prediction'][i],reference['exit_id'][i],reference['estimated_macs'][i]):
                                    raise ValueError('Bulk/scalar timed-path mismatch; abort without policy changes')
                                row={**r.to_dict(),'strategy_role':str(role),'model_id':spec['id'],'condition_id':b.spec['id'],'repeat_id':repeat,
                                    'source_sample_id':str(b.arrays['source_sample_id'][i]),'subject_id':str(b.arrays['subject_id'][i]),
                                    'runtime_observer':False,'batch_size':1,'timing_subset':True}
                                records[role].append(row)
                                if timing_writer is None:timing_writer=csv.DictWriter(fp,fieldnames=list(row));timing_writer.writeheader()
                                timing_writer.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
                        for role in engines:timing.extend(timing_summary(spec,b,role,repeat,records[role]))
                    print('  timed '+b.spec['id']+' complete',flush=True)
            write_json(child/'COMPLETE.json',{'model_id':spec['id'],'full_cohort_rows':3*10*4064,'timing_invocations':3*10*64*5,'bulk_scalar_checks_all_passed':True})
            write_json(child/'metrics.json',[r for r in metrics if r['model_id']==spec['id']])
            del model,engines,outputs;keras.backend.clear_session();gc.collect()
        write_json(output/'metrics.json',metrics);write_csv(output/'metrics.csv',metrics)
        write_json(output/'timing_rounds.json',timing);write_csv(output/'timing_rounds.csv',timing)
        write_json(output/'prediction_exit_differences.json',differences);write_json(output/'execution_diagnostics.json',diagnostics)
        if not calibration_hashes_match(CALIBRATION,measurement['calibration_files']) or code_snapshot()!=code:raise ValueError('Calibration or execution code changed during run')
        write_json(output/'COMPLETE.json',{'status':'completed','purpose':'formal_test_E1_E9','completed_at_utc':datetime.now(timezone.utc).isoformat(),
            'full_cohort_predictions':9*3*10*4064,'timing_invocations':9*3*10*64*5,'calibration_files_unchanged':True,
            'timing_subset_windows_per_condition':64,'test_subjects':['102','108'],'observer_enabled':False,
            'artifact_hashes':{str(p.relative_to(output)):file_hash(p) for p in sorted(output.rglob('*')) if p.is_file()}})
        print('COMPLETE E1-E9: all windows assessed; paired BS1 timing complete',flush=True)
    except BaseException as exc:
        write_json(output/'FAILED.json',{'status':'incomplete_not_final_results','error':repr(exc)});raise


if __name__=='__main__':main()
