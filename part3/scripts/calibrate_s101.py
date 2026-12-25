"""S101-only declared finite calibration. Never loads a test NPZ or test metric."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from math import fsum
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adaptivehar_part3.calibration import calibrate, save_calibration
from adaptivehar_part3.data_io import read_json, digest
from adaptivehar_part3.experiments import validate_plan, write_json, write_csv
from adaptivehar_part3.model_io import load_keras
from adaptivehar_part3.validation_protocol import make_plan


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_snapshot():
    sources = list((ROOT/'src').rglob('*.py'))+list((ROOT/'scripts').glob('*.py'))
    files = {str(p.relative_to(ROOT)).replace('\\','/'):file_hash(p) for p in sorted(sources)}
    repos = {}
    for name, directory in [('upstream',ROOT.parent/'upstream/efficienthar-lite'),('team',ROOT.parent/'Adaptive_HAR_DSAA5020')]:
        repos[name]={'commit':subprocess.check_output(['git','-C',str(directory),'rev-parse','HEAD'],text=True).strip(),
                     'tracked_changes':subprocess.check_output(['git','-C',str(directory),'status','--porcelain','--untracked-files=no'],text=True).strip()}
        if repos[name]['tracked_changes']:
            raise ValueError('Unexpected tracked changes to protected repository')
    return {'part3_source_files_sha256':files,'part3_source_tree_sha256':digest(files),'repositories':repos}


def export_cache(directory,cache):
    """Only model outputs and signal observables; y/conditions are NOT router inputs."""
    import numpy as np
    directory.mkdir(exist_ok=False)
    fields=['zero_fraction','low_variance','stuck','unchanged_fraction','fluctuation_rms','noise_proxy_rms']
    index=[]
    for b,_,stats,qualities in cache:
        if any(q is None or not q.signal_only or q.missing_ratio is not None for q in qualities):
            raise ValueError('Expected signal-only features, not missing telemetry')
        path=directory/(b.spec['id']+'.npz')
        groups=list(qualities[0].groups)
        np.savez_compressed(path,sample_id=b.arrays['sample_id'],source_sample_id=b.arrays['source_sample_id'],
            prediction=np.array([[s.prediction for s in row] for row in stats]),
            confidence=np.array([[s.confidence for s in row] for row in stats]),
            normalized_entropy=np.array([[s.normalized_entropy for s in row] for row in stats]),
            entropy=np.array([[s.entropy for s in row] for row in stats]),
            group_features=np.array([[[getattr(q.groups[g],f) for f in fields] for g in groups] for q in qualities]),
            feature_names=np.array(fields),group_names=np.array(groups),
            fluctuation_rms=np.array([q.fluctuation_rms for q in qualities]),
            noise_proxy_rms=np.array([q.noise_proxy_rms for q in qualities]))
        index.append({'path':str(path.resolve()),'sha256':file_hash(path),'data_fingerprint':b.fingerprint,
                      'samples':b.n,'subject_ids':sorted(set(b.arrays['subject_id'].tolist()))})
    write_json(directory/'index.json',{'purpose':'validation_offline_search_cache_not_runtime_latency','files':index})


def summaries(spec,frozen,trace):
    weights=frozen['search']['condition_weights'];total=fsum(weights.values())
    rows=[]
    for role,values in [('full',{'conditions':frozen['full_validation'],'config':{'policy':'full'},'reason':'reference'})]+list(frozen['selected'].items()):
        conditions=values['conditions']
        row={'model_id':spec['id'],'variant':spec['variant'],'seed':spec['seed'],'strategy_role':role,
             'deployed_policy':values['config']['policy'],'config':values['config'],
             'weighted_macro_f1':fsum(weights[k]*conditions[k]['macro_f1'] for k in sorted(weights))/total,
             'weighted_accuracy':fsum(weights[k]*conditions[k]['accuracy'] for k in sorted(weights))/total,
             'weighted_mean_macs':fsum(weights[k]*conditions[k]['mean_macs'] for k in sorted(weights))/total,
             'worst_f1_change_vs_full':min(conditions[k]['macro_f1']-frozen['full_validation'][k]['macro_f1'] for k in weights),
             'feasible_candidates':values.get('feasible_candidates',0),
             'feasible_compute_gain_candidates':values.get('feasible_compute_gain_candidates',0),
             'searched_candidates':sum(r['role']==role for r in trace),
             'exit_distribution':{str(j):fsum(weights[k]*conditions[k]['exit_distribution'][str(j)] for k in sorted(weights))/total for j in (1,2,3)},
             'reason':values['reason']}
        row['model_mac_saving_fraction']=1-row['weighted_mean_macs']/4113280
        if row['worst_f1_change_vs_full'] < -.010000000001:
            raise ValueError('Frozen policy violates per-condition constraint')
        rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=ROOT/'configs/s101_calibration_plan.json')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.prepare_only:
        plan=make_plan(read_json(ROOT/'configs/ready_plan.json'))
        plan['declared_at_utc']=datetime.now(timezone.utc).isoformat()
        write_json(args.plan,plan)
        print('Protocol declared, no inference: '+str(args.plan));return
    if args.output is None: parser.error('--output required for calibration')
    plan=read_json(args.plan);base=args.plan.resolve().parent
    # Only the predeclared protocol is accepted; no command-line threshold overrides.
    expected=make_plan(read_json(ROOT/'configs/ready_plan.json'))
    if {k:v for k,v in plan.items() if k!='declared_at_utc'} != expected:
        raise ValueError('Plan differs from the declared protocol')
    os.environ.update(KERAS_BACKEND='torch',KERAS_HOME=str(ROOT/'.keras-experiments'),
        MPLCONFIGDIR=str(ROOT/'.matplotlib-experiments'),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    import keras
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    keras.utils.set_random_seed(20261223)
    code=code_snapshot()
    bundles=validate_plan(plan,base,calibration_only=True)['validation']
    for b in bundles:
        if set(b.arrays['subject_id']) != {'101'} or b.n != 1932:
            raise ValueError('Only the accepted 1932 S101 validation windows may be calibrated')
        if 'valid_mask' in b.arrays or 'X_observed' in b.arrays:
            raise ValueError('Formal signal-only bundles must expose no packaged mask/observation')
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'declared_protocol.json',plan)
    write_json(args.output/'start_manifest.json',{'started_at_utc':datetime.now(timezone.utc).isoformat(),
        'declared_plan_sha256':file_hash(args.plan),'code':code,
        'runtime':{'python':platform.python_version(),'keras':keras.__version__,'torch':torch.__version__,
            'numpy':importlib.metadata.version('numpy'),'device':'cpu','backend':keras.backend.backend(),
            'threads':torch.get_num_threads(),'batch_size':128,'seed':20261223},
        'test_npz_loaded':False,'test_metrics_used':False,'runtime_latency_reported':False})
    all_rows=[];index={}
    for i,spec in enumerate(plan['models']):
        print(f"[{i+1}/9] {spec['id']}: S101 caching and finite search",flush=True)
        model=load_keras(base,spec,plan['schema'])
        child=args.output/spec['id']
        frozen,trace=calibrate(model,bundles,plan['quality'],plan['search'],base,
            cache_sink=lambda cache:export_cache(args.output/(spec['id']+'_cache'),cache))
        save_calibration(child,frozen,trace)
        index[spec['id']]={'path':str((child/'frozen_policy.json').resolve()),'sha256':file_hash(child/'frozen_policy.json')}
        rows=summaries(spec,frozen,trace);all_rows.extend(rows)
        write_json(child/'summary.json',rows)
        print(json.dumps([{k:r[k] for k in ('strategy_role','weighted_macro_f1','weighted_mean_macs','feasible_candidates','deployed_policy')} for r in rows]),flush=True)
        del model,frozen,trace
        keras.backend.clear_session();gc.collect()
    frozen_plan=json.loads(json.dumps(plan))
    frozen_plan['status']='S101_calibrated_policies_frozen_final_test_awaiting_confirmation'
    frozen_plan['readiness']['frozen_policies_available']=True
    for m in frozen_plan['models']:m['frozen_policy']=index[m['id']]
    frozen_plan['freeze']={'at_utc':datetime.now(timezone.utc).isoformat(),'code':code,
        'declared_plan_sha256':file_hash(args.plan),'validation_only':True,'test_npz_loaded':False,
        'calibration_index':index,'validation_data':[{'id':b.spec['id'],'file':b.spec['file'],'fingerprint':b.fingerprint,
            'source_file':b.spec.get('team_source_file')} for b in bundles]}
    frozen_plan['freeze']['content_sha256']=digest(frozen_plan)
    write_json(args.output/'frozen_plan.json',frozen_plan)
    write_json(args.output/'calibration_index.json',index)
    write_json(args.output/'summary.json',all_rows);write_csv(args.output/'summary.csv',all_rows)
    comparisons=[]
    for spec in plan['models']:
        rows={r['strategy_role']:r for r in all_rows if r['model_id']==spec['id']};c=rows['confidence_only'];q=rows['quality_aware']
        comparisons.append({'model_id':spec['id'],'quality_minus_confidence_weighted_f1':q['weighted_macro_f1']-c['weighted_macro_f1'],
            'quality_minus_confidence_mean_macs':q['weighted_mean_macs']-c['weighted_mean_macs'],
            'quality_requested_but_deployed_policy':q['deployed_policy'],
            'interpretation':'Validation selection only; larger quality search includes confidence degeneration; no test or latency conclusion'})
    write_json(args.output/'quality_vs_confidence.json',comparisons)
    if code_snapshot()!=code:raise ValueError('Code changed during calibration; freeze cannot be certified')
    write_json(args.output/'COMPLETE.json',{'models':9,'conditions':10,'windows_per_condition':1932,
        'search_rows_per_model':1408,'online_recheck_windows_per_model':60,
        'frozen_plan_file_sha256':file_hash(args.output/'frozen_plan.json'),
        'completed_at_utc':datetime.now(timezone.utc).isoformat(),'final_test_executed':False})
    print('COMPLETE: validation-only policies frozen; final test NOT executed',flush=True)


if __name__=='__main__':main()
