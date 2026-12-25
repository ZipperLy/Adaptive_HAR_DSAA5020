"""Portable delivery CLI: configure artifacts, verify, or invoke original workflows.

    No model is loaded by configure/check. Reproduction commands create NEW runs.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path,PureWindowsPath
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from adaptivehar_part3.delivery_integrity import sha256,calibration_hashes_match
from adaptivehar_part3.data_io import digest

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write_new(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False)

def register(files,p,expected):
    p=Path(p).resolve()
    if not p.is_file() or sha256(p)!=expected:raise ValueError('Missing or different artifact: '+str(p))
    files[expected]=str(p)

def configure(args):
    """Original NCT data are adapted once; existing accepted NTC copies can be reused."""
    from adaptivehar_part3.team_data import TeamV1Adapter,export_bundle
    from adaptivehar_part3.repository_support import prepare_repository_records
    prepare_repository_records()
    plan=read(ROOT/'configs/final_test_authorized.json');files={}
    part1=args.part1.resolve()
    if not (part1/'meta.json').is_file():part1=part1/'data/processed/v1_official'
    adapter=TeamV1Adapter(part1,ROOT/'provenance/team_data_acceptance/team_v1_inventory.json')
    for split in ('validation','test'):
        for spec in plan['data'][split]:
            name=PureWindowsPath(spec['file']['path']).name
            source=part1/name
            register(files,source,spec['team_source_file']['sha256'])
            if args.prepared_data:
                target=args.prepared_data.resolve()/name
            else:
                target=args.derived_dir.resolve()/name
                if not target.exists():export_bundle(adapter.load(name).bundle,target)
            register(files,target,spec['file']['sha256'])
    models=read(ROOT/'provenance/part2_model_inventory.json')['models']
    wanted={m['checkpoint']['sha256'] for m in models}
    found={}
    for p in sorted(args.part2.resolve().rglob('*.keras')):
        value=sha256(p)
        if value in wanted:found[value]=p
    required={m['checkpoint']['sha256'] for m in plan['models']}
    if required-set(found):raise FileNotFoundError('Nine main p000 checkpoints are required; see EXTERNAL_ARTIFACTS.json')
    for key,p in found.items():register(files,p,key)
    for m in plan['models']:
        p=ROOT/'outputs/s101_calibration_v2'/m['id']/'frozen_policy.json'
        register(files,p,m['frozen_policy']['sha256'])
    write_new(args.paths,{'schema_version':1,'part1_data':str(part1),'part2_root':str(args.part2.resolve()),'files':files,
        'note':'Machine-local locators only. No scientific JSON, selected parameter or result has changed.'})
    print('Configured',len(files),'content-verified artifacts:',args.paths)

def snapshot():
    files={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted([*ROOT.joinpath('src').rglob('*.py'),*ROOT.joinpath('scripts').glob('*.py')])}
    upstream=ROOT/'vendor/efficienthar-lite'
    return {'part3_source_files_sha256':files,'part3_source_tree_sha256':digest(files),
        'repositories':{'upstream':{'kind':'vendored_unmodified','commit':read(ROOT/'provenance/upstream.json')['commit'],
            'source_files_sha256':{p.relative_to(upstream).as_posix():sha256(p) for p in sorted(upstream.rglob('*')) if p.is_file()}},
            'team':{'kind':'external_data_and_model_handoffs','git_checkout_required':False}},
        'delivery_note':'Portability-only patch; omitted offline cache bytes are NOT certified. All delivered frozen files are checked.',
        'delivery_omissions_sha256':sha256(ROOT/'provenance/OMITTED_VALIDATION_CACHE.json')}

def activate(path):
    if not path.is_file():raise FileNotFoundError('Run portable.py configure first; no historical absolute path fallback is allowed.')
    from adaptivehar_part3.repository_support import prepare_repository_records
    prepare_repository_records()
    os.environ['ADAPTIVEHAR_PATH_MAP']=str(path.resolve())
    os.environ['PART3_PART1_DATA']=read(path)['part1_data']

def check(path):
    activate(path)
    from adaptivehar_part3.data_io import checked_file
    plan=read(ROOT/'configs/final_test_authorized.json')
    expected=read(ROOT/'configs/final_measurement.json')['calibration_files']
    if not calibration_hashes_match(ROOT/'outputs/s101_calibration_v2',expected):raise ValueError('Frozen delivery changed')
    for m in plan['models']:
        checked_file(ROOT,m['checkpoint']);checked_file(ROOT,m['frozen_policy'])
    for split in ('validation','test'):
        for b in plan['data'][split]:checked_file(ROOT,b['file'])
    print('All nine model bytes, 20 data bytes and frozen delivery verified. NO model inference performed.')

def invoke(name,arguments):
    spec=importlib.util.spec_from_file_location('delivery_'+name,ROOT/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if hasattr(module,'code_snapshot'):module.code_snapshot=snapshot
    sys.argv=[str(ROOT/'scripts'/f'{name}.py'),*arguments]
    module.main()

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('configure');c.add_argument('--part1',type=Path,required=True);c.add_argument('--part2',type=Path,required=True)
    c.add_argument('--prepared-data',type=Path);c.add_argument('--derived-dir',type=Path,default=ROOT/'artifacts/part1_ntc')
    c.add_argument('--paths',type=Path,default=ROOT/'.local_paths.json')
    for name in ('check','calibrate','final','handoff-tests'):
        s=sub.add_parser(name);s.add_argument('--paths',type=Path,default=ROOT/'.local_paths.json')
        if name in ('calibrate','final'):s.add_argument('--output',type=Path,required=True)
    s=sub.add_parser('summarize');s.add_argument('--run',type=Path,default=ROOT/'outputs/final_main_v1');s.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='configure':configure(a)
    elif a.command=='check':check(a.paths)
    elif a.command=='summarize':
        sys.path.insert(0,str(ROOT/'scripts'));from summarize_final import summarize
        summarize(a.run,a.output)
    elif a.command=='handoff-tests':
        activate(a.paths);sys.exit(subprocess.call([sys.executable,'-m','pytest',str(ROOT/'handoff_tests'),'-q'],cwd=ROOT))
    else:
        activate(a.paths)
        invoke('calibrate_s101' if a.command=='calibrate' else 'final_main',['--output',str(a.output)])

if __name__=='__main__':main()
