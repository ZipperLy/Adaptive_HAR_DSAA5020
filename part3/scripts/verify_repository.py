"""Standard-library-only verification of tracked evidence, with explicit omissions."""
from pathlib import Path
from copy import deepcopy
import gzip,hashlib,importlib.util,json

ROOT=Path(__file__).resolve().parents[1]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    manifest=read(ROOT/'provenance/TRACKED_FILE_SHA256.json')
    for name,value in manifest.items():
        if not (ROOT/name).is_file() or sha(ROOT/name)!=value:raise ValueError('Tracked Part 3 file changed: '+name)
    imported=read(ROOT/'provenance/REPOSITORY_IMPORT.json')['original_file_records']
    for name,item in imported.items():
        if item['kind']!='lossless_gzip':continue
        stored=ROOT/item['stored'];assert sha(stored)==item['stored_sha256']
        with gzip.open(stored,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==item['original_sha256']
    cal=ROOT/'outputs/s101_calibration_v2';plan=read(cal/'frozen_plan.json')
    assert sha(cal/'frozen_plan.json')==read(cal/'COMPLETE.json')['frozen_plan_file_sha256']
    expected=deepcopy(plan);expected['final_test_authorized']=True
    assert read(ROOT/'configs/final_test_authorized.json')==expected
    for model in plan['models']:assert sha(cal/model['id']/'frozen_policy.json')==model['frozen_policy']['sha256']
    spec=importlib.util.spec_from_file_location('repository_support',ROOT/'src/adaptivehar_part3/repository_support.py')
    support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support)
    run=ROOT/'outputs/final_main_v1';support.verify_result_delivery(run,read(run/'COMPLETE.json'))
    analysis=ROOT/'outputs/final_main_v1_analysis'
    for name,value in read(analysis/'COMPLETE.json')['artifacts'].items():assert sha(analysis/name)==value
    print(f'PASS: {len(manifest)} tracked Part 3 file hashes; 9 lossless search records; original frozen policies, authorization and retained final results unchanged.')
    print('Excluded raw routes/timings and offline caches are declared, not certified as present. No model inference or policy search performed.')

if __name__=='__main__':main()
