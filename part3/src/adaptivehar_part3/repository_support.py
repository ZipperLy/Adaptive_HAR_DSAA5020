"""Lossless Git storage and explicitly scoped checks for the compact repository view."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def prepare_repository_records():
    manifest=ROOT/'provenance/REPOSITORY_IMPORT.json'
    if not manifest.is_file():return
    entries=json.loads(manifest.read_text(encoding='utf-8'))['original_file_records']
    for name,entry in entries.items():
        if entry['kind']!='lossless_gzip':continue
        target=ROOT/name
        if target.exists():
            if sha(target)!=entry['original_sha256']:raise ValueError('Existing search record differs; refusing overwrite: '+name)
            continue
        source=ROOT/entry['stored']
        if sha(source)!=entry['stored_sha256']:raise ValueError('Compressed search record changed: '+name)
        with gzip.open(source,'rb') as f:content=f.read()
        if hashlib.sha256(content).hexdigest()!=entry['original_sha256']:raise ValueError('Expanded search hash mismatch: '+name)
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:f.write(content)

def verify_result_delivery(run,complete):
    run=Path(run)
    original=ROOT/'outputs/final_main_v1'
    omissions=ROOT/'provenance/REPOSITORY_OMITTED_FINAL_RECORDS.json'
    excluded=json.loads(omissions.read_text(encoding='utf-8')) if run.resolve()==original.resolve() and omissions.exists() else {}
    expected={k.replace('\\','/'):v for k,v in complete['artifact_hashes'].items()}
    if any(expected.get(k)!=v for k,v in excluded.items()):raise ValueError('Repository omission declaration differs from original COMPLETE')
    absent=[]
    for name,value in expected.items():
        p=run/name
        if not p.is_file():
            if name in excluded:absent.append(name);continue
            raise FileNotFoundError('Required retained result missing: '+name)
        if sha(p)!=value:raise ValueError('Result hash mismatch: '+name)
    if absent:print(f'Repository view: {len(absent)} raw-result artifacts remain in the original final ZIP; their absent bytes are not certified. All retained result hashes passed.',flush=True)
