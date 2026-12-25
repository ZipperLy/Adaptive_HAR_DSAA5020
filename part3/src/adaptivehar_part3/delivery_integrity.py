"""Delivery-only relocation. Scientific specifications and their digests are immutable."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def relocated_path(base,entry):
    """Resolve by content hash only when the portable launcher activates a map.

    Historical path strings remain part of scientific identities, but are not
    interpreted as filesystem locations in portable mode. checked_file still
    verifies the actual bytes after this function returns.
    """
    config=os.environ.get('ADAPTIVEHAR_PATH_MAP')
    if not config:return Path(base)/entry['path']
    mapping=json.loads(Path(config).read_text(encoding='utf-8'))
    location=mapping['files'].get(entry['sha256'])
    if location is None:raise FileNotFoundError('Unregistered artifact SHA256; run portable.py configure: '+entry['sha256'])
    return Path(config).resolve().parent/Path(location)

def calibration_hashes_match(directory,expected):
    """Check every delivered frozen artifact; never certify omitted cache bytes.

    Only the exact 99 cache entries declared in the delivery omission manifest
    may be absent. Expected hashes for these entries must still match the
    historical measurement manifest. Policies, search records, selection
    summaries and the frozen plan itself cannot be omitted or changed.
    """
    normalize=lambda d:{k.replace('\\','/'):v for k,v in d.items()}
    expected=normalize(expected)
    omitted=normalize(json.loads((ROOT/'provenance/OMITTED_VALIDATION_CACHE.json').read_text()))
    if any(not any(p.endswith('_cache') for p in Path(k).parts) or expected.get(k)!=v for k,v in omitted.items()):return False
    files={p.relative_to(directory).as_posix():p for p in Path(directory).rglob('*') if p.is_file()}
    if set(files)!=set(expected)-set(omitted):return False
    return all(sha256(p)==expected[k] for k,p in files.items())
