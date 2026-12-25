import hashlib,json
from copy import deepcopy
from pathlib import Path
import pytest
from adaptivehar_part3.data_io import checked_file,digest
import adaptivehar_part3.delivery_integrity as portable

def make_map(tmp_path,monkeypatch,data=b'content'):
    target=tmp_path/'relocated.bin';target.write_bytes(data)
    key=hashlib.sha256(data).hexdigest();mapping=tmp_path/'paths.json'
    mapping.write_text(json.dumps({'files':{key:'relocated.bin'}}))
    monkeypatch.setenv('ADAPTIVEHAR_PATH_MAP',str(mapping))
    return target,key

def test_locator_is_replaced_but_scientific_identity_is_not(tmp_path,monkeypatch):
    target,key=make_map(tmp_path,monkeypatch)
    entry={'path':'unavailable/original/location','sha256':key};before=deepcopy(entry);identity=digest(entry)
    assert checked_file(tmp_path,entry)==target
    assert entry==before and digest(entry)==identity

def test_no_fallback_to_an_existing_old_location(tmp_path,monkeypatch):
    target,key=make_map(tmp_path,monkeypatch)
    with pytest.raises(FileNotFoundError):checked_file(tmp_path,{'path':str(target),'sha256':'0'*64})

def test_registered_file_still_requires_exact_bytes(tmp_path,monkeypatch):
    target,key=make_map(tmp_path,monkeypatch);target.write_bytes(b'changed')
    with pytest.raises(ValueError,match='SHA256'):checked_file(tmp_path,{'path':'ignored','sha256':key})

def test_unconfigured_generic_fixture_loading_still_works(tmp_path,monkeypatch):
    monkeypatch.delenv('ADAPTIVEHAR_PATH_MAP',raising=False)
    p=tmp_path/'fixture';p.write_bytes(b'ok')
    assert checked_file(tmp_path,{'path':'fixture','sha256':portable.sha256(p)})==p

def test_only_explicitly_listed_cache_may_be_absent(tmp_path,monkeypatch):
    root=tmp_path/'part3';(root/'provenance').mkdir(parents=True);directory=root/'frozen';directory.mkdir()
    p=directory/'policy.json';p.write_text('unchanged')
    omitted={'model_cache/window.npz':'a'*64};expected={'policy.json':portable.sha256(p),**omitted}
    (root/'provenance/OMITTED_VALIDATION_CACHE.json').write_text(json.dumps(omitted))
    monkeypatch.setattr(portable,'ROOT',root)
    assert portable.calibration_hashes_match(directory,expected)
    assert not portable.calibration_hashes_match(directory,{**expected,'model_cache/window.npz':'b'*64})
    assert not portable.calibration_hashes_match(directory,{**expected,'missing_policy.json':'c'*64})
    p.write_text('tampered');assert not portable.calibration_hashes_match(directory,expected)

def test_omission_list_cannot_exempt_a_policy(tmp_path,monkeypatch):
    (tmp_path/'provenance').mkdir();directory=tmp_path/'frozen';directory.mkdir()
    omitted={'frozen_policy.json':'a'*64}
    (tmp_path/'provenance/OMITTED_VALIDATION_CACHE.json').write_text(json.dumps(omitted));monkeypatch.setattr(portable,'ROOT',tmp_path)
    assert not portable.calibration_hashes_match(directory,omitted)
