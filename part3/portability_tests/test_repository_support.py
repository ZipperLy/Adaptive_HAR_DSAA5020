import gzip,hashlib,json
import pytest
import adaptivehar_part3.repository_support as support

def setup_search(tmp_path,monkeypatch):
    (tmp_path/'provenance').mkdir();p=tmp_path/'records/search.json.gz';p.parent.mkdir()
    content=b'{"original":"search evidence"}'
    p.write_bytes(gzip.compress(content,mtime=0))
    entry={'kind':'lossless_gzip','stored':'records/search.json.gz','original_sha256':hashlib.sha256(content).hexdigest(),'stored_sha256':support.sha(p)}
    (tmp_path/'provenance/REPOSITORY_IMPORT.json').write_text(json.dumps({'original_file_records':{'outputs/model/search.json':entry}}))
    monkeypatch.setattr(support,'ROOT',tmp_path)
    return tmp_path/'outputs/model/search.json',content

def test_restore_is_exact_and_existing_record_is_not_rewritten(tmp_path,monkeypatch):
    target,content=setup_search(tmp_path,monkeypatch)
    support.prepare_repository_records();assert target.read_bytes()==content
    before=target.stat().st_mtime_ns;support.prepare_repository_records();assert target.stat().st_mtime_ns==before

def test_restore_refuses_to_overwrite_changed_evidence(tmp_path,monkeypatch):
    target,content=setup_search(tmp_path,monkeypatch)
    target.parent.mkdir(parents=True);target.write_bytes(b'changed')
    with pytest.raises(ValueError,match='refusing overwrite'):support.prepare_repository_records()

def test_missing_raw_results_only_allowed_for_declared_repository_view(tmp_path,monkeypatch):
    monkeypatch.setattr(support,'ROOT',tmp_path)
    run=tmp_path/'outputs/final_main_v1';run.mkdir(parents=True);(tmp_path/'provenance').mkdir()
    (run/'metrics.json').write_bytes(b'[]')
    done={'artifact_hashes':{'metrics.json':support.sha(run/'metrics.json'),'model/raw.csv':'a'*64}}
    (tmp_path/'provenance/REPOSITORY_OMITTED_FINAL_RECORDS.json').write_text(json.dumps({'model/raw.csv':'a'*64}))
    support.verify_result_delivery(run,done)
    other=tmp_path/'new_run';other.mkdir();(other/'metrics.json').write_bytes(b'[]')
    with pytest.raises(FileNotFoundError):support.verify_result_delivery(other,done)
    (run/'metrics.json').write_bytes(b'changed')
    with pytest.raises(ValueError):support.verify_result_delivery(run,done)

def test_required_summary_cannot_disappear(tmp_path,monkeypatch):
    monkeypatch.setattr(support,'ROOT',tmp_path)
    run=tmp_path/'outputs/final_main_v1';run.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):support.verify_result_delivery(run,{'artifact_hashes':{'metrics.json':'a'*64}})
