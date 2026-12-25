"""Read-only team v1 adapter. Packaged corruption masks are audit-only."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import numpy as np

from .data_io import DataBundle, digest, read_json, validate_schema
from .quality import QualityExtractor


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""): h.update(block)
    return h.hexdigest()


@dataclass
class TeamView:
    bundle: DataBundle
    audit_missing_mask: np.ndarray
    input_space: str
    source_file: Path

    def with_online_mask(self, valid_mask, provenance):
        """Explicit external telemetry only; never auto-promote packaged truth.

        Caller must supply real availability evidence; a string declaration
        alone is not scientific proof. No file-name/condition/label is routed.
        """
        if provenance.get("origin") != "deployment_telemetry" or not provenance.get("availability_evidence"):
            raise ValueError("Require deployment telemetry availability evidence")
        if provenance.get("source_file_sha256") != self.bundle.spec["file"]["sha256"]:
            raise ValueError("Online telemetry must be aligned to this exact delivery")
        mask = np.asarray(valid_mask)
        if mask.dtype != np.bool_ or mask.shape != self.bundle.arrays["X"].shape:
            raise ValueError("External online valid mask must be bool NTC matching input")
        arrays = dict(self.bundle.arrays)
        mask = mask.copy(); mask.setflags(write=False)
        arrays.update(X_observed=arrays["X"], valid_mask=mask)
        spec = {**self.bundle.spec, "quality_observation":"processed_with_original_mask",
                "online_mask_provenance":provenance,
                "quality_units":"team_training_standardized_signal"}
        return DataBundle(spec, arrays, self.bundle.schema)

    def observable_signal_quality(self, index, extractor: QualityExtractor):
        """Post-fill signal proxies, with unobservable missingness explicitly null.

        This diagnostic is not a complete QualityFeatures object for routing;
        default bundle has no quality inputs and conservatively falls back.
        """
        q = extractor.extract(self.bundle.arrays["X"][index])
        return {"units":"team_training_standardized_signal", "mask_available":False,
                "missing_ratio":None, "suspected_failure":None,
                "fluctuation_rms":q.fluctuation_rms, "noise_proxy_rms":q.noise_proxy_rms,
                "group_proxies":{k:{"fluctuation_rms":v.fluctuation_rms,"noise_proxy_rms":v.noise_proxy_rms}
                                 for k,v in q.groups.items()},
                "scope":"post_imputation_signal_only_not_original_missingness"}


class TeamV1Adapter:
    def __init__(self, directory, verified_inventory):
        self.directory = Path(directory)
        self.inventory = read_json(verified_inventory) if isinstance(verified_inventory,(str,Path)) else verified_inventory
        self.meta = read_json(self.directory/"meta.json")
        if file_sha256(self.directory/"meta.json") != self.inventory["meta_sha256"]:
            raise ValueError("Team metadata changed since data acceptance")
        self.schema = {"input_shape":[int(self.meta["window_size"]),int(self.meta["num_channels"])],
                       "channels":self.meta["channel_names"],
                       "classes":[self.meta["label_names"][str(i)] for i in range(12)]}
        validate_schema(self.schema)
        if self.schema["input_shape"] != [128,18]: raise ValueError("Expected team v1 128x18")
        self.input_space = "team_v1_standardized:"+digest(self.meta["scaler"])

    @property
    def normalization(self):
        return {"mode":"identity","input_space":self.input_space}

    def load(self, name):
        if Path(name).name != name or name not in self.inventory["files"]:
            raise ValueError("Only accepted team v1 case names are permitted")
        entry = self.inventory["files"][name]
        path = self.directory/name
        if file_sha256(path) != entry["sha256"]: raise ValueError("Team NPZ changed since acceptance")
        with np.load(path,allow_pickle=False) as z:
            x,y,sid,mask = z["X"],z["y"],z["subject_id"],z["missing_mask"]
        if x.shape != (entry["samples"],18,128) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Team signal shape/dtype/finite mismatch")
        if y.dtype != np.int64 or sid.dtype != np.int64 or y.shape != (len(x),) or sid.shape != y.shape:
            raise ValueError("Team label/subject schema mismatch")
        if mask.dtype != np.bool_ or mask.shape != x.shape or (y<0).any() or (y>=12).any():
            raise ValueError("Team mask/label schema mismatch")
        x=np.transpose(x,(0,2,1)); mask=np.transpose(mask,(0,2,1))
        split=entry["split"]
        # Pairing is authorized by acceptance of y/sid order and untouched
        # coordinates against the canonical clean case, never by filenames alone.
        anchor=entry["source_anchor_sha256"]
        if not entry["pairing_verified"]: raise ValueError("Case pairing not accepted")
        source=np.array([f"team-v1:{split}:{anchor}:row:{i}" for i in range(len(x))])
        subject=sid.astype(str)
        session=np.array([f"subject_scope_proxy:{s}:Protocol" for s in subject])
        arrays={"X":x,"y":y,"subject_id":subject,"session_id":session,
                "source_sample_id":source,"sample_id":np.array([f"{s}:case:{name}" for s in source])}
        for a in [*arrays.values(),mask]:a.setflags(write=False)
        spec={"id":entry["condition_id"],"split":split,"purpose":"research_data",
              "file":{"path":str(path.resolve()),"sha256":entry["sha256"]},
              "schema_sha256":digest(self.schema),"condition":entry["condition"],"severity":entry["severity"],
              "corruption_instance":entry["sha256"],"input_space":self.input_space,
              "quality_observation":"unavailable","mask_policy":"packaged_mask_audit_only",
              "source_identity_kind":"canonical_clean_file_sha256_and_verified_row_index",
              "session_id_kind":"conservative_subject_group_proxy_not_original_session"}
        return TeamView(DataBundle(spec,arrays,self.schema),mask,self.input_space,path)


def export_bundle(bundle, destination):
    """Optional new standard-NPZ copy; original team files are never written.

    Returns a spec directly accepted by the existing Part 3 load_npz API.
    Without externally evidenced telemetry, no packaged mask is exported.
    """
    target=Path(destination)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("xb") as f:np.savez(f,**bundle.arrays)
    return {**bundle.spec,"team_source_file":bundle.spec["file"],
            "file":{"path":str(target.resolve()),"sha256":file_sha256(target)}}
