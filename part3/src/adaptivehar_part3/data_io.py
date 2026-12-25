"""Versioned NPZ contract, source identities and preprocessing (no imputation)."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def checked_file(base, entry):
    from .delivery_integrity import relocated_path
    path = relocated_path(base, entry)
    if not path.is_file():
        raise FileNotFoundError(f"Required delivery missing: {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != entry["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path}")
    return path


def validate_schema(schema):
    if len(schema["input_shape"]) != 2 or any(type(d) is not int or d <= 0 for d in schema["input_shape"]):
        raise ValueError("Fixed positive T,C required")
    for key in ("channels", "classes"):
        values = schema[key]
        if not values or any(not isinstance(v, str) or not v for v in values) or len(set(values)) != len(values):
            raise ValueError(f"Unique named {key} required")
    if len(schema["channels"]) != schema["input_shape"][1] or len(schema["classes"]) < 2:
        raise ValueError("Schema dimensions disagree")


@dataclass
class DataBundle:
    spec: dict
    arrays: dict
    schema: dict

    @property
    def n(self): return len(self.arrays["y"])
    @property
    def source_ids(self): return set(map(str, self.arrays["source_sample_id"]))
    @property
    def groups(self):
        return set(zip(map(str, self.arrays["subject_id"]), map(str, self.arrays["session_id"])))
    @property
    def fingerprint(self): return digest({"spec": self.spec, "schema": self.schema})


def load_npz(base, spec, schema, expected_split):
    validate_schema(schema)
    if spec["split"] != expected_split or expected_split not in ("validation", "test"):
        raise ValueError("Split mismatch; calibration accepts validation only")
    if spec["schema_sha256"] != digest(schema):
        raise ValueError("Data channel/class schema mismatch")
    if spec["purpose"] not in ("research_data", "synthetic_fixture"):
        raise ValueError("Unknown data purpose")
    if spec["quality_observation"] not in ("raw_observed", "processed_with_original_mask", "unavailable"):
        raise ValueError("Declare observable-quality provenance")
    with np.load(checked_file(base, spec["file"]), allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    required = {"X", "y", "sample_id", "source_sample_id", "subject_id", "session_id"}
    if not required <= arrays.keys():
        raise ValueError(f"Missing NPZ keys: {required - arrays.keys()}")
    y, x = arrays["y"], arrays["X"]
    if y.ndim != 1 or not len(y) or y.dtype.kind not in "iu" or (y < 0).any() or (y >= len(schema["classes"])).any():
        raise ValueError("Nonempty integer labels [0,K) required")
    if x.shape != (len(y), *schema["input_shape"]) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("Finite floating [N,T,C] model inputs required; preprocessing belongs to Part 1")
    for key in required - {"X", "y"}:
        a = arrays[key]
        if a.shape != (len(y),) or a.dtype.kind not in "US" or any(not str(v) for v in a):
            raise ValueError(f"{key} must be nonempty Unicode/byte identifiers [N]")
    for key in ("sample_id", "source_sample_id"):
        if len(set(map(str, arrays[key]))) != len(y):
            raise ValueError(f"Duplicate {key} in one condition")
    obs = arrays.get("X_observed")
    mask = arrays.get("valid_mask")
    if obs is not None and (obs.shape != x.shape or obs.dtype.kind != "f"):
        raise ValueError("X_observed must be floating [N,T,C]")
    if mask is not None and (mask.shape != x.shape or mask.dtype != np.bool_):
        raise ValueError("valid_mask must be bool [N,T,C]")
    provenance = spec["quality_observation"]
    if provenance != "unavailable" and obs is None:
        raise ValueError("Declared observable quality requires X_observed")
    if provenance == "processed_with_original_mask" and mask is None:
        raise ValueError("Repaired observations require original online mask")
    if provenance == "unavailable" and (obs is not None or mask is not None):
        raise ValueError("Unavailable quality must not silently supply unverified observations")
    for a in arrays.values(): a.setflags(write=False)
    return DataBundle(dict(spec), arrays, schema)


def check_disjoint(validation, testing):
    sources = set().union(*(b.source_ids for b in validation))
    groups = set().union(*(b.groups for b in validation))
    for bundle in testing:
        if sources & bundle.source_ids or groups & bundle.groups:
            raise ValueError("Validation/test source or subject/session leakage")


def check_conditions(bundles):
    """All corruption conditions refer to identical source windows and labels."""
    if len({b.spec["id"] for b in bundles}) != len(bundles):
        raise ValueError("Duplicate condition id")
    reference = None
    for b in bundles:
        identity = {str(s): (int(y), str(sub), str(session)) for s, y, sub, session in
                    zip(b.arrays["source_sample_id"], b.arrays["y"], b.arrays["subject_id"], b.arrays["session_id"])}
        if reference is not None and identity != reference:
            raise ValueError("Conditions must share exact source windows/labels/groups")
        reference = identity


def model_inputs(bundle, normalization, base):
    mode = normalization["mode"]
    if mode == "identity":
        expected = normalization["input_space"]
        if bundle.spec["input_space"] != expected:
            raise ValueError("Identity input-space mismatch")
        x = bundle.arrays["X"].astype(np.float32)
    elif mode == "zscore":
        if normalization.get("fit_split") != "train":
            raise ValueError("Normalization statistics must be declared training-only")
        if bundle.spec["input_space"] != "physical_imputed":
            raise ValueError("zscore needs physical_imputed X; refusing double normalization")
        with np.load(checked_file(base, normalization["statistics"]), allow_pickle=False) as archive:
            mean, std = archive["mean"], archive["std"]
        c = bundle.schema["input_shape"][1]
        if mean.shape not in ((c,), (1, 1, c)) or std.shape != mean.shape:
            raise ValueError("Normalization must contain per-channel mean/std")
        epsilon = normalization["epsilon"]
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any() or not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Invalid training normalization statistics")
        x = ((bundle.arrays["X"] - mean) / (std + epsilon)).astype(np.float32)
    else:
        raise ValueError("Unknown normalization mode")
    if not np.isfinite(x).all(): raise ValueError("Normalization overflow")
    x.setflags(write=False)
    return x
