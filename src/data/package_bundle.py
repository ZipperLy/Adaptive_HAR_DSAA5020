"""Package AdaptiveHAR v1_official datasets, self-contained data_api, smoke_test, MANIFEST, and docs into a zip bundle."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLE_NAME = "AdaptiveHAR_Data_Bundle_v1_official"

SMOKE_TEST_SOURCE = '''"""Self-contained smoke test for the AdaptiveHAR Data Bundle (v1_official)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

BUNDLE_ROOT = Path(__file__).resolve().parent
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

from src.data.data_api import (  # noqa: E402
    REQUIRED_NPZ_KEYS,
    apply_corruption,
    compute_quality_stats,
    extract_basic_features,
    load_meta,
    load_split,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(verify_sha256: bool) -> Dict[str, object]:
    manifest_path = BUNDLE_ROOT / "MANIFEST.json"
    assert manifest_path.exists(), f"Missing MANIFEST.json at {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for entry in manifest["files"]:
        rel_path = entry["path"]
        f_path = BUNDLE_ROOT / rel_path
        assert f_path.exists(), f"Manifest file missing: {rel_path}"
        actual_size = f_path.stat().st_size
        assert actual_size == entry["size_bytes"], (
            f"Size mismatch for {rel_path}: expected {entry['size_bytes']}, got {actual_size}"
        )
        if verify_sha256:
            actual_hash = sha256_file(f_path)
            assert actual_hash == entry["sha256"], (
                f"SHA-256 mismatch for {rel_path}: expected {entry['sha256']}, got {actual_hash}"
            )
    return manifest


def verify_npz_contract(npz_path: Path, expected_t: int) -> Dict[str, np.ndarray]:
    with np.load(npz_path) as data:
        for k in REQUIRED_NPZ_KEYS:
            assert k in data.files, f"Missing key \'{k}\' in {npz_path}"
        arrs = {k: data[k] for k in REQUIRED_NPZ_KEYS}

    X, X_raw, y, sid, m = (
        arrs["X"],
        arrs["X_raw"],
        arrs["y"],
        arrs["subject_id"],
        arrs["missing_mask"],
    )
    n = X.shape[0]
    assert n > 0, f"Empty dataset: {npz_path}"
    assert X.shape == (n, 18, expected_t), f"Unexpected X shape {X.shape} in {npz_path}"
    assert X_raw.shape == (n, 18, expected_t), f"Unexpected X_raw shape {X_raw.shape} in {npz_path}"
    assert m.shape == (n, 18, expected_t), f"Unexpected missing_mask shape {m.shape} in {npz_path}"
    assert y.shape == (n,) and sid.shape == (n,)
    assert X.dtype == np.float32 and X_raw.dtype == np.float32
    assert y.dtype == np.int64 and sid.dtype == np.int64 and m.dtype == bool
    assert np.all(np.isfinite(X)) and np.all(np.isfinite(X_raw))
    assert int(y.min()) >= 0 and int(y.max()) <= 11
    return arrs


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for AdaptiveHAR Data Bundle.")
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify full SHA-256 checksums for every file in MANIFEST.json.",
    )
    args = parser.parse_args()

    manifest = verify_manifest(verify_sha256=args.verify_sha256)
    print(
        f"[1/4] Manifest verified ({len(manifest[\'files\'])} files, "
        f"sha256_checked={args.verify_sha256})."
    )

    data_dir = BUNDLE_ROOT / "data" / "processed" / "v1_official"
    meta = load_meta(data_dir / "meta.json")
    expected_t = int(meta["window_size"])

    tr_base = verify_npz_contract(data_dir / "train_baseline_6subj.npz", expected_t)
    tr_phys = verify_npz_contract(data_dir / "train_physics_30subj.npz", expected_t)
    tr_diff = verify_npz_contract(data_dir / "train_diffusion_aug.npz", expected_t)
    va_clean = verify_npz_contract(data_dir / "val_clean.npz", expected_t)
    te_clean = verify_npz_contract(data_dir / "test_clean.npz", expected_t)

    tr_sids = set(int(s) for s in np.unique(tr_base["subject_id"]))
    ph_sids = set(int(s) for s in np.unique(tr_phys["subject_id"]))
    df_sids = set(int(s) for s in np.unique(tr_diff["subject_id"]))
    va_sids = set(int(s) for s in np.unique(va_clean["subject_id"]))
    te_sids = set(int(s) for s in np.unique(te_clean["subject_id"]))

    assert len(tr_sids) == 6 and len(va_sids) == 1 and len(te_sids) == 2
    assert len(ph_sids) == 30 and len(df_sids) == 30
    assert tr_sids.isdisjoint(va_sids) and tr_sids.isdisjoint(te_sids) and va_sids.isdisjoint(te_sids)
    assert ph_sids.isdisjoint(va_sids) and ph_sids.isdisjoint(te_sids)
    assert df_sids.isdisjoint(va_sids) and df_sids.isdisjoint(te_sids)
    assert set(np.unique(tr_base["y"]).tolist()) == set(range(12))
    assert set(np.unique(va_clean["y"]).tolist()) == set(range(12))
    assert set(np.unique(te_clean["y"]).tolist()) == set(range(12))

    for split_name, clean_arrs in [("val", va_clean), ("test", te_clean)]:
        clean_rate = float(clean_arrs["missing_mask"].mean())
        for corr in ("gaussian_noise", "missing_burst", "sensor_failure"):
            rates = [clean_rate]
            for lvl in ("mild", "mid", "severe"):
                arrs = verify_npz_contract(data_dir / f"{split_name}_{corr}_{lvl}.npz", expected_t)
                rates.append(float(arrs["missing_mask"].mean()))
            if corr in ("missing_burst", "sensor_failure"):
                assert rates[0] < rates[1] < rates[2] < rates[3], f"Non-monotonic mask rates: {rates}"
    print("[2/4] All 23 .npz datasets & anti-leakage split contracts verified.")

    # Exercise data_api.load_split layouts & helpers
    d_nct = load_split("data/processed/v1_official/val_clean.npz", layout="NCT", include_raw=True)
    d_ntc = load_split("data/processed/v1_official/val_clean.npz", layout="NTC")
    d_flat = load_split("data/processed/v1_official/val_clean.npz", flatten=True)
    assert d_nct["X"].shape[1:] == (18, expected_t) and "X_raw" in d_nct
    assert d_ntc["X"].shape[1:] == (expected_t, 18)
    assert d_flat["X"].shape[1:] == (18 * expected_t,)

    try:
        import torch

        d_torch = load_split("data/processed/v1_official/val_clean.npz", as_torch=True)
        assert isinstance(d_torch["X"], torch.Tensor)
    except ImportError:
        pass

    feats = extract_basic_features(d_nct["X"][:16])
    qstats = compute_quality_stats(d_nct["X"][:16], d_nct["missing_mask"][:16])
    assert feats.shape == (16, 90)
    assert qstats["missing_rate"].shape == (16,)
    print("[3/4] data_api.load_split, extract_basic_features, and compute_quality_stats verified.")

    # Exercise stateless apply_corruption
    x_sub = d_nct["X"][:32].copy()
    m_sub = d_nct["missing_mask"][:32].copy()
    x_ref, m_ref = x_sub.copy(), m_sub.copy()

    xg1, mg1 = apply_corruption(x_sub, m_sub, mode="gaussian_noise", level="mid", seed=7)
    xb1, mb1 = apply_corruption(x_sub, m_sub, mode="missing_burst", level="mid", seed=7)
    xs1, ms1 = apply_corruption(x_sub, m_sub, mode="sensor_failure", level="severe", seed=7, failure_mode="flatline")
    xs2, ms2 = apply_corruption(x_sub, m_sub, mode="sensor_failure", level="severe", seed=7, failure_mode="flatline")

    assert np.array_equal(x_sub, x_ref) and np.array_equal(m_sub, m_ref), "Inputs were mutated!"
    assert np.allclose(xs1, xs2) and np.array_equal(ms1, ms2), "Corruptions are not deterministic!"
    assert float(np.sqrt(np.mean((xg1 - x_sub) ** 2))) > 0.1
    assert mb1.mean() > m_sub.mean() and ms1.mean() > mb1.mean()
    print("[4/4] data_api.apply_corruption statelessness & determinism verified.")
    print("SMOKE TEST PASSED: AdaptiveHAR Data Bundle is ready for use!")


if __name__ == "__main__":
    main()
'''


def _assert_adaptivehar_env() -> None:
    if "adaptivehar" not in sys.executable.lower():
        raise RuntimeError(
            f"Expected execution inside 'adaptivehar' conda environment, got '{sys.executable}'."
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_npz_names() -> List[str]:
    names = [
        "train_baseline_6subj.npz",
        "train_physics_30subj.npz",
        "train_diffusion_aug.npz",
        "val_clean.npz",
        "test_clean.npz",
    ]
    for split in ("val", "test"):
        for corr in ("gaussian_noise", "missing_burst", "sensor_failure"):
            for lvl in ("mild", "mid", "severe"):
                names.append(f"{split}_{corr}_{lvl}.npz")
    return names


def main() -> None:
    _assert_adaptivehar_env()

    exports_dir = PROJECT_ROOT / "exports"
    staging_dir = exports_dir / BUNDLE_NAME
    zip_path = exports_dir / f"{BUNDLE_NAME}.zip"

    src_docs = PROJECT_ROOT / "DATA_USAGE.md"
    src_init = PROJECT_ROOT / "src" / "__init__.py"
    src_data_init = PROJECT_ROOT / "src" / "data" / "__init__.py"
    src_data_api = PROJECT_ROOT / "src" / "data" / "data_api.py"
    processed_dir = PROJECT_ROOT / "data" / "processed" / "v1_official"

    required_sources = [src_docs, src_init, src_data_init, src_data_api, processed_dir / "meta.json"]
    for npz_name in _expected_npz_names():
        required_sources.append(processed_dir / npz_name)

    missing = [str(p) for p in required_sources if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files for bundle:\n  " + "\n  ".join(missing))

    # Clean previous staging dir & zip to guarantee exact structure with zero stray files
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    if zip_path.exists():
        zip_path.unlink()

    (staging_dir / "src" / "data").mkdir(parents=True, exist_ok=True)
    (staging_dir / "data" / "processed" / "v1_official").mkdir(parents=True, exist_ok=True)

    # Copy documentation and self-contained API
    shutil.copy2(src_docs, staging_dir / "DATA_USAGE.md")
    shutil.copy2(src_init, staging_dir / "src" / "__init__.py")
    shutil.copy2(src_data_init, staging_dir / "src" / "data" / "__init__.py")
    shutil.copy2(src_data_api, staging_dir / "src" / "data" / "data_api.py")

    # Write smoke_test.py
    (staging_dir / "smoke_test.py").write_text(SMOKE_TEST_SOURCE, encoding="utf-8")

    # Copy processed datasets & meta.json
    dest_data_dir = staging_dir / "data" / "processed" / "v1_official"
    shutil.copy2(processed_dir / "meta.json", dest_data_dir / "meta.json")
    dataset_summaries: Dict[str, Any] = {}
    for npz_name in _expected_npz_names():
        src_npz = processed_dir / npz_name
        dst_npz = dest_data_dir / npz_name
        shutil.copy2(src_npz, dst_npz)
        with np.load(dst_npz) as d:
            dataset_summaries[npz_name] = {
                "n_windows": int(d["y"].shape[0]),
                "shape": [int(x) for x in d["X"].shape],
                "num_subjects": int(len(np.unique(d["subject_id"]))),
                "missing_rate": round(float(d["missing_mask"].mean()), 6),
            }

    # Build MANIFEST.json covering every file currently in staging_dir
    file_entries: List[Dict[str, Any]] = []
    total_bytes = 0
    for p in sorted(staging_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(staging_dir).as_posix()
        size = p.stat().st_size
        total_bytes += size
        file_entries.append(
            {
                "path": rel,
                "size_bytes": int(size),
                "sha256": _sha256_file(p),
            }
        )

    meta = json.loads((dest_data_dir / "meta.json").read_text(encoding="utf-8"))
    manifest = {
        "bundle_name": BUNDLE_NAME,
        "version": meta["version"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "acc_scale": meta["acc_scale"],
        "sampling_hz": int(meta["target_fs_hz"]),
        "window_size": int(meta["window_size"]),
        "window_stride": int(meta["window_stride"]),
        "split": meta["split"],
        "total_files_excluding_manifest": len(file_entries),
        "total_bytes_excluding_manifest": int(total_bytes),
        "datasets": dataset_summaries,
        "files": file_entries,
    }
    manifest_path = staging_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Compress staging_dir into exports/AdaptiveHAR_Data_Bundle_v1_official.zip
    print(f"Creating ZIP64 archive at {zip_path} ...")
    with zipfile.ZipFile(
        zip_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as zf:
        for p in sorted(staging_dir.rglob("*")):
            if p.is_file():
                arcname = (Path(BUNDLE_NAME) / p.relative_to(staging_dir)).as_posix()
                zf.write(p, arcname=arcname)

    zip_size = zip_path.stat().st_size
    uncompressed_total = total_bytes + manifest_path.stat().st_size
    print(
        f"Created {zip_path} | files={len(file_entries) + 1} | "
        f"uncompressed={uncompressed_total / (1024**2):.2f} MB | "
        f"zip={zip_size / (1024**2):.2f} MB"
    )


if __name__ == "__main__":
    main()
