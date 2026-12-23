# AdaptiveHAR Official Data Bundle (`v1_official`)

Self-contained UCI **PAMAP2** dataset package and Python data API for the **AdaptiveHAR** project.

---

## 1. Quickstart

1. Extract `AdaptiveHAR_Data_Bundle_v1_official.zip` and `cd` into `AdaptiveHAR_Data_Bundle_v1_official/`.
2. Requirements: `numpy` (core data loading & corruptions); `torch` is optional and only required if calling `load_split(..., as_torch=True)` or passing `torch.Tensor` inputs to `apply_corruption`.
3. Verify bundle integrity and test all API endpoints:

```bash
python smoke_test.py
# Optional full SHA-256 verification of all 23 .npz archives (~3.1 GB):
python smoke_test.py --verify-sha256
```

### Bundle Directory Layout

```text
AdaptiveHAR_Data_Bundle_v1_official/
├── DATA_USAGE.md
├── smoke_test.py
├── MANIFEST.json
├── src/
│   ├── __init__.py
│   └── data/
│       ├── __init__.py
│       └── data_api.py
└── data/
    └── processed/
        └── v1_official/
            ├── train_baseline_6subj.npz
            ├── train_physics_30subj.npz
            ├── train_diffusion_aug.npz
            ├── val_clean.npz
            ├── test_clean.npz
            ├── val_<corruption>_<level>.npz   (9 files)
            ├── test_<corruption>_<level>.npz  (9 files)
            └── meta.json
```

---

## 2. Unified `.npz` Schema & Preprocessing Guarantees

Every `.npz` file in `data/processed/v1_official/` exposes the **exact same 5 keys**:

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `X` | `[N, 18, 128]` | `float32` | Channel-wise standardized signal (`StandardScaler` fit **strictly** on the 6 real training subjects). |
| `X_raw` | `[N, 18, 128]` | `float32` | Unnormalized physical units (`16g` accelerometer in $\text{m/s}^2$, gyroscope in $\text{rad/s}$). |
| `y` | `[N]` | `int64` | Deterministic Protocol activity class index `0..11`. |
| `subject_id` | `[N]` | `int64` | Real (`101..109`), Physics Virtual (`201..224`), or Diffusion Synthetic (`301..324`) subject ID. |
| `missing_mask` | `[N, 18, 128]` | `bool` | `True` = missing / corrupted sample (recorded **pre-imputation** on raw data, and updated by burst/failure corruptions). |

### Engineering & Anti-Leakage Guarantees
- **Sampling Rate & Windowing**: Downsampled from `100 Hz` $\rightarrow$ `50 Hz`, segmented strictly within contiguous Protocol activity blocks (never crossing activity boundaries or timestamp gaps $> 0.05\text{ s}$) into `128`-step (`2.56 s`) windows with `64`-step stride (`50%` overlap).
- **Accelerometer Range**: `acc_scale = "16g"` (logged in `meta.json["acc_scale"]`).
- **Pre-Imputation Mask**: Raw `NaN` locations are recorded as `True` in `missing_mask` before downsampling and segment-wise linear interpolation (`ffill`/`bfill` fallback). Zero `NaN` or `Inf` exist in `X` or `X_raw`.
- **Subject-Disjoint 6/1/2 Split (100% 12-Class Coverage)**:
  - **Train (6 real subjects)**: `[103, 104, 105, 106, 107, 109]`
  - **Val (1 real subject)**: `[101]` (covers all 12/12 classes)
  - **Test (2 real subjects)**: `[102, 108]` (covers all 12/12 classes)
  - Validation and Test subjects are **100% real** and were **never** used for scaler fitting, physics augmentation, or diffusion training.

---

## 3. Channel Ordering & Class Mapping

### 18 Channels (Strict IMU-Group Order)

| Slice | IMU Location | Channels (`0..17`) | Sensor & Scale |
|---|---|---|---|
| `0:6` | **Wrist** | `0:3` Acc (`x,y,z`), `3:6` Gyro (`x,y,z`) | 16g Acc ($\text{m/s}^2$), Gyro ($\text{rad/s}$) |
| `6:12` | **Chest** | `6:9` Acc (`x,y,z`), `9:12` Gyro (`x,y,z`) | 16g Acc ($\text{m/s}^2$), Gyro ($\text{rad/s}$) |
| `12:18` | **Ankle** | `12:15` Acc (`x,y,z`), `15:18` Gyro (`x,y,z`) | 16g Acc ($\text{m/s}^2$), Gyro ($\text{rad/s}$) |

### 12 Protocol Activities (`y` in `0..11`)

| Label `y` | PAMAP2 ID | Activity | Train Base (6) | Train Physics (30) | Train Diffusion (30) | Val Clean (1) | Test Clean (2) |
|---:|---:|---|---:|---:|---:|---:|---:|
| `0` | `1` | Lying | 914 | 4,541 | 4,512 | 211 | 369 |
| `1` | `2` | Sitting | 902 | 4,476 | 4,459 | 182 | 351 |
| `2` | `3` | Standing | 911 | 4,532 | 4,499 | 168 | 393 |
| `3` | `4` | Walking | 1,183 | 5,893 | 5,663 | 172 | 498 |
| `4` | `5` | Running | 395 | 1,912 | 2,158 | 165 | 199 |
| `5` | `6` | Cycling | 702 | 3,460 | 3,577 | 183 | 393 |
| `6` | `7` | Nordic walking | 848 | 4,192 | 4,224 | 157 | 455 |
| `7` | `12` | Ascending stairs | 549 | 2,738 | 2,882 | 121 | 222 |
| `8` | `13` | Descending stairs | 494 | 2,455 | 2,626 | 113 | 187 |
| `9` | `16` | Vacuum cleaning | 831 | 4,135 | 4,149 | 178 | 348 |
| `10` | `17` | Ironing | 1,190 | 5,904 | 5,692 | 183 | 480 |
| `11` | `24` | Rope jumping | 108 | 528 | 694 | 99 | 169 |
| **Total** | — | **All 12 Classes** | **9,027** | **44,766** | **45,135** | **1,932** | **4,064** |

---

## 4. Dataset Inventory & Corrupted Evaluation Benchmarks

### Training Datasets (`data/processed/v1_official/`)
1. `train_baseline_6subj.npz` (`9,027` windows, `6` real subjects `103..109`): Clean real baseline training set.
2. `train_physics_30subj.npz` (`44,766` windows, `30` subjects: `6` real + `24` virtual `201..224`): Expands each real training subject into 4 virtual clones with subject-consistent $SO(3)$ IMU rotations ($\pm 15^\circ$), time warping/speed scaling ($[0.85, 1.15]$), gravity-preserving dynamic amplitude scaling ($[0.85, 1.15]$), and mild sensor bias/floor noise.
3. `train_diffusion_aug.npz` (`45,135` windows, `30` subjects: `6` real + `24` synthetic IDs `301..324`): Combines the 6 real subjects with `36,108` synthetic windows generated via a Conditional 1D-UNet DDPM (`sdedit` DDIM sampling, 50 steps, CFG scale `2.0`) trained strictly on `train_baseline_6subj.npz`.

### Clean & Fixed Corrupted Evaluation Benchmarks (`val_*` and `test_*`)
All evaluation files use fixed deterministic seeds for reproducible team-wide comparisons:
- **Clean**: `val_clean.npz` (`1,932` windows, missing `0.366%`), `test_clean.npz` (`4,064` windows, missing `0.471%`)
- **`gaussian_noise`**: `{val,test}_gaussian_noise_{mild,mid,severe}.npz` ($\sigma \in \{0.20, 0.50, 1.00\}$ on normalized `X`; preserves `missing_mask`)
- **`missing_burst`**: `{val,test}_missing_burst_{mild,mid,severe}.npz` (contiguous per-channel dropouts linearly re-interpolated in `X` and flagged `True` in `missing_mask`; test missing rates: `2.208%` / `9.890%` / `30.792%`)
- **`sensor_failure`**: `{val,test}_sensor_failure_{mild,mid,severe}.npz` (drops 1 full 6-channel IMU group per affected window with `window_prob` $\in \{0.30, 0.65, 1.00\}$, zero-filled in `X` and flagged `True` in `missing_mask`; test missing rates: `10.113%` / `22.341%` / `33.641%`)

---

## 5. Teammate Usage Examples (`src.data.data_api`)

Run your code from the extracted `AdaptiveHAR_Data_Bundle_v1_official/` root (or add it to `PYTHONPATH`):

### A. PyTorch 1D-CNN / Sequence Training (`layout="NCT"`, `as_torch=True`)
```python
from torch.utils.data import DataLoader, TensorDataset
from src.data.data_api import load_split

train_data = load_split("data/processed/v1_official/train_physics_30subj.npz", layout="NCT", as_torch=True)
val_data = load_split("data/processed/v1_official/val_clean.npz", layout="NCT", as_torch=True)

train_loader = DataLoader(TensorDataset(train_data["X"], train_data["y"]), batch_size=128, shuffle=True)
# train_data["X"] has shape [44766, 18, 128], torch.float32
```

### B. Channel-Last Sequence Models (`layout="NTC"`)
```python
from src.data.data_api import load_split

test_ntc = load_split("data/processed/v1_official/test_clean.npz", layout="NTC", as_torch=False)
# test_ntc["X"] has shape [4064, 128, 18]
```

### C. Random Forest / Tabular Baselines (`flatten=True` or Time-Domain Features)
```python
from src.data.data_api import extract_basic_features, load_split

train_flat = load_split("data/processed/v1_official/train_baseline_6subj.npz", flatten=True)
X_flat, y_train = train_flat["X"], train_flat["y"]  # [9027, 2304]

# Or compact 90-dim time-domain features (mean, std, min, max, energy per channel):
train_nct = load_split("data/processed/v1_official/train_baseline_6subj.npz", layout="NCT")
X_feats = extract_basic_features(train_nct["X"])    # [9027, 90]
```

### D. Quality Monitor & Adaptive Controller (`missing_mask`, `X_raw`, `compute_quality_stats`)
```python
from src.data.data_api import compute_quality_stats, load_split

test_burst = load_split(
    "data/processed/v1_official/test_missing_burst_mid.npz",
    layout="NCT",
    include_raw=True,
)
stats = compute_quality_stats(test_burst["X"], test_burst["missing_mask"])
# stats keys: missing_rate, flat_channel_count, hf_noise_rms,
#             wrist_missing_rate, chest_missing_rate, ankle_missing_rate
```

### E. On-the-Fly Continuous Robustness Evaluation (`apply_corruption`)
```python
from src.data.data_api import apply_corruption, load_split

clean = load_split("data/processed/v1_official/test_clean.npz", layout="NCT")

# Preset severity ("mild", "mid", "severe") or numeric severity (sigma / prob)
X_noisy, mask_noisy = apply_corruption(clean["X"], clean["missing_mask"], mode="gaussian_noise", level=0.75, seed=42)
X_flat, mask_flat = apply_corruption(
    clean["X"], clean["missing_mask"], mode="sensor_failure", level="severe", seed=42, failure_mode="flatline"
)
```
