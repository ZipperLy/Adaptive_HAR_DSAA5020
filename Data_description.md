# AdaptiveHAR Data Interface Options (v0.2)

To avoid blocking each other's development pace, I have broken down the open alignment items into **selectable options**. Feel free to pick whichever option fits your workflow best without waiting for further confirmation. Once I finish the PAMAP2 exploratory data analysis (EDA), I will only update the underlying data version and config parameters without breaking these interfaces.

---

### 1. Input Tensor Layout (`@Model Training`)
- **Option A: Channel-first `[N, 18, 128]` (standard PyTorch 1D-CNN format)**
  - Interface: Read the default `X` field directly—no transposition needed.
- **Option B: Channel-last `[N, 128, 18]` (if the upstream repo expects time steps first)**
  - Interface: Call `load_split(..., layout="NTC")` for automatic transposition, or simply run `X.transpose(0, 2, 1)`.
- **Option C: 2D input for the Random Forest baseline**
  - Interface: Call `load_split(..., flatten=True)` to get `[N, 2304]`, or use the reserved time-domain feature extractor `extract_basic_features(X)` (mean, variance, min/max, energy, etc.).

### 2. Accelerometer Range: `16g` vs. `6g` (`@Model Training`)
- **Option A: Upstream repo defaults to `16g`**
  - Interface: The default export uses `16g` (wider range, less clipping during vigorous activities like running); just read `X`.
- **Option B: Upstream repo defaults to `6g`**
  - Interface: Let me know once you check the repo code. I only need to change one config line to export the `6g` version while keeping **all file paths and field names identical**.
- **Option C: Haven't checked the upstream source code yet**
  - Interface: Start running your training pipeline with the default `16g` export. The active setting is logged in `meta.json["acc_scale"]` for easy verification and switching later.

### 3. Data Scale & Features for Quality Monitoring (`@Controller & Evaluation`)
- **Option A: Compute signal quality directly on normalized `X`**
  - Interface: Load `X` + `missing_mask` (the pre-imputation missingness mask) for minimal memory overhead.
- **Option B: Need raw physical scales (e.g., true amplitude, gravity components, physical flatline thresholds)**
  - Interface: An optional `X_raw` field (same shape `[N, 18, 128]`, unnormalized) is included in the package—load it only if needed.
- **Option C: Prefer not to implement basic quality metrics from scratch (missing rate, flat/inactive channel count, high-frequency noise estimate)**
  - Interface: I will also include an optional `quality_stats` field (window-level summary dictionary) that you can feed directly into rules or a small decision tree, or ignore completely and recompute from `X` / `X_raw`.

### 4. File Format & Corrupted Data Access (`@Controller & Evaluation`)
- **File Format**
  - **Option A (Prefer NumPy / scikit-learn)**: Load the raw files directly via `np.load("xxx.npz")`.
  - **Option B (Prefer pure PyTorch)**: Call `load_split(..., as_torch=True)` to receive a dictionary of `torch.Tensor`s or a `TensorDataset` (I can also export `.pt` files if preferred).
- **Corrupted Test Sets**
  - **Option A (Fixed benchmarks for main experiments, recommended)**: Load the offline-exported fixed files `{split}_{corruption}_{level}.npz` (`clean` / `gaussian_noise` / `missing_burst` / `sensor_failure`) to guarantee 100% reproducible comparisons across the team.
  - **Option B (Continuous robustness curves / threshold tuning)**: Call the stateless function `apply_corruption(X, mask, mode, level, seed)` to generate corrupted windows on the fly in memory at any severity level.

### 5. Parallel Workflow & Data Versions (`@Everyone`)
- **Option A: Want to get training, staged execution, and evaluation scripts running immediately**
  - Interface: Pull the `v0_smoke` directory I will share this week (100% identical fields, shapes, and channel grouping—`Wrist 0:6 / Chest 6:12 / Ankle 12:18`—ready for end-to-end integration testing).
- **Option B: Ready for official experiments and final report figures**
  - Interface: Once I finish the 9-subject class-coverage audit and corruption-level calibration, I will release `v1_official`. You **won't need to change any code—just switch the data path from `v0_smoke` to `v1_official`**.

---

**Summary**: Go ahead and develop against whichever options are most convenient for you. Just drop your chosen combination in the group chat when you have a moment (e.g., `1A + 2A + 3B + 4B`), and I will make sure all corresponding fields and parameters are ready.