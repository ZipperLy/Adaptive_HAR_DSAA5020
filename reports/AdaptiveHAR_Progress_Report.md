# AdaptiveHAR 项目进展与详细技术报告

> **报告日期**：2026-12-23  
> **项目根目录**：`.`  
> **数据版本**：`v1_official`（UCI PAMAP2 Protocol 子集，50 Hz / 18 IMU 通道 / 128 步滑窗 / `acc_scale: "16g"`）  
> **运行环境**：`adaptivehar` Conda 环境（`Python 3.14.10` / `PyTorch 2.15.0+cu132` / `NVIDIA GeForce RTX 3080 Ti Laptop GPU`）

---

## 1. 目前已经完成的工作总结

截至目前，AdaptiveHAR **Phase 1（数据工程、双模态扩增、退化基准、验证诊断、团队分发打包与汇报素材）已全部完成并校验通过**，下游模型训练、传感器组屏蔽训练与质量感知早退控制器（Phase 2–4）待与队友协同开展。

### 1.1 阶段完成度总览

| 阶段 | 工作模块 | 状态 | 关键结果 |
|---|---|---|---|
| **Phase 1A** | 独立运行环境搭建 | **已完成** | 从 `market` 克隆建立 `adaptivehar` 环境，安装 `seaborn 0.13.2`、`umap-learn 0.6.0`、`python-pptx 1.0.2`、`imageio-ffmpeg 0.8.2` |
| **Phase 1B** | 9 受试者审计与无泄漏 `6/1/2` 切分 | **已完成** | Train `[103, 104, 105, 106, 107, 109]` / Val `[101]` / Locked Test `[102, 108]`，全部覆盖 **12/12** 动作类别 |
| **Phase 1C** | 基线清洗、预插值掩码与 18 套退化集 | **已完成** | 产出 `train_baseline_6subj.npz`（9,027 窗）、`val/test_clean.npz` 及 18 套固定种子退化评估集 |
| **Phase 1D** | 物理信息虚拟受试者扩增（`6 → 30`） | **已完成** | 产出 `train_physics_30subj.npz`（**44,766** 窗：9,027 真实 + 35,739 虚拟 `201..224`） |
| **Phase 1E** | 条件 1D-UNet DDPM 训练与 SDEdit 扩增 | **已完成** | `5,263,826` 参数模型训练 200 epochs（MSE `0.75396 → 0.12329`），产出 `train_diffusion_aug.npz`（**45,135** 窗） |
| **Phase 1F** | 统一 API、全量校验、可视化与分发包 | **已完成** | `verify_and_plot.py` 全断言通过；零外部依赖分发包 `AdaptiveHAR_Data_Bundle_v1_official.zip`（1.80 GB）SHA-256 校验通过；6 张 300 DPI 诊断图 |
| **Phase 1G** | 汇报材料与会议视频 | **已完成** | 5 页完整汇报 PPT（`AdaptiveHAR_Slides_5pages.pptx`）、剪辑视频（`meeting_01_02m22s-05m45s.mp4`）、完整项目手册（`PROJECT_HANDBOOK.md`） |
| **Phase 2–4** | `EfficientHAR-Lite` / RF 基线、Sensor-Group Dropout、质量感知早退控制器与评测 | **待开展** | 数据与 API 已冻结就绪，可直接对接下游实验 |

### 1.2 核心实测数据与反泄漏验证

1. **原始 PAMAP2 数据缺陷诊断（Protocol 9 受试者，共 `2,872,533` 行；全集含 Optional 共 `3,850,505` 行）**
   - **无标签过渡段（`activity_id == 0`）**：占 Protocol 原始行的 **`32.36%`**（各受试者 `24.6%–41.1%`），已在滑窗前全部丢弃。
   - **无效方向列**：`cols 16–19, 33–36, 50–53` 四元数在 `S101` 锁死为 `[1, 0, 0, 0]`，在 `S102` 存在未校准漂移，按协议剔除，仅保留 18 个 IMU 通道。
   - **无线 `NaN` 突发断流**：Protocol 18 通道中共检测到 **`91,206`** 次连续 `NaN` 片段，最长 **`57`** 采样点（100 Hz 下 `570 ms`）。系统在降采样和插值前先提取布尔 `missing_mask`，与信号同步 `100 Hz → 50 Hz`（`::2`）后再按连续片段做线性插值（首尾 `ffill/bfill` 兜底）。预插值缺失率：Train `0.345%`、Val `0.366%`、Test `0.471%`。
   - **`±6g` 削波风险**：共 **`4,617`** 行有效 Protocol 加速度超出 `±6g`（`±58.86 m/s²`），`±16g` 峰值达 `158.9 m/s²`（`±6g` 通道在 `±62 m/s²` 处饱和削波），因此流水线默认选用 **`acc_scale: "16g"`**。
2. **防泄漏切分与 Train-Only 标准化实测**
   - 在全部 `15,023` 个 128 步 / 64 步长窗口上，若先滑窗再随机切分，测试集有 **`84.15%`** 的窗口与相邻训练窗共享 `50%`（64/128 点）相同时间戳；而先按受试者 `6/1/2` 切分再滑窗实现 **`0.0%`** 时间与受试者泄漏。
   - `StandardScaler` 仅在 6 位真实训练受试者上拟合；作用于未见 Test 集时，通道均值最大绝对偏移 **`0.662 SD`**，标准差区间 **`[0.96, 1.44]`**。
3. **双模态数据扩增结果**
   - **Physics Augmentation**（`physics_aug.py`）：每名真实训练受试者生成 4 个受试者一致虚拟轮廓（`201..224`），包含 `0.3 Hz` 低通重力分离动态幅值缩放（实测 `amp_scale ∈ [0.869, 1.150]`）、逐 IMU 刚体 $SO(3)$ 旋转（`±15°`）、速度重采样（实测 `speed_scale ∈ [0.853, 1.137]`）及微弱直流偏置与底噪（Acc $\sigma=0.05$, Gyro $\sigma=0.01$）。
   - **Conditional 1D-UNet DDPM Augmentation**（`diffusion_aug.py`）：严格仅用 `train_baseline_6subj.npz` 训练 200 epochs（Cosine schedule `T=500`, AMP, EMA `0.995`, 15% CFG dropout），MSE Loss 从 **`0.75396`** 收敛至 **`0.12329`**（最低 `0.11881`），训练耗时 `1775.8 s`；采用 `SDEdit`（$t_0 \in [150, 250]$，50 步 DDIM，`cfg_scale=2.0`）采样 **`36,108`** 窗（耗时 `128.4 s`），按 $n_c^{0.85}$ 轻微提升少数类比例。
4. **跨受试者协变量偏移与分布校验**
   - 12 类平均 18 通道 **1D Wasserstein 距离**：受试者内 50/50 随机基线 `0.039 SD`；`Train → Val` 为 **`0.255 SD`（`6.5×`）**；`Train → Test` 为 **`0.267 SD`（`6.8×`）**。
   - **PCA / UMAP 流形对齐（Walking 类）**：126 维特征空间 `PC1=24.5%`、`PC2=17.1%`，物理虚拟与扩散合成样本围绕真实训练簇扩展；50 Hz Welch PSD 验证了 Chest/Ankle 基频与谐波峰保真度。

### 1.3 三套训练集与验证/测试集 12 类分布

| Label `y` | PAMAP2 ID | 活动名称 | `train_baseline` (6) | `train_physics` (30) | `train_diffusion` (30) | `val_clean` (1) | `test_clean` (2) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 1 | Lying | 914 | 4,541 | 4,512 | 211 | 369 |
| 1 | 2 | Sitting | 902 | 4,476 | 4,459 | 182 | 351 |
| 2 | 3 | Standing | 911 | 4,532 | 4,499 | 168 | 393 |
| 3 | 4 | Walking | 1,183 | 5,893 | 5,663 | 172 | 498 |
| 4 | 5 | Running | 395 | 1,912 | 2,158 | 165 | 199 |
| 5 | 6 | Cycling | 702 | 3,460 | 3,577 | 183 | 393 |
| 6 | 7 | Nordic walking | 848 | 4,192 | 4,224 | 157 | 455 |
| 7 | 12 | Ascending stairs | 549 | 2,738 | 2,882 | 121 | 222 |
| 8 | 13 | Descending stairs | 494 | 2,455 | 2,626 | 113 | 187 |
| 9 | 16 | Vacuum cleaning | 831 | 4,135 | 4,149 | 178 | 348 |
| 10 | 17 | Ironing | 1,190 | 5,904 | 5,692 | 183 | 480 |
| 11 | 24 | Rope jumping | 108 | 528 | 694 | 99 | 169 |
| **合计** | — | **12 类全覆盖** | **9,027** | **44,766** | **45,135** | **1,932** | **4,064** |

---

## 2. 各种数据集与核心产物的本地路径

### 2.1 原始数据集路径

| 内容 | 本地绝对路径 |
|---|---|
| PAMAP2 根目录 | `Experiment/Dataset/pamap2+physical+activity+monitoring/PAMAP2_Dataset/PAMAP2_Dataset` |
| Protocol 原始文件（`subject101..109.dat`） | `Experiment/Dataset/pamap2+physical+activity+monitoring/PAMAP2_Dataset/PAMAP2_Dataset\Protocol\` |
| Optional 原始文件（未用于 `v1_official`） | `Experiment/Dataset/pamap2+physical+activity+monitoring/PAMAP2_Dataset/PAMAP2_Dataset\Optional\` |

### 2.2 处理后训练 / 验证 / 测试集路径（`v1_official`）

根目录：`.\data\processed\v1_official\`（总大小约 `3,144.55 MB`）

| 类别 | 文件绝对路径 | 窗口数 ($N$) | 大小 | 受试者 / 说明 |
|---|---|---:|---:|---|
| 训练集 1（基线） | `.\data\processed\v1_official\train_baseline_6subj.npz` | 9,027 | 178.65 MB | 6 真实 `[103,104,105,106,107,109]` |
| 训练集 2（物理） | `.\data\processed\v1_official\train_physics_30subj.npz` | 44,766 | 885.95 MB | 6 真实 + 24 虚拟 `201..224` |
| 训练集 3（扩散） | `.\data\processed\v1_official\train_diffusion_aug.npz` | 45,135 | 893.25 MB | 6 真实 + 36,108 合成 `301..324` |
| 干净验证集 | `.\data\processed\v1_official\val_clean.npz` | 1,932 | 38.24 MB | 1 真实 `[101]`，缺失率 `0.366%` |
| 锁定测试集 | `.\data\processed\v1_official\test_clean.npz` | 4,064 | 80.43 MB | 2 真实 `[102,108]`，缺失率 `0.471%` |
| 元数据与 Scaler | `.\data\processed\v1_official\meta.json` | — | 30.67 KB | 切分、18 通道 mean/std、种子、训练指标 |

#### 18 套固定种子退化评估基准（均位于 `.\data\processed\v1_official\`）

| 退化类型与参数 | 文件名 | Val 缺失率 (`N=1,932`, `38.24 MB`/文件) | Test 缺失率 (`N=4,064`, `80.43 MB`/文件) |
|---|---|---|---|
| `gaussian_noise`（$\sigma=0.20 / 0.50 / 1.00$） | `{val,test}_gaussian_noise_{mild,mid,severe}.npz` | `0.366%` / `0.366%` / `0.366%` | `0.471%` / `0.471%` / `0.471%` |
| `missing_burst`（`p=0.15/0.35/0.60`, 线插） | `{val,test}_missing_burst_{mild,mid,severe}.npz` | `2.119%` / `9.907%` / `30.761%` | `2.208%` / `9.890%` / `30.792%` |
| `sensor_failure`（`p=0.30/0.65/1.00`, 整组置零） | `{val,test}_sensor_failure_{mild,mid,severe}.npz` | `9.917%` / `22.116%` / `33.580%` | `10.113%` / `22.341%` / `33.641%` |

> 各退化文件的精确 `SHA-256` 派生种子已完整记录于 `meta.json["eval_benchmarks"]` 及 [PROJECT_HANDBOOK.md](../PROJECT_HANDBOOK.md)。

### 2.3 模型权重、分发包、图表与文档路径

| 类别 | 本地绝对路径 | 说明 |
|---|---|---|
| 扩散模型权重 | `.\models\diffusion_1d_unet.pt` | `40.28 MB`，含 `model_state_dict` / `ema_state_dict` / `loss_history` |
| 团队分发 ZIP 包 | `.\exports\AdaptiveHAR_Data_Bundle_v1_official.zip` | `1,797.45 MB`（ZIP64，30 文件，含 `data_api.py` / `MANIFEST.json` / `smoke_test.py`） |
| 团队分发解压暂存目录 | `.\exports\AdaptiveHAR_Data_Bundle_v1_official\` | 与 ZIP 内容一一对应，已通过独立无 `PYTHONPATH` 校验 |
| 配置文件 | `.\configs\data_config.yaml` | 全局路径、`seed: 42`、`acc_scale: "16g"` 及所有超参数 |
| 诊断图表目录 | `.\reports\figures\` | `subject_class_coverage.png`, `psd_comparison.png`, `distribution_pca_umap.png`, `issue1_leakage_free_split.png`, `issue2_raw_signal_artifacts.png`, `issue3_small_sample_shift.png` |
| 汇报 Slides | `.\AdaptiveHAR_Slides_5pages.pptx` | 5 页完整汇报 PPT |
| 会议剪辑视频 | `.\Video\meeting_01_02m22s-05m45s.mp4` | 截取 `02:22–05:45`（`203 s`） |
| 技术文档 | `.\DATA_USAGE.md`、`PROJECT_HANDBOOK.md` | 英文队友接口说明 / 完整项目技术手册 |

---

## 3. 和其他队友对接的接口定义

所有 `.npz` 文件遵循统一契约，且团队分发包内的 [data_api.py](../src/data/data_api.py) **完全零外部依赖**（不依赖 `configs/` 或 `common.py`，仅需 `numpy`，`torch` 按需惰性导入）。

### 3.1 `.npz` 统一数据字段 Schema

| 字段名 | Shape | Dtype | 含义与说明 |
|---|---|---|---|
| `X` | `[N, 18, 128]` | `float32` | 经 **Train-Only `StandardScaler`** 标准化的模型输入张量（默认通道在前 `NCT`） |
| `X_raw` | `[N, 18, 128]` | `float32` | 未标准化的物理量纲信号（`±16g` 加速度 $\text{m/s}^2$，陀螺仪 $\text{rad/s}$） |
| `y` | `[N]` | `int64` | 确定性动作类别索引 `0..11`（对应 PAMAP2 `[1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]`） |
| `subject_id` | `[N]` | `int64` | 受试者 ID：`101..109` 真实、`201..224` 物理虚拟、`301..324` 扩散合成 |
| `missing_mask` | `[N, 18, 128]` | `bool` | 缺失/故障掩码（`True` = 缺失或退化），预插值记录且与退化集同步更新 |

**严格 18 通道 IMU 分组顺序**：
- **Wrist (`0:6`)**：`0:3` Acc (`x,y,z`) + `3:6` Gyro (`x,y,z`)
- **Chest (`6:12`)**：`6:9` Acc (`x,y,z`) + `9:12` Gyro (`x,y,z`)
- **Ankle (`12:18`)**：`12:15` Acc (`x,y,z`) + `15:18` Gyro (`x,y,z`)

### 3.2 `src.data.data_api` 函数签名与规范

| 函数签名 | 核心参数与行为 | 返回值 |
|---|---|---|
| `load_split(path, layout="NCT", flatten=False, as_torch=False, include_raw=False)` | `layout`: `"NCT"` (`[N, 18, 128]`) 或 `"NTC"` (`[N, 128, 18]`)；`flatten=True` 输出 `[N, 2304]`；`as_torch=True` 转为 `torch.Tensor`；`include_raw=True` 额外返回 `X_raw` | `Dict`：`{X, y, subject_id, missing_mask[, X_raw]}` |
| `apply_corruption(X, missing_mask, mode, level, seed=42, failure_mode=None, fill_mode=None, cfg=None)` | 无状态不修改输入，支持 `NumPy` / `PyTorch` 及单窗 `[18, 128]` 或批量 `[N, 18, 128]`；`mode ∈ {"clean", "gaussian_noise", "missing_burst", "sensor_failure"}`；`level` 支持 `"mild"/"mid"/"severe"` 或连续数值（$\sigma$ / 概率）；`failure_mode ∈ {"zero", "flatline"}` | `(X_corrupted, mask_corrupted)`（同类型/同设备副本） |
| `extract_basic_features(X)` | 输入 `[N, 18, T]`，提取每通道 `mean, std, min, max, energy`（5 × 18 = 90 维） | `np.ndarray [N, 90] float32` |
| `compute_quality_stats(X, missing_mask)` | 输入 `[N, 18, T]`，计算窗口级质量特征供控制器使用 | `Dict`：`missing_rate`, `flat_channel_count`, `hf_noise_rms`, `{wrist,chest,ankle}_missing_rate` |
| `load_meta(path="data/processed/v1_official/meta.json")` | 读取版本、切分、Scaler 参数、通道名与类别映射 | `Dict` |

### 3.3 队友快速对接代码示例

- **`@Model Training`（PyTorch 1D-CNN / 序列模型 / Random Forest）**：
```python
from src.data.data_api import load_split, extract_basic_features

# 1) PyTorch 1D-CNN (默认 channel-first)
tr = load_split("data/processed/v1_official/train_physics_30subj.npz", layout="NCT", as_torch=True)
va = load_split("data/processed/v1_official/val_clean.npz", layout="NCT", as_torch=True)

# 2) 若上游模型需要 channel-last [N, 128, 18]
tr_ntc = load_split("data/processed/v1_official/train_baseline_6subj.npz", layout="NTC")

# 3) Random Forest 对照基线（展平 2304 维 或 90 维时域统计特征）
tr_flat = load_split("data/processed/v1_official/train_baseline_6subj.npz", flatten=True)
X_rf_90 = extract_basic_features(load_split("data/processed/v1_official/train_baseline_6subj.npz")["X"])
```

- **`@Controller & Evaluation`（质量监控 / 固定基准 / 连续退化曲线）**：
```python
from src.data.data_api import load_split, compute_quality_stats, apply_corruption

# 1) 固定基准评测（团队横向对比统一使用 Offline .npz）
te_fail = load_split("data/processed/v1_official/test_sensor_failure_mid.npz", include_raw=True)
qstats = compute_quality_stats(te_fail["X"], te_fail["missing_mask"])

# 2) 连续退化曲线 / Flatline 模式测试（无状态内存生成）
te_clean = load_split("data/processed/v1_official/test_clean.npz")
X_c, m_c = apply_corruption(
    te_clean["X"], te_clean["missing_mask"],
    mode="sensor_failure", level="severe", seed=42, failure_mode="flatline"
)
```

### 3.4 团队协作防泄漏铁律
1. **绝对禁止**使用 `test_clean.npz` 或 `test_<corr>_<level>.npz` 参与早退阈值调优、决策树训练、模型选择或 Scaler 重拟合。
2. 所有超参数与早退/拒识阈值统一在 `val_clean.npz` 及 `val_<corr>_<level>.npz` 上确定；`test_*` 仅用于最终一次冻结评测。
3. 若只取物理虚拟样本请筛选 `(subject_id >= 200) & (subject_id < 300)`；若只取扩散合成样本请筛选 `subject_id >= 300`。
4. 队友解压 `AdaptiveHAR_Data_Bundle_v1_official.zip` 后，直接执行 `python smoke_test.py` 即可验证全部接口与文件完整性（加 `--verify-sha256` 可校验完整 SHA-256）。

---

## 4. 未来做 Transfer Learning 研究的可能路线

结合项目“**真实训练受试者仅 6 人**”与“**跨受试者 Wasserstein 偏移达 6.5×–6.8×**”的核心矛盾，迁移学习（Transfer Learning）具有很高的研究价值，推荐按以下 **4 条路线**递进开展：

### 路线 A：Sim2Real 两阶段迁移（零新数据成本，最推荐先落地）
- **问题动机**：直接将 9,027 个真实窗与 3.6 万个虚拟/合成窗混合训练（Joint Mixing），容易让 80% 合成分布拉偏真实分类边界。
- **方案设计**：
  1. **Stage 1（表征预训练）**：在 `train_physics_30subj` + `train_diffusion_aug`（约 8 万窗口）上预训练 3-Block 1D-CNN 特征提取器与多出口头；
  2. **Stage 2（真实域微调）**：冻结浅层或使用差分学习率（骨干 `0.1×lr`，分类头 `1×lr`），仅在 **`train_baseline_6subj.npz`（100% 真实 6 人）** 上精调。
- **实验价值**：零外部清洗成本，直接形成清晰消融：**From Scratch (6 real) vs. Joint Mixing vs. Two-Stage Sim2Real Transfer**。

### 路线 B：跨数据集预训练 $\rightarrow$ PAMAP2 迁移（突破小受试者天花板）
- **推荐源数据集**：
  - **RealWorld HAR**（15 人，50 Hz，含腕/胸/大腿/小腿等多部位 IMU，采样率与 PAMAP2 完全一致）；
  - **UCI-HAR**（30 人，50 Hz，腰部 6 通道 Acc+Gyro，接入最快）；
  - **Capture-24**（151 人，大规模无/弱标签手腕加速度，适合 SimCLR / TS2Vec 自监督预训练）。
- **关键架构改造 — Shared Per-IMU 6-Channel Encoder**：

```mermaid
flowchart LR
    W["Wrist (0:6)"] --> E1["Shared 6-ch 1D-CNN Encoder<br/>(Pretrained Weights)"]
    C["Chest (6:12)"] --> E2["Shared 6-ch 1D-CNN Encoder<br/>(Pretrained Weights)"]
    A["Ankle (12:18)"] --> E3["Shared 6-ch 1D-CNN Encoder<br/>(Pretrained Weights)"]
    M["missing_mask Group Gate"] -.-> F
    E1 & E2 & E3 --> F["Quality-Weighted Fusion / Attention"]
    F --> H["Multi-Exit Classifier (Exit 1/2/3)"]
```

- **双重收益**：既解决跨数据集通道数不匹配问题（单 IMU 6 通道权重直接复用），又**天然兼容 `sensor_failure` 场景**——任意一个 IMU 掉线时可直接按 `missing_mask` 门控屏蔽其分支特征。
- **横向对比故事线**：**小样本跨受试者泛化三解法大横评：Physics 增强 vs. Diffusion 合成 vs. 跨数据集迁移学习（及叠加效果）**。

### 路线 C：跨受试者少样本个性化 + 质量门控 TTA（贴近真实穿戴落地）
- **少样本用户校准（Few-Shot Personalization）**：模拟新用户佩戴后 30–60 秒引导校准——在测试受试者（`S102, S108`）上按时间顺序切分连续活动，取前 $K \in \{0, 1, 3, 5\}$ 个窗口仅微调 **BN 统计量 / 轻量 Adapter / 分类头**，中间丢弃 1–2 个缓冲窗防重叠泄漏，在后段评估 Macro-F1 随 $K$ 变化曲线（主基准仍保留 **`K=0` Zero-Shot Locked Test**）。
- **质量门控测试时自适应（Quality-Gated TTA）**：传统 AdaBN / TENT 在遇到传感器故障或强噪声时会被脏数据污染崩溃。**创新点**：利用 `Quality Monitor` 做门控，**仅在干净高质量窗口上更新 TTA 参数，退化窗口冻结参数**，有机融合“信号质量感知”与“跨用户域自适应”。

### 路线 D：迁移学习 $\times$ AdaptiveHAR 主线指标联动
避免迁移学习显得与系统主线割裂，重点检验迁移表征对 AdaptiveHAR 核心指标的联合贡献：
1. **迁移学习 $\times$ 早退效率**：验证预训练/迁移是否显著提升 **Exit-1 浅层特征判别力**，在同等 Macro-F1 下提高早退比例、进一步降低 Avg / P95 推理延迟。
2. **迁移学习 $\times$ 退化鲁棒性**：比较从零训练与迁移微调在 `gaussian_noise` / `missing_burst` / `sensor_failure` 下的性能衰减 $\Delta\text{F1}$。

### 4.1 避坑与防负迁移检查清单
- **物理量纲与采样率统一**：源数据集必须对齐到 **`50 Hz` + `m/s²`（含重力）**，否则易发生负迁移（Negative Transfer）。
- **防止 6 受试者过拟合微调**：在 `Val (S101)` 上对比 `Linear Probe`、`Partial Unfreeze (Block 3)` 与 `Differential LR`，避免全参数大步长微调冲毁预训练表征。
- **严守防泄漏底线**：所有校准微调必须按时间切分并留缓冲间隔，绝不在滑窗（stride 64）上随机抽样做校准与测试；所有超参选择严格锁定在 `Val (S101)`。

### 4.2 推荐执行优先级

| 优先级 | 路线 | 成本 / 依赖 | 预期核心产出 |
|---|---|---|---|
| **P1** | **路线 A：Sim2Real 两阶段迁移** | 低（零新数据） | 立即验证是否优于混合训练，形成高质量消融表 |
| **P2** | **路线 B：UCI-HAR / RealWorld $\rightarrow$ Shared 6-ch Encoder** | 中（需对齐 50 Hz） | 解决 6 受试者瓶颈，同时天然抗单 IMU 失效 |
| **P3** | **路线 D：联动 Exit-1 早退率与退化 $\Delta$F1** | 低（复用评估框架） | 强化 AdaptiveHAR 故事线，形成 Accuracy-Latency Pareto 图 |
| **P4** | **路线 C：Quality-Gated TTA / 少样本校准** | 中高 | 冲刺论文级创新点，直接缓解 `6.8×` 跨受试者域偏移 |
