# AdaptiveHAR 项目技术说明手册（Project Handbook）

> **更新日期**：2026-12-13  
> **项目根目录**：`.`  
> **数据集版本**：`v1_official`（UCI PAMAP2 Protocol 子集，50 Hz / 18 IMU 通道 / 128 步滑窗 / `acc_scale: "16g"`）

---

## 1. 项目概述与当前总体进展

**AdaptiveHAR** 旨在基于开源轻量级框架 **EfficientHAR-Lite**，面向真实可穿戴 IMU 传感环境中的**信号噪声、短时断流、单传感器失效与跨受试者协变量偏移**问题，构建一套**严格防泄漏、鲁棒且支持质量感知分段推理（Quality-Aware Staged Inference）**的人体活动识别（HAR）系统。

### 1.1 运行环境（`adaptivehar` Conda 独立环境）

| 组件 | 当前实际版本 / 规格 |
|---|---|
| Conda 环境 | `adaptivehar`（克隆自 `market`，所有扩展库仅安装在 `adaptivehar` 内） |
| Python 解释器 | `python`（`Python 3.14.10`） |
| PyTorch / CUDA | `torch 2.15.0+cu132`（`CUDA: True`，`NVIDIA GeForce RTX 3080 Ti Laptop GPU`, 16 GB VRAM） |
| 核心科学计算库 | `numpy 2.5.4`, `pandas 3.1.1`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `pyyaml 6.0.4`, `tqdm 4.70.1` |
| 可视化与工程库 | `matplotlib 3.11.2`, `seaborn 0.13.2`, `umap-learn 0.6.0`, `python-pptx 1.0.2`, `imageio-ffmpeg 0.8.2` |

### 1.2 项目阶段进展总览

| 阶段 | 模块 / 任务内容 | 当前状态 | 核心产出 |
|---|---|---|---|
| **Phase 1A** | PAMAP2 原始数据审计与无泄漏 `6/1/2` 受试者切分 | **已完成** | `src/data/audit_split.py`, `meta.json`, `subject_class_coverage.png` |
| **Phase 1B** | 基线清洗、Pre-Imputation Mask、Scaler 与 18 套退化测试基准 | **已完成** | `train_baseline_6subj.npz`, `val/test_clean.npz`, 18 个退化 `.npz` |
| **Phase 1C** | 物理信息虚拟受试者扩增（6 真实 $\rightarrow$ 30 受试者） | **已完成** | `train_physics_30subj.npz`（44,766 窗） |
| **Phase 1D** | 条件 1D-UNet DDPM 训练与 SDEdit 合成扩增（4$\times$ 训练集） | **已完成** | `models/diffusion_1d_unet.pt`, `train_diffusion_aug.npz`（45,135 窗） |
| **Phase 1E** | 统一加载接口、全量单元测试、诊断图表与团队分发包 | **已完成** | `data_api.py`, `DATA_USAGE.md`, `AdaptiveHAR_Data_Bundle_v1_official.zip` |
| **Phase 1F** | 问题诊断三连图、PCA/UMAP 分布图、5 页汇报 PPT 与会议视频剪辑 | **已完成** | 6 张 300 DPI PNG 图表、`AdaptiveHAR_Slides_5pages.pptx`、剪辑视频 |
| **Phase 2** | 复现 `EfficientHAR-Lite` 基线 + Random Forest 对照模型 | **待开展** | 下游模型训练组（基于 `v1_official` 数据接口） |
| **Phase 3** | Sensor-Group Dropout 鲁棒训练（随机整组屏蔽 Wrist/Chest/Ankle） | **待开展** | 下游模型训练组（对比 Baseline / Physics / Diffusion 三套训练集） |
| **Phase 4** | 质量感知控制器（Rule $\rightarrow$ Decision Tree）与真分段早退 Harness 评估 | **待开展** | 下游控制与评估组（Macro-F1、$\Delta$F1、Avg/P95 延迟与退出比例） |

---

## 2. 已完成的实验与核心数据结果

### 实验 1：9 受试者类别覆盖审计与防泄漏 `6/1/2` 切分
- **脚本**：`src/data/audit_split.py`、`src/visualization/plot_leakage_free_split.py`
- **原始口径**：PAMAP2 全集共 `3,850,505` 行（Protocol `2,872,533` 行 + Optional `977,972` 行），每行 `54` 列（`100 Hz` IMU，`9 Hz` 心率）。
- **覆盖审计发现**：仅 5 位受试者（`S101, S102, S105, S106, S108`）完整覆盖 12 类 Protocol 动作；`S103 (8/12)`、`S104 (10/12)`、`S107 (11/12)`、`S109 (1/12)` 均存在动作缺失。
- **确定性切分结果（12/12 全类别覆盖）**：
  - **Train（6 位）**：`[103, 104, 105, 106, 107, 109]`（`9,027` 窗口）
  - **Val（1 位）**：`[101]`（`1,932` 窗口，最小类 `Rope jumping` = 99 窗）
  - **Locked Test（2 位）**：`[102, 108]`（`4,064` 窗口，最小类 `Rope jumping` = 169 窗）
- **泄漏对比实测**：若先按 `128` 步 / `64` 步长滑窗再随机切分（在全部 `15,023` 个窗口上按同等比例），测试集中有 **`84.15%`** 的窗口与相邻训练窗口共享 `50%`（64/128 点）相同原始时间戳；按受试者先切分再滑窗实现 **`0.0%`** 时间与受试者泄漏。

### 实验 2：原始信号缺陷诊断与 Pre-Imputation 掩码保留
- **脚本**：`src/visualization/plot_raw_signal_artifacts.py`、`src/data/preprocess.py`
- **实测统计（Protocol 9 受试者 `2,872,533` 行）**：
  1. **无标签过渡段（`activity_id == 0`）**：占全部 Protocol 原始行的 **`32.36%`**（各受试者 `24.6%–41.1%`），按连续片段切分前全部丢弃。
  2. **无效方向列**：`cols 16–19, 33–36, 50–53` 四元数在 `S101` 锁死为 `[1, 0, 0, 0]`，在 `S102` 存在未校准漂移，按协议全部剔除，仅保留 `18` 个 IMU 通道。
  3. **无线 `NaN` 突发断流**：Protocol 18 通道中共检测到 **`91,206`** 次连续 `NaN` 片段，最长单次断流 **`57`** 个采样点（100 Hz 下 `570 ms`）。系统在任何插值与降采样前先提取布尔 `missing_mask`，与信号同步 `100 Hz -> 50 Hz`（`::2`）降采样后再按连续片段做线性插值（首尾 `ffill/bfill` 兜底）。各集预插值缺失率：Train `0.345%`、Val `0.366%`、Test `0.471%`。
  4. **`±6g` 削波风险**：全库共有 **`4,617`** 行有效 Protocol 加速度超过 `±6g`（`±58.86 m/s²`），`±16g` 通道峰值最高达 `158.9 m/s²`（`S103/S108`），而对应 `±6g` 通道饱和削波在 `±62 m/s²`。因此流水线默认采用 `acc_scale: "16g"`。

### 实验 3：Train-Only 标准化与 18 套固定种子退化评估基准
- **脚本**：`src/data/preprocess.py`
- **Train-Only `StandardScaler` 实测偏移**：严格仅在 `train_baseline_6subj.npz`（`[9027, 18, 128]`）的 `(N, T)` 轴上拟合均值与标准差；作用于未见 Test 集时，通道均值最大绝对偏移达 **`0.662 SD`**，通道标准差范围 **`[0.96, 1.44]`**。

<details>
<summary>点击展开：Train-Only 18 通道 StandardScaler 精确参数（源自 meta.json）</summary>

| 通道索引 | 通道名称 | 所属 IMU | 训练集均值 (`mean`) | 训练集标准差 (`std`) |
|---:|---|---|---:|---:|
| 0 | `wrist_acc_x` | Wrist (`0:6`) | -5.02850 | 6.10871 |
| 1 | `wrist_acc_y` | Wrist (`0:6`) | 4.56098 | 6.40731 |
| 2 | `wrist_acc_z` | Wrist (`0:6`) | 3.76996 | 3.98318 |
| 3 | `wrist_gyro_x` | Wrist (`0:6`) | 0.00198 | 1.27220 |
| 4 | `wrist_gyro_y` | Wrist (`0:6`) | 0.02367 | 0.91081 |
| 5 | `wrist_gyro_z` | Wrist (`0:6`) | 0.00143 | 1.44065 |
| 6 | `chest_acc_x` | Chest (`6:12`) | 0.29584 | 1.73193 |
| 7 | `chest_acc_y` | Chest (`6:12`) | 8.29470 | 4.56952 |
| 8 | `chest_acc_z` | Chest (`6:12`) | -0.76382 | 4.49917 |
| 9 | `chest_gyro_x` | Chest (`6:12`) | 0.00575 | 0.38169 |
| 10 | `chest_gyro_y` | Chest (`6:12`) | 0.01543 | 0.56741 |
| 11 | `chest_gyro_z` | Chest (`6:12`) | -0.02758 | 0.27203 |
| 12 | `ankle_acc_x` | Ankle (`12:18`) | 9.42370 | 6.24046 |
| 13 | `ankle_acc_y` | Ankle (`12:18`) | -0.03807 | 7.54036 |
| 14 | `ankle_acc_z` | Ankle (`12:18`) | -2.62496 | 3.83493 |
| 15 | `ankle_gyro_x` | Ankle (`12:18`) | 0.01202 | 1.12737 |
| 16 | `ankle_gyro_y` | Ankle (`12:18`) | -0.04492 | 0.57448 |
| 17 | `ankle_gyro_z` | Ankle (`12:18`) | 0.01370 | 1.98606 |

</details>

- **18 套固定退化评估集实测缺失率**（`val` `1,932` 窗 / `test` `4,064` 窗）：
  - `gaussian_noise`（`mild / mid / severe`, $\sigma \in \{0.20, 0.50, 1.00\}$）：保留原始 `missing_mask`（Val `0.366%`, Test `0.471%`）。
  - `missing_burst`（`mild / mid / severe`，线插恢复并标记掩码）：Val **`2.119%` $\rightarrow$ `9.907%` $\rightarrow$ `30.761%`**；Test **`2.208%` $\rightarrow$ `9.890%` $\rightarrow$ `30.792%`**。
  - `sensor_failure`（`mild / mid / severe`，随机整组置零 1 个 6 通道 IMU）：Val **`9.917%` $\rightarrow$ `22.116%` $\rightarrow$ `33.580%`**；Test **`10.113%` $\rightarrow$ `22.341%` $\rightarrow$ `33.641%`**。

### 实验 4：物理信息虚拟受试者扩增（`train_physics_30subj.npz`）
- **脚本**：`src/data/physics_aug.py`
- **扩增规模**：6 位真实训练受试者（`9,027` 窗）+ 每人 4 个受试者一致物理克隆（`201..224`，`35,739` 窗）= **`44,766` 窗口（30 位受试者）**。
- **物理变换策略（滑窗前在连续 50 Hz 片段上执行）**：
  1. **重力分离动态幅值缩放**：`0.3 Hz` 2 阶 Butterworth 低通提取重力分量，仅缩放动态分量 $\mathbf{a}_{\text{scaled}} = \mathbf{g} + \alpha_k(\mathbf{a} - \mathbf{g})$，陀螺仪同步乘以 $\alpha_k$（24 个虚拟轮廓实测采样区间 `amp_scale ∈ [0.869, 1.150]`）。
  2. **逐 IMU 刚体 $SO(3)$ 旋转**：每个 IMU 独立采样欧拉角（$[-15^\circ, +15^\circ]$），对同组 3 轴加速度与 3 轴陀螺仪施加同一旋转矩阵 $\mathbf{R}_k$。
  3. **时间尺度扭曲（Cadence Warping）**：按受试者恒定速度因子 $s_k$ 重采样连续片段（24 个虚拟轮廓实测采样区间 `speed_scale ∈ [0.853, 1.137]`）。
  4. **微弱传感器偏置与底噪**：逐通道固定直流偏置 + 微弱高斯底噪（Acc $\sigma=0.05$，Gyro $\sigma=0.01$）。

### 实验 5：条件 1D-UNet DDPM 扩增（`train_diffusion_aug.npz`）
- **脚本**：`src/data/diffusion_aug.py`
- **训练隔离**：**严格仅在 `train_baseline_6subj.npz`（`9,027` 窗）上训练**，绝对不接触 Val/Test。
- **训练收敛结果（RTX 3080 Ti, AMP, 200 Epochs）**：
  - 初始 MSE Loss（Epoch 1）：`0.75396` $\rightarrow$ 最终 MSE Loss（Epoch 200）：**`0.12329`**（全过程最低 `0.11881`）。
  - 训练耗时：`1775.8 s`（~29.6 min）；SDEdit 采样耗时：`128.4 s`（生成 `36,108` 窗 = 4$\times$ 真实训练样本）。
  - 合并输出：**`45,135` 窗口**（`9,027` 真实 + `36,108` 合成，合成受试者 ID `301..324`，按 $n_c^{0.85}$ 轻微提升少数类比例，`missing_mask` 全为 `False`）。

#### 三套训练集与验证/测试集 12 类样本分布明细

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

### 实验 6：协变量偏移量化、流形对齐与频域保真度验证
- **跨受试者 1D Wasserstein 偏移**（`src/visualization/plot_small_sample_shift.py`）：12 类平均受试者内 50/50 基线偏移仅 `0.039 SD`，而 **`Train→Val` 为 `0.255 SD`（`6.5×`）**、**`Train→Test` 为 `0.267 SD`（`6.8×`）**。
- **特征流形对齐（Walking 类，`src/analysis/plot_distribution_pca_umap.py`）**：在 126 维窗口统计特征（每通道 `mean, std, rms, min, max, q25, q75`）上做 Train-Only 标准化，PCA 前两主成分解释方差 `PC1=24.5%`、`PC2=17.1%`，UMAP 显示物理虚拟与扩散合成样本围绕真实训练簇自然扩展。
- **功率谱密度验证（50 Hz Welch PSD，`src/data/verify_and_plot.py`）**：Walking / Running / Cycling 在 Chest 与 Ankle 加速度模长上的基频与谐波峰与真实训练集高度一致。

### 实验 7：契约校验、团队分发打包、汇报 Slides 与视频剪辑
- **自动化全量校验**（`src/data/verify_and_plot.py`）：全部 23 个 `.npz` 文件与 `data_api` 接口断言通过（`ALL UNIT ASSERTIONS PASSED SUCCESSFULLY!`）。
- **零外部依赖团队分发包**（`src/data/package_bundle.py`）：
  - `exports/AdaptiveHAR_Data_Bundle_v1_official.zip`（`1,797.45 MB`，压缩前 `3,144.59 MB`，共 `30` 个文件，`zipfile.testzip()` 零损坏）。
  - 独立沙盒（清空 `PYTHONPATH`）下运行 `smoke_test.py --verify-sha256`，全部 29 个文件 SHA-256 校验与接口测试通过。
- **汇报材料与视频**：
  - 生成 5 页汇报 PPT：`AdaptiveHAR_Slides_5pages.pptx`（在 4 页数据分析 PPT 最前方插入风格一致的 `AdaptiveHAR: Project Overview` 总览页，经几何零重叠检查）。
  - 会议视频剪辑：`Video/meeting_01_02m22s-05m45s.mp4`（精确截取 `02:22–05:45`，时长 `03:23.00` / `203 s`）。

---

## 3. 本地文件完整目录结构

```text
.\
├── configs/
│   └── data_config.yaml                        # 全局路径、种子、采样/滑窗、退化/物理/扩散全超参
├── data/
│   └── processed/
│       └── v1_official/                        # 官方处理后数据集目录（~3.14 GB）
│           ├── meta.json                       # 切分、18通道Scaler、审计统计、种子与训练日志
│           ├── train_baseline_6subj.npz        # 训练集1：6真实受试者基线（9,027窗, 178.7 MB）
│           ├── train_physics_30subj.npz        # 训练集2：6真+24物理虚拟（44,766窗, 886.0 MB）
│           ├── train_diffusion_aug.npz         # 训练集3：6真+36,108扩散合成（45,135窗, 893.3 MB）
│           ├── val_clean.npz                   # 验证集（S101, 1,932窗, 38.2 MB）
│           ├── test_clean.npz                  # 锁定测试集（S102+S108, 4,064窗, 80.4 MB）
│           ├── val_<corr>_<level>.npz          # 9个固定种子验证退化集（3种退化×3档）
│           └── test_<corr>_<level>.npz         # 9个固定种子测试退化集（3种退化×3档）
├── Experiment/
│   └── Dataset/pamap2+physical+activity+monitoring/  # 原始 UCI PAMAP2 数据集（Protocol/subject101..109.dat）
├── exports/
│   ├── AdaptiveHAR_Data_Bundle_v1_official/    # 打包暂存目录（含 MANIFEST.json, smoke_test.py）
│   └── AdaptiveHAR_Data_Bundle_v1_official.zip # 团队分发 ZIP64 压缩包（1.80 GB）
├── models/
│   └── diffusion_1d_unet.pt                    # 200-epoch 条件 1D-UNet DDPM 权重与 EMA 权重（40.3 MB）
├── reports/
│   └── figures/
│       ├── subject_class_coverage.png          # 9受试者×12动作窗口数热力图
│       ├── psd_comparison.png                  # Real vs Physics vs Diffusion 50Hz Welch PSD 对比
│       ├── distribution_pca_umap.png           # Walking 4组数据 PCA + UMAP 流形对齐图
│       ├── issue1_leakage_free_split.png       # 问题1：时间泄漏率、6/1/2覆盖与Train-Only偏移
│       ├── issue2_raw_signal_artifacts.png     # 问题2：id=0过渡段、无效四元数、NaN断流与±6g削波
│       └── issue3_small_sample_shift.png       # 问题3：受试者覆盖不全与18通道Wasserstein偏移
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── common.py                           # PAMAP2 解析、预掩码、降采样、插值、滑窗与退化核心函数
│   │   ├── audit_split.py                      # 9受试者覆盖率审计与6/1/2切分选择
│   │   ├── preprocess.py                       # 基线预处理、Train-Only Scaler 与 18 套退化导出
│   │   ├── physics_aug.py                      # 物理信息虚拟受试者生成器（SO(3)+速度+动态幅值+偏置）
│   │   ├── diffusion_aug.py                    # ConditionalUNet1D DDPM 训练器与 SDEdit/DDIM 采样器
│   │   ├── data_api.py                         # 零外部依赖的统一数据加载与无状态退化 API
│   │   ├── verify_and_plot.py                  # 全量契约断言与基础诊断图生成
│   │   └── package_bundle.py                   # SHA-256 清单生成与 ZIP64 打包脚本
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── plot_leakage_free_split.py          # 生成 issue1_leakage_free_split.png
│   │   ├── plot_raw_signal_artifacts.py        # 生成 issue2_raw_signal_artifacts.png
│   │   └── plot_small_sample_shift.py          # 生成 issue3_small_sample_shift.png
│   └── analysis/
│       ├── __init__.py
│       ├── plot_distribution_pca_umap.py       # 生成极简学术风 distribution_pca_umap.png
│       └── build_5page_slides.py               # 自动在4页PPT前插入总览页并校验排版
├── Video/
│   ├── meeting_01.mp4                          # 原始会议录屏（05:48.70, 18.58 MB）
│   └── meeting_01_02m22s-05m45s.mp4            # 剪辑保留片段 02:22–05:45（03:23.00, 8.55 MB）
├── AdaptiveHAR_10min_Bilingual_Speaker_Script.docx  # 10分钟中英双语整体项目规划演讲稿
├── AdaptiveHAR_Slides_5pages.pptx              # 5页完整汇报 PPT（总览+数据集+分析+物理+扩散）
├── Data_description.md                         # 早期团队对齐选项说明（v0.2）
├── 数据描述.md                                  # 中文版团队对齐选项说明
├── DATA_USAGE.md                               # 英文版官方数据接口使用手册（v1_official）
└── PROJECT_HANDBOOK.md                         # 本技术说明手册
```

---

## 4. 随机种子与全部超参数配置清单

### 4.1 随机种子（Reproducibility & Determinism）

全局主种子在 `configs/data_config.yaml` 中设定为 **`seed: 42`**，其余派生种子通过 `SHA-256`（取前 8 位十六进制转整数）或固定偏移确定：

| 模块 / 用途 | 种子生成规则 | 实际固定值 |
|---|---|---|
| 全局配置基准种子 | `configs/data_config.yaml["seed"]` | `42` |
| 物理增强虚拟受试者 `201..224` | `derive_seed(42, "physics_aug", real_sid, virtual_sid)` | 逐 `(真实ID, 虚拟ID)` 确定性派生 |
| Diffusion 训练与类别索引打乱 | `torch.manual_seed(42)`、`np.random.seed(42)`、`default_rng(42)` | `42` |
| Diffusion SDEdit 采样器 (`torch.Generator`) | `seed + 999` | `1041` |
| `smoke_test.py` 单元测试 | `apply_corruption(..., seed=7)` | `7` |
| `verify_and_plot.py` / `plot_*` 绘图采样 | `seed=42`（PCA / UMAP / 500 窗子采样 / Intra-split） | `42` |

<details>
<summary>点击展开：18 套固定评估退化集的精确派生种子（源自 meta.json）</summary>

派生函数：`derive_seed(42, split_name, corruption_mode, level)`

| 数据集文件 | 确定性种子 (`seed`) | 数据集文件 | 确定性种子 (`seed`) |
|---|---:|---|---:|
| `val_gaussian_noise_mild.npz` | `2732725675` | `test_gaussian_noise_mild.npz` | `2859694360` |
| `val_gaussian_noise_mid.npz` | `3437814630` | `test_gaussian_noise_mid.npz` | `3657642388` |
| `val_gaussian_noise_severe.npz` | `1499806865` | `test_gaussian_noise_severe.npz` | `4065580286` |
| `val_missing_burst_mild.npz` | `240698713` | `test_missing_burst_mild.npz` | `986149768` |
| `val_missing_burst_mid.npz` | `3185678792` | `test_missing_burst_mid.npz` | `617786187` |
| `val_missing_burst_severe.npz` | `2196708261` | `test_missing_burst_severe.npz` | `3510391669` |
| `val_sensor_failure_mild.npz` | `231773056` | `test_sensor_failure_mild.npz` | `131866239` |
| `val_sensor_failure_mid.npz` | `3375657406` | `test_sensor_failure_mid.npz` | `2376514735` |
| `val_sensor_failure_severe.npz` | `3572733264` | `test_sensor_failure_severe.npz` | `396867176` |

</details>

### 4.2 全流程超参数配置（源自 `configs/data_config.yaml`）

1. **基础解析与滑窗参数**：
   - `acc_scale`: `"16g"`（可配置切换 `"6g"`）
   - `raw_fs_hz`: `100` $\rightarrow$ `target_fs_hz`: `50`（`downsample_factor: 2`）
   - `max_timestamp_gap_sec`: `0.05`（超过 50 ms 间断视为新片段）
   - `window_size`: `128`（2.56 s），`window_stride`: `64`（50% 重叠，不跨动作边界）
2. **退化校准参数（`corruptions`）**：
   - `gaussian_noise`: `mild=0.20`, `mid=0.50`, `severe=1.00`（标准化 `X` 空间 $\sigma$）
   - `missing_burst` (`fill_mode: "interpolate"`): `mild (p=0.15, len=10–20)`, `mid (p=0.35, len=25–45)`, `severe (p=0.60, len=50–80)`
   - `sensor_failure` (`failure_mode: "zero"`, 可选 `"flatline"`): `mild (window_prob=0.30)`, `mid (0.65)`, `severe (1.00)`
3. **物理增强参数（`physics_aug`）**：
   - `clones_per_subject`: `4`（`virtual_subject_id_start: 201`）
   - `rotation_deg_range`: `[-15.0, 15.0]`（XYZ 欧拉角），`speed_scale_range`: `[0.85, 1.15]`，`amp_scale_range`: `[0.85, 1.15]`
   - `gravity_lowpass_hz`: `0.3` Hz（2 阶 Butterworth `sosfiltfilt`）
   - `acc_bias_range`: `[-0.15, 0.15]`, `gyro_bias_range`: `[-0.02, 0.02]`, `acc_noise_std`: `0.05`, `gyro_noise_std`: `0.01`
4. **扩散增强参数（`diffusion_aug`）**：
   - 调度与结构：`timesteps: 500`, `schedule: "cosine"` ($s=0.008$), `base_channels: 64`, `channel_mults: [1, 2, 4]`, `dropout: 0.1`
   - 训练参数：`epochs: 200`, `batch_size: 128`, `lr: 3.0e-4` (`AdamW`, `CosineAnnealingLR` 至 `1e-5`), `weight_decay: 1.0e-4`, `ema_decay: 0.995`, `cfg_drop_prob: 0.15`, `use_amp: true`
   - 采样参数：`sampling_mode: "sdedit"`（支持 `"pure_ddim"`）, `ddim_steps: 50`, `ddim_eta: 0.0`, `cfg_scale: 2.0`, `sdedit_t_range: [150, 250]`, `target_multiplier: 4`, `class_balance_power: 0.85`, `synthetic_subject_id_start: 301`

---

## 5. 模型结构详解

### 5.1 已实现模型：`ConditionalUNet1D`（`src/data/diffusion_aug.py`，`5,263,826` 参数）

用于生成高保真多传感器 IMU 窗口，输入/输出张量均为标准化后的 `[B, 18, 128]`：

```mermaid
flowchart LR
    X["输入 x_t [B, 18, 128]"] --> In["Conv1d(18→64, k=3)"]
    T["时间步 t"] --> TEmb["Sinusoidal(128) → MLP(256)"]
    Y["动作类 y ∈ {0..11, ∅=12}"] --> YEmb["Embedding(13, 256)"]
    TEmb --> Add((+))
    YEmb --> Add
    Add --> Cond["条件向量 cond [B, 256] (AdaGN / FiLM)"]
    In --> E1["Enc L1: 2×ResBlock1D(64→64) + Down(k=4,s=2)"]
    E1 --> E2["Enc L2: 2×ResBlock1D(64→128) + Down(k=4,s=2)"]
    E2 --> E3["Enc L3: 2×ResBlock1D(128→256)"]
    E3 --> Mid["Bottleneck @L=32: ResBlock(256) → SelfAttn1D(4 heads) → ResBlock(256)"]
    Mid --> D3["Dec L3: Cat Skip + 2×ResBlock(512→256) + ConvTranspose1d(s=2)"]
    D3 --> D2["Dec L2: Cat Skip + 2×ResBlock(384→128) + ConvTranspose1d(s=2)"]
    D2 --> D1["Dec L1: Cat Skip + 2×ResBlock(192→64)"]
    D1 --> Out["GroupNorm + SiLU + Conv1d(64→18) → 预测噪声 ε_θ"]
    Cond -.-> E1 & E2 & E3 & Mid & D3 & D2 & D1
```

- **核心模块设计**：
  - `ResBlock1D`：`GroupNorm` $\rightarrow$ `SiLU` $\rightarrow$ `Conv1d(k=3)` $\rightarrow$ **AdaGN / FiLM 调制**（`Linear(256 → 2C)` 拆分为 `scale, shift` 对 `norm2(h)` 执行 `(1 + scale) * h + shift`）$\rightarrow$ `Dropout(0.1)` $\rightarrow$ `Conv1d(k=3)` + 残差投影。
  - `SelfAttention1D`：瓶颈层多头自注意力（`4` heads，`embed_dim=256`），捕获跨时间步的运动节律与跨通道协同关系。
  - **Classifier-Free Guidance (CFG)**：训练时以 `15%` 概率将类别标签替换为空标记 `NULL_CLASS_ID=12`；采样时执行 $\tilde{\boldsymbol{\epsilon}}_\theta = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing) + 2.0\big(\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, y) - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing)\big)$，并对预测的 $\hat{\mathbf{x}}_0$ 按训练集通道极值 $\pm 2.0$ 裁剪防发散。
  - **SDEdit 采样机制**：从同类真实训练窗注入步长 $t_0 \in [150, 250]$ 的部分高斯噪声，再沿 50 步 DDIM 网格去噪，保留真实受试者的宏运动节律同时产生跨受试者波形多样性。

### 5.2 下游系统目标模型架构（规划中，参见 `AdaptiveHAR_10min_Bilingual_Speaker_Script.docx`）

| 系统组件 | 架构与核心机制（规划阶段） |
|---|---|
| **1. Signal Quality Monitor** | 基于 `missing_mask` 缺失率、平面/死区通道数（`ch_std < 1e-4`）及高频噪声 RMS（`compute_quality_stats`）直接提取窗口质量特征。 |
| **2. Robust Backbone (`EfficientHAR-Lite`)** | 轻量级 **3-Block 残差 1D-CNN**（`Tiny / Default / Large` 规模，默认 `Default` 无 Attention），每个 Block 后均挂载分类出口（Exit 1 / Exit 2 / Exit 3），训练时加入 **Sensor-Group Dropout**（随机整组屏蔽 1 个 6 通道 IMU）。 |
| **3. Policy Controller** | 无 LLM 延迟的轻量级决策策略（先实现清晰 Rule-based 阈值策略，再对比小型 Decision Tree），联合信号质量特征与当前出口置信度决定早退或继续深入。 |
| **4. True Staged Inference Harness** | 修复上游框架“算完所有出口再选其一”的伪早退问题，实现真正的**逐 Block 分段执行**，附加最大深度护栏与延迟/算力代理日志记录。 |

---

## 6. 复现与团队协作命令速查

所有代码必须在 `adaptivehar` 环境下运行（先激活或直接调用该环境 `python.exe`）：

```powershell
$envPy = "python"
$env:PYTHONPATH = (Get-Location).Path

# 1. 数据工程全流水线（审计切分 -> 预处理与退化 -> 物理扩增 -> 扩散采样/训练 -> 校验与出图）
& $envPy -B -m src.data.audit_split
& $envPy -B -m src.data.preprocess
& $envPy -B -m src.data.physics_aug
& $envPy -B -m src.data.diffusion_aug --sample-only   # 去掉 --sample-only 即从头训练 200 epochs
& $envPy -B -m src.data.verify_and_plot

# 2. 团队分发包构建与独立沙盒校验
& $envPy -B -m src.data.package_bundle
Push-Location ".\exports\AdaptiveHAR_Data_Bundle_v1_official"
$env:PYTHONPATH = ""
& $envPy -B smoke_test.py --verify-sha256
Pop-Location

# 3. 论文/汇报图表与 5 页 PPT 生成
$env:PYTHONPATH = (Get-Location).Path
& $envPy -B -m src.visualization.plot_leakage_free_split
& $envPy -B -m src.visualization.plot_raw_signal_artifacts
& $envPy -B -m src.visualization.plot_small_sample_shift
& $envPy -B -m src.analysis.plot_distribution_pca_umap
& $envPy -B -m src.analysis.build_5page_slides
```

- 下游模型与控制组队友可直接参考 [DATA_USAGE.md](DATA_USAGE.md) 中的 `src.data.data_api` 调用示例（支持 `NCT` / `NTC` / `flatten=True` / `as_torch=True` / `apply_corruption`）。
