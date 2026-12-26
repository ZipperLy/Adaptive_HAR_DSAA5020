# Part 2 · 三出口 LiteAttCNN

以下 Bash 命令从仓库的 `part2/` 目录执行。训练、诊断和出图使用 [EfficientHAR-Lite](https://github.com/oezeb/efficienthar-lite) 的模型实现，保留了 [MIT 许可](efficienthar_lite/LICENSE)。各组 `run_config.json` 记录了上游版本和实际训练参数。

## 核对已有结果

使用 Python 3.11 或更高版本，无需下载数据或模型。请保留 Python 默认的断言检查。

```bash
python audit_results.py
```

脚本检查数据划分、选模记录和训练历史，用 720 条测试记录重算 [240 行汇总](records/outputs_v2/summary_matrix.csv) 的 Macro-F1、准确率和样本标准差（ddof=1），并核对 [模型清单](records/outputs_v2/part3_handoff_manifest.json) 的 84 项验证集参考值。诊断表也包含 seed 42 未选中的候选模型，筛选时以各目录的 `selection.json` 为准。

`records/outputs_v2/` 中的 v2 指本组第二版训练流程，数据来自项目的 `v1_official`。`records/outputs/` 仅保留图 4 所需的早期选模对照。要在新目录重建结果表、清单和五张图，先安装 NumPy 与 Matplotlib，然后运行以下命令。

```bash
WORK=$(mktemp -d)
cp build_v2_summary_and_figures.py "$WORK/"
cp -R records/outputs records/outputs_v2 "$WORK/"
python "$WORK/build_v2_summary_and_figures.py"
echo "$WORK"
```

## 环境与 Part 3 接口

原始训练使用 Windows、Python 3.11.18、Keras 3.15.1、PyTorch 2.12.1+cu130、CUDA 13.0 和 RTX 5070。以下为 CUDA 13.0 示例。仅测试推理时可改装适配平台的 CPU 版 PyTorch。Matplotlib 版本对应本次出图环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

全部 31 个 Part 2 模型权重（v2 全部 24 个检查点，含 Part 3 交接清单中的 21 个模型与 3 个 seed 42 筛选检查点，另含 v1 对比基线 7 个检查点）现已直接归档在 `part2/records/` 下，无需单独解压外部交接包即可运行模型结构与分段验证（也可继续将 `HANDOFF` 指向解压后的外部交接目录）：

```bash
HANDOFF="$PWD/records"
python audit_results.py "$HANDOFF"
SCRIPT="$PWD/verify_stages.py"
(cd "$HANDOFF" && python "$SCRIPT")
```

- 三种训练集 baseline、physics、diffusion 各含无丢弃和验证集选定的组丢弃模型，种子均为 42、43、44。另有三个 physics_compound 消融模型，共 21 个。
- 使用标准化 `X`，从磁盘上的 [N, 18, 128] 转为 float32 的 [N, 128, 18]。腕、胸、踝依次对应 `0:6`、`6:12`、`12:18`。三个出口各输出 12 类概率，类别顺序见 [元数据](records/meta.json)。分段点为 `block1_pool` 和 `block2_pool`，示例见 [verify_stages.py](verify_stages.py)。
- 在 S101 上确定路由阈值。比较不同路由策略时固定模型、种子和测试输入。macOS CPU（Keras 3.15.1、PyTorch 2.12.0）复核 clean 验证集时，63 项出口 Macro-F1 中有 62 项与归档值相差不超过 1e-7。physics_compound 的 seed 42、出口 3 得到 0.843864，CUDA 归档为 0.844416。表格保留原始结果。

## 从数据重新训练

按[项目说明](../README.md#下载项目与数据)准备数据，或将已有官方数据包的 `data/processed/v1_official` 放在仓库对应目录。该目录应包含 `meta.json` 和 23 个 NPZ 文件，详见[数据接口](../DATA_USAGE.md)。训练使用 S103–S107 和 S109 的真实数据及相应增强版本，S101 用于验证，S102 和 S108 用于测试。

以下命令会启动完整训练。默认 30 轮、批量 64，从索引为 5 的轮次起按验证损失选取检查点。三组主实验用 seed 42 在三档验证集传感器故障上按出口 3 的平均 Macro-F1 选择组丢弃概率。每次使用新目录，避免复用已有检查点。

```bash
set -e
export KERAS_BACKEND=torch
DATA="$PWD/../data/processed/v1_official"
RUN=$(mktemp -d)
cp build_v2_summary_and_figures.py "$RUN/"
cp -R records/outputs "$RUN/"
for s in baseline physics diffusion; do
  dest="$RUN/outputs_v2/$s"
  mkdir -p "$dest"
  python train_part2.py --data-dir "$DATA" --train-split "$s" --output-dir "$dest" > "$dest/train.log" 2>&1
  python evaluate_diagnostics.py --data-dir "$DATA" --output-dir "$dest" --include-rf
done
dest="$RUN/outputs_v2/physics_compound"
mkdir -p "$dest"
python train_part2.py --data-dir "$DATA" --output-dir "$dest" --train-split physics \
  --fixed-dropout 0.65 --noise-jitter-std 0.30 --skip-baseline-cnn --skip-rf > "$dest/train.log" 2>&1
python evaluate_diagnostics.py --data-dir "$DATA" --output-dir "$dest"
python "$RUN/build_v2_summary_and_figures.py"
echo "$RUN"
```
