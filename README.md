# AdaptiveHAR

DSA5020 小组项目，研究可穿戴传感器缺失和噪声如何影响人体活动识别。数据来自 [UCI PAMAP2](https://doi.org/10.24432/C5NW2H)。仓库包含预处理程序、物理与扩散增强、连续退化模拟、鲁棒特征、实验结果和报告。

[阅读最终 6 页 ACM 报告](reports/acm_final/main.pdf) · [ACM LaTeX 源码](reports/acm_final/main.tex) · [阶段报告 (NeurIPS)](reports/neurips_data/main.pdf) · [实验结果与复现](reports/har_study/README.md) · [数据下载](https://github.com/ZipperLy/Adaptive_HAR_DSAA5020/releases)

## 小组协作

| 工作 | 入口 |
|---|---|
| 训练模型 | [数据接口](DATA_USAGE.md) · [Python API](src/data/data_api.py) · [数据配置](configs/data_config.yaml) |
| Part 2 三出口模型 | [训练和复现](part2/README.md) · [结果表](part2/records/outputs_v2/summary_matrix.csv) · [Part 3 模型清单](part2/records/outputs_v2/part3_handoff_manifest.json) |
| 质量监测、控制器 | [特征说明](reports/har_study/handoff/README.md) · [质量指标实验](reports/har_study/results/quality_loso.csv) |
| 核对论文结果 | [57 份结果表](reports/har_study/results/) · [实验脚本](reports/har_study/) |
| 最终 ACM 课程报告 | [6 页成稿 PDF](reports/acm_final/main.pdf) · [LaTeX 入口](reports/acm_final/main.tex) · [复现与审校记录](reports/acm_final/REPRODUCIBILITY.md) |
| 编辑论文 | [合稿说明](reports/neurips_data/README.md) · [章节文件](reports/neurips_data/sections/) |
| 回顾第一阶段 | [技术手册](PROJECT_HANDBOOK.md) · [进展报告](reports/AdaptiveHAR_Progress_Report.md) |

报告使用 NeurIPS 2026 的 preprint 样式。模型组可编辑第 3.5、4.8 节，控制器组可编辑第 3.6、4.9 节。项目根目录运行以下命令即可编译报告，无需下载数据。

```sh
cd reports/neurips_data
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
```

## 下载项目与数据

使用 Git 和 Python 3.10 或更高版本。下载脚本只依赖 Python 标准库。以下命令从公开的 [v1.0.0 发布页](https://github.com/ZipperLy/Adaptive_HAR_DSAA5020/releases/tag/v1.0.0) 获取项目共享包并安装数据。

```sh
git clone https://github.com/ZipperLy/Adaptive_HAR_DSAA5020.git
cd Adaptive_HAR_DSAA5020
python scripts/get_team.py --install
python -m pip install numpy
python -B check_dev.py
```

完整共享包压缩后约 2.69 GB，分为 24 个文件。脚本按[发布清单](release/team-manifest.json)逐卷校验 SHA-256，合并为 `exports/github/AdaptiveHAR_Team.zip`，再将数据装入对应目录。建议预留约 8 GB 空间。中断后重跑同一命令即可复用已验证分卷。遇到同名但内容不同的数据，脚本会停止并列出冲突路径。

- **只取共享包**　运行 `python scripts/get_team.py`。已有 24 个分卷可追加 `--parts-dir 文件夹路径` 离线合并。
- **只做论文合稿**　直接下载 [Overleaf 源码包](https://github.com/ZipperLy/Adaptive_HAR_DSAA5020/releases/download/v1.0.0/AdaptiveHAR_NeurIPS_2026_LaTeX.zip) 或 [PDF](https://github.com/ZipperLy/Adaptive_HAR_DSAA5020/releases/download/v1.0.0/AdaptiveHAR_Report.pdf)。
- **重新运行数据实验**　安装 `reports/har_study/requirements.txt` 中的分析依赖，参考[中文复现说明](reports/har_study/README.md)。处理好的增强数据已包含在共享包中。需要单独采样时可下载[生成器权重](https://github.com/ZipperLy/Adaptive_HAR_DSAA5020/releases/download/v1.0.0/diffusion_1d_unet.pt) 至 `models/diffusion_1d_unet.pt`。
- **原始记录范围**　共享包仅附开发用七人的 Protocol 记录。完整 v1 评测数据已预处理。若要从零重建 v1，请先从 [PAMAP2](https://doi.org/10.24432/C5NW2H) 获取全部九人的 Protocol 文件，核对 `configs/data_config.yaml` 中的路径。

项目中的早期手册和阶段报告记录了数据开发过程。上面的下载方式和当前实验说明适用于此仓库。会议视频、临时文件和本机设置未放入仓库。

## 数据与验证

统一输入为 50 Hz、18 通道、128 帧的窗口，步长为 64 帧。六位真实训练参与者共有 9,027 个窗口。S101 的 1,932 个窗口供开发验证。S102、S108 的测试文件保留给模型和阈值确定后的最终评测。

- v1 包含真实训练集、物理增强训练集、扩散增强训练集、验证集与测试集。两套增强训练集各自已包含全部真实训练样本。
- v2 提供六组基础特征、两组拼接特征、十一项质量统计，以及十六种连续退化场景。人工注入的真值只用于评分。
- 论文中的固定随机森林用于诊断特征。增强对照只在 S101 上评估。最终网络和早退性能留给对应团队成员测量。

## 研究结果

五位有多个活动类别的训练参与者按人留一，三次随机种子先在每个人内平均。用加速度强度匹配训练掩码后，按活动统计的窗口缺失率平均绝对误差由 28.3 降到 20.1 个百分点。给 Axis90 加入 Hybrid39 后，孤立尖峰下的宏平均 F1 提高 4.55 个百分点，全局白噪声下下降 10.99 个百分点。不同故障下的逐人结果见[配对差异表](reports/har_study/results/feature_contrasts.csv)。

## 数据来源

A. Reiss, [PAMAP2 Physical Activity Monitoring](https://doi.org/10.24432/C5NW2H), UCI Machine Learning Repository, 2012. 数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 共享。原始研究见 [Reiss 与 Stricker，2012](https://doi.org/10.1109/ISWC.2012.13)。衍生数据经过通道筛选、分段、降采样、插值、分窗、标准化、数据增强、模拟退化和特征提取。
