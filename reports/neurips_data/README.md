# AdaptiveHAR 数据与特征工程报告

这是课程项目英文稿。使用 [NeurIPS 2026 官方模板](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip) 中原样保留的 `neurips_2026.sty`，以 preprint 模式编译。主文件为 `main.tex`。署名暂用 AdaptiveHAR Project Team，合稿时可替换成小组成员的正式署名。当前项目稿没有附会议投稿清单。

## 编译和合稿

把源码 ZIP 整体上传到 Overleaf，指定 pdfLaTeX 和 `main.tex`。本地也可在当前目录连续执行两次以下命令，第二次用于解析交叉引用。

```powershell
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error main.tex
```

参考文献使用 `references.tex` 中的 thebibliography，无需 BibTeX。三张矢量图均在 `figures/`。稿件可独立编译，不需要数据或 Python。

## 留给队友的四个小节

| 当前编号 | 文件 | 预留内容 |
|---|---|---|
| 3.5 | `sections/team_model_method.tex` | EfficientHAR-Lite、传感器组屏蔽、训练方案 |
| 3.6 | `sections/team_controller_method.tex` | 质量感知早退控制器、阈值与预算 |
| 4.8 | `sections/team_model_experiment.tex` | 模型对照、消融与识别结果 |
| 4.9 | `sections/team_controller_experiment.tex` | 退出分布、延时、资源消耗和精度权衡 |

在各文件中保留标题和标签，用正文替换 `\vspace{2\baselineskip}`。加入大段新内容后，把主文件中的 `\draftpagestrue` 改为 `\draftpagesfalse` 即可关闭本稿的分组分页。最后要同步调整摘要、引言、局限和署名。

## 结果的适用范围

第 4 章报告固定随机森林特征诊断及 S101 增强对照。训练受试者内部交叉验证和独立的开发验证要分列。锁定测试数据、神经网络实测精度和早退能耗均未纳入本稿。请在团队完成各自实验后用实测数值补充。主实验代码和 CSV 另见 `reports/har_study/`。
