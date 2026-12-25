# AdaptiveHAR ACM 课程报告（Part 2 已整合完成版）

本目录基于团队 `ACM_v1_原始合稿` 派生构建，保持官方 `acmart` 2.22 的 `sigconf,nonacm` 标准双栏模板、9pt 正文字号与默认页边距/栏间距不变；原始合稿目录 `ACM_v1_原始合稿/` 与此前 19 页详细报告保留不动。

入口：`main.tex`；输出：`main.pdf`。Overleaf 选择 XeLaTeX 编译即可。

## 本版整合内容（v2）

- **作者顺序**：Zhipeng Lai（Part 1）、Jianle Gan（Part 2）、Yufei Sun（Part 3）。
- **Part 2 正式完稿**：替换了原 `sections/part2_author_content.tex` 中的 0.82 栏预留占位框，完整撰写 Section 3（Failure-Resilient Multi-Exit Training），并新增 `tables/part2_results.tex` 与矢量图 `figures/part2_robustness.pdf`。内容涵盖多出口 `LiteAttCNN` 架构与 `val_loss` + `start_from_epoch=5` 检查点稳定化、后 Mixup 传感器组 Dropout（Post-Mixup Sensor-Group Dropout）、三数据池 S101 验证选参、Physics 池噪声权衡及 `Physics Compound` 活跃通道抖动消融、单 IMU 失效（尤其 Ankle=0 崩溃与恢复）与未见 Flatline 故障迁移、多出口鲁棒性分布，以及与 Part 3 冻结推理评测（仅使用 9 个普通 `p000` 检查点、GPU/CPU 10 条件均值口径差异 `<0.005 pp`）的清晰边界说明。
- **全文衔接与一致性**：同步更新 `main.tex`（标题、摘要、移除 `\nocite{embrace}` 并改在正文正式引用）、`sections/introduction.tex`（三模块统一研究问题）以及 `sections/discussion_contributions.tex`（补充 Part 2 局限性与正式贡献说明，移除“Part 2 待补”占位文本）。
- **队友内容保留**：`sections/data.tex`、`sections/inference.tex`、`sections/evaluation.tex`、`tables/main_results.tex` 以及原有图表和 14 条参考文献键保持完整未删改。
