# 校准与最终对照协议

本轮冻结的具体研究协议见 [S101 校准](S101_CALIBRATION.md) 与 `configs/s101_calibration_plan.json`，优先于下文早期可选设想：三版本 p000、三个训练种子；十条件等权；每条件 Macro-F1 下降不超过0.01；目标为含实际分类头的平均模型MACs；信号可观测代理门控。Quality-aware有更多候选且包含Confidence退化策略，不声称等搜索预算或必然收益。最终测试仍待确认；不把校准缓存用时作为部署延迟。

实验框架现已实现，实际契约、命令、测试和公平计时口径见 [实验框架说明](EXPERIMENT_FRAMEWORK.md)。以下保留研究设计背景；当前实现用Macro-F1逐条件容忍约束，不包含可选Accuracy约束；没有正式数据上的执行结果。实际日志字段以框架说明/输出代码为准，不生成额外合成 quality_score。

## 1. 实验矩阵与公平性

主矩阵为 3 个训练版本 × 3 个推理策略，共 9 组。训练版本为 Baseline、Physics Augmentation、Diffusion Augmentation；每个 checkpoint 在相同 test_clean 和 Part 1 实际交付的每套异常测试条件上运行 Full、Confidence-only、Quality-aware Adaptive。

三个策略共享同一模型权重和骨干。Full 仅执行最终出口所需骨干及 H3；Confidence-only 增加已到达的早期头和置信度路由；Adaptive 进一步增加质量提取与门控。另测原始三头整图只用于一致性/工程诊断，不能将其多算早期头的延迟当作唯一 Full 基线。

所有版本固定评测样本、标签顺序、硬件、线程数、精度、batch size 与计时口径。未收到的 checkpoint 标为 missing，不插入数值。Group Dropout、种子和模型 tier 作为显式维度；不掩盖不同训练设置。

## 2. 验证集与策略冻结

1. Part 1 在增强与分窗前按受试者/完整会话冻结 train/val/test，保留 ID 和时间范围。Part 3 检查源窗口、时间重叠及增强后代跨划分问题；异常验证源不能来自测试受试者/会话。
2. 所有归一化统计来自训练集；质量评分尺度、置信度阈值、质量门槛、回退规则、候选网格与选取目标只使用验证数据确定。
3. 先预注册 `max_accuracy_drop_pp` 和 `max_macro_f1_drop_pp`（相对同一模型 Full，在同一验证条件上比较），参数暂留空待课程目标对齐。以满足约束的候选中最低平均估算 MACs 为主选择规则；同成本时优先更高 Macro-F1，再按固定参数排序打破平局。
4. 若校准目标包含异常鲁棒性，使用独立异常验证集；条件权重和每条件/整体约束在搜索前固定。没有异常验证集时仅校准干净集，并在报告中明确限制，不借异常测试集补调。
5. 两类早退策略使用相同阈值网格与预算。Adaptive 搜索空间包含禁用质量门控的候选；可行集为空时回退 Full 并记录原因，不放宽测试要求。
6. 验证集可一次缓存三出口概率进行离线选择；必须与在线规则一致，并用 staged 验证复查。校准缓存不参与正式延迟统计。
7. 保存所有验证候选及分数、选中理由、配置哈希、模型/划分哈希与时间；测试入口只接受冻结 policy，禁止在测试入口扫描阈值。

未预设任何已验证阈值（包括上游常用的 0.8）。如启用概率温度校准，应在验证集内再分拟合/策略选择子集，避免新增自由度反复拟合同一子集。模型选择验证集与策略校准集如能独立应单独提供；否则注明共享造成的统计限制。

## 3. 延迟测量

第一版主要报告 batch_size=1 的单窗口在线服务耗时，不包含训练、模型加载、磁盘读取及首次图构建。模型和数据预载入内存。

- 核心指标 `latency_e2e_ms`：从内存中已预处理的窗口进入引擎到最终类别/置信度物化，包含输入到设备、实际阶段、已执行分类头、质量特征、控制分支和所需同步。Full 不计算质量。
- 若使用已存储的归一化 X，明确此前的归一化/插值未计入；若未来评测原始流预处理，另报 `preprocess_ms`，不混用两种入口。
- CPU 用 `perf_counter_ns`。GPU 每个样本计时前等待已有工作结束，返回结果转到主机/使用可验证同步屏障，确保计时结束前 GPU 工作完成；不能只计异步入队。分阶段读回的同步开销属于实际路由。
- 初始化、追踪及预热不计入稳态指标；拟定至少 50 次预热，确保所有可达阶段/头被预热。次数与重复轮数在配置中冻结并记录，不根据测试精度更改。
- 同一模型各策略交错/随机化测量顺序，记录随机种子；拟定 5 轮重复，以测量波动而非挑最快一轮。所有策略使用相同样本 ID 顺序和轮次协议。
- 写文件安排在计时区间外；`logging_ms` 可另报。分项计时作为诊断，可能含额外同步开销，不把其和强行等同 e2e；主要结论用统一 e2e 口径。
- 报告每轮平均、P50/P95（固定 linear 插值法）、样本数及跨轮波动；不把重复轮次当独立样本扩大准确率统计量。吞吐量单列，不由 batch 平均推导逐样本 P95。
- 固定并保存线程数、设备、TensorFlow/Keras、Python、驱动、精度、执行模式、预热数、重复数和电源状态。WSL GPU 与原生 CPU 分表，不声称 RTX 结果等同 MCU。

## 4. 计算量定义

主报告估算 MACs，1 MAC = 1 次乘累加；另可报告约 2×MACs 的乘加 FLOPs，但不能把二者混写。Conv1D、SeparableConv1D 的 depthwise/pointwise、投影与 Dense 按实际输入/输出形状计算；注意力内部 Dense/乘法应显式支持。BN/ReLU/GAP/softmax 等非 MAC 操作另列估算或注明排除，自定义未知算子标 partial/unknown，不能默认零。

设 B1/B2/B3 为骨干 MACs，H1/H2/H3 为出口头：

| 路径 | 模型 MACs |
|---|---|
| Full | B1+B2+B3+H3 |
| 早退 Exit 1 | B1+H1 |
| 早退 Exit 2 | B1+H1+B2+H2 |
| 早退 Exit 3 | B1+H1+B2+H2+B3+H3 |

质量/路由 CPU 运算不伪装为神经网络 MACs：记录 `quality_ms/router_ms` 和可解释的额外操作估算字段，e2e 已包含其耗时。MACs 降低不必然降低 wall-clock；两项独立报告。节省量相对同一 checkpoint 的 Full 路径，可为负，不截断负收益。

## 5. 输出与统计

每次运行创建全新 `outputs/<run_id>/`，存在则报错；所有文件从真实执行生成。

| 产物 | 内容 |
|---|---|
| `samples.csv` | 每 sample/策略/轮次的执行和测量记录 |
| `summary.csv` | 按模型、策略、数据条件、轮次聚合 |
| `metrics.json` | Accuracy、Macro-F1、各类/各条件指标与计时分位数 |
| `run_manifest.json` | 输入/权重/策略 SHA256、软件/硬件/种子/参数/时间、上游与 Part 3 版本 |
| `frozen_policy.json` | 所用验证策略的只读副本及校准来源 |
| `figures/` | Accuracy/Macro-F1–MACs 与延迟散点、出口堆叠比例、延迟分布、条件/严重度鲁棒性图 |

`samples.csv` 拟定字段：`run_id, model_id, training_variant, seed, policy_id, policy_sha256, split, condition, severity, sample_id, source_sample_id, repeat_id, y_true, y_pred, exit_id, confidence, decision_reason, executed_stages, executed_heads, quality_available, quality_score, latency_e2e_ms, quality_ms, router_ms, stage1_ms, stage2_ms, stage3_ms, estimated_macs, cost_coverage, status`。

未执行阶段的延迟为 null、执行计数为 0，不记录为实测 0ms；部分成本估算需显式标明。异常 type/severity 和 y_true 只由评测器在推理完成后关联到记录。输入格式错误应拒绝评测并报告，不能静默丢弃困难样本；质量不可用属于预定义回退路径。

Accuracy 与 Macro-F1 统一使用 [0,1]；百分比仅在展示层转换并注明。Macro-F1 用固定全部 K 类、`zero_division=0`；每条件输出类别 support。出口比例和平均/P95 从原始记录重算；各轮确定性预测差异需诊断。配对模型/策略比较按 sample_id 对齐；若估计置信区间，优先按受试者/会话做配对 bootstrap，注明小受试者数的限制。当前不生成结果 CSV、结果 JSON 或效果图。
