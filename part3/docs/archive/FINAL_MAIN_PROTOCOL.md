# E1–E9 最终主实验执行协议

本轮得到用户明确授权后执行；不再校准、选模型或调整阈值。原 `outputs/s101_calibration_v2` 逐文件哈希在执行前保存，结束时再次逐一核对。`configs/final_test_authorized.json` 是冻结计划的独立副本，**唯一字段差异是 final_test_authorized=false→true**；原文件、已选策略、模型、搜索空间和十种评价条件不变。副本中的旧 freeze.content_sha256 标识原始冻结计划；授权副本自己的文件哈希另外记录于 start_manifest。

## 固定主矩阵与数据

| 实验编号 | 训练数据版本 | 策略 |
|---|---|---|
| E1 / E2 / E3 | Baseline | Full / Confidence-only / Quality-aware |
| E4 / E5 / E6 | Physics | Full / Confidence-only / Quality-aware |
| E7 / E8 / E9 | Diffusion | Full / Confidence-only / Quality-aware |

每组使用 p000 的 seeds42/43/44，固定加载九个已验收 checkpoint。同一模型的三策略使用同一个适配器及权重对象，不复制三套独立网络。仅用 Part1 已验收的 S102/S108 test clean、Gaussian noise/missing burst/sensor failure 的 mild/mid/severe，共十条件，每条件4,064个配对窗口。数据文件、通道/标签/归一化契约和异常实例哈希沿用冻结计划，不重新生成异常。

全部窗口分别计算三策略 Accuracy、固定12类 Macro-F1（缺失类为0）、模型MACs和出口比例，共 **1,097,280 条策略—条件—窗口预测**。同时输出合并被试主口径及S102、S108单独诊断。真实类别、被试、异常类型和等级只在推理完成后用于分组评价，不输入Router；质量仅来自有限标准化X及模型概率，不读取包内缺失/注入mask，不重复标准化。

## 全量性能与配对计时分开

原执行器对全部窗口五轮单样本计时会执行超过五百万次调用。本轮采用用户允许的固定配对计时子集；全量识别评估不缩减。

全量识别使用新增 `final_bulk.predict_bulk` 的 batch128活跃行筛选：每个batch仅执行一次B1；达到Exit1的行立即移除，仅剩余的中间特征进入B2；达到Exit2的行再移除，仅余特征进入B3/H3。Full跳过H1/H2。使用原共享适配器及原 `decide`，不是先计算全部出口后离线路由；不把batch运行时间除以样本数当延迟。

为防止不同batch尺寸下数值边界影响，提前规定 epsilon=1e-5：遇到近似argmax并列、置信度门槛或熵门槛边界，该策略/窗口用原Batch=1引擎复查并保存其路径。诊断复查开销不当作部署模型路径MACs，复查及修正数量另列。所有计时样本的Batch=1预测、出口及MACs必须与全量结果一致，否则停止并保留失败记录，不修改策略。

计时名单在任何测试模型执行之前生成并保存至 `configs/final_measurement.json`：

- 固定随机种子20261224，按排序后的稳定source ID抽样，无放回取S102的32个及S108的32个源窗口，共64个。
- 同一64个源窗口贯穿十种异常条件、九个模型及三策略；不依赖真实类别、预测或异常强度选择。
- 既有 `.venv-keras-torch`，CPU、torch单线程、确定性算子、batch=1、无验收层观测器；不安装依赖，不更改系统电源设置。
- 每模型先对全部骨干/头预热50次，再每个真实策略预热50次，使用S101验证窗口；预热不进入结果。
- 原冻结测量设置保持五轮、schedule_seed=42。每条件每轮将64个窗口随机排序，同一窗口三策略随机交错。共 **86,400 次实际计时调用**。
- 计时包含现有引擎的输入检查、实际骨干/分类头、预测统计、质量提取、策略决策和同步。磁盘/模型加载/预先归一化/结果记录构造与CSV写入不计入。`router_ms`只计decide决策函数；质量提取另记quality_ms；预测置信度/熵统计仍包含在总延迟。
- 每轮报告Mean、P50、P95（linear分位数）及Router/Quality平均开销。五轮内先平均，再在三个训练种子间计算均值和样本标准差。平均轮次P95不等于混合全部记录的P95。

这64个计时窗口在被试间等权，**不是按全量测试被试占比加权**，也不是全量测试集延迟。输出分被试计时便于核对，尾延迟存在抽样与系统噪声，不能当作真实部署硬件结论。

## 结果与比较规则

每条件、每种子、每策略和被试分组保存原始指标。十条件等权先在单个训练种子内汇总，再跨三个种子平均/样本标准差；不把计时重复、异常版本或训练种子当作更多独立测试被试。

以同模型同条件的Full为基线，保存绝对F1变化、模型MAC节省率、实际延迟差及节省率；负的节省率表示更慢。MAC只计神经网络已选执行路径，包含实际沿途分类头，Full不含H1/H2。传感器质量和控制器开销不伪装成模型MACs。

所有F1下降超过0.01的测试条件原样列出，区分合并被试主口径与分被试诊断。不返回S101重选策略，不以测试结果改门槛。

Quality与Confidence的不同预测/退出位置逐窗口配对统计。依据已冻结配置区分信号代理、预测熵和无附加门槛；门槛存在但不改变路径不视为有效。策略也可能使用不同置信度阈值，因此不是严格因果消融。尤其Diffusion seed43只有预测熵门控，不能将其变化归因于传感器质量。

## 命令与产物

项目根目录PowerShell（准备文件本次已生成，拒绝覆盖）：

```powershell
part3/.venv/Scripts/python.exe part3/scripts/final_main.py --prepare
part3/.venv-keras-torch/Scripts/python.exe -u part3/scripts/final_main.py --output part3/outputs/final_main_v1
part3/.venv-keras-torch/Scripts/python.exe part3/scripts/summarize_final.py --run part3/outputs/final_main_v1 --output part3/outputs/final_main_v1_analysis
```

重跑需新结果目录，不能覆盖历史。执行目录每模型保存predictions.csv、30份预测NPZ及timing_samples.csv；合并保存metrics.csv/json、timing_rounds.csv/json、prediction_exit_differences.json、execution_diagnostics.json、环境/协议/源码清单。全部模型、哈希、在线一致性检查通过后才写COMPLETE；异常时保留FAILED和已有文件。

派生分析目录保存逐模型条件、逐种子、跨种子条件与总汇总、F1超限清单、Quality差异分析、正式FINAL_RESULTS.md，及performance_compute、robustness、latency、exit_distribution四类图。绘图只读取已完成且哈希匹配的真实结果。

## 测试与历史记录

原141项保留，本轮新增6项普通CPU（五类路线及混合批特征筛选）和1项真实Keras框架验证，共 **148项最终通过，无跳过**：105普通 + 13框架 + 24权重/接入 + 5真实数据 + 1S101冻结审计。真实新测试实际调用共享Keras阶段并观察输入批大小，与Batch=1预测/出口/MAC比较。首轮新框架用例因未将随机模型精确概率并列触发的数值复查计入调用次数而失败；只修正测试计数假设后通过，原XML/JSON保留，不隐藏首次失败。原框架、引擎和冻结源文件未改动。

最终执行完成后停止，不运行Group Dropout/Compound补充研究、不训练、不调参、不修改上游或组员代码、不push。
