# 最终主实验审阅与交付

E1–E9已完成。正式数值、逐种子标准差、P50/P95、Router/Quality开销及全部CSV/JSON见 [自动生成的完整结果](../outputs/final_main_v1_analysis/FINAL_RESULTS.md)。执行规则见 [固定主实验协议](FINAL_MAIN_PROTOCOL.md)。本说明补充结果解读，不改变冻结策略、执行记录或图表数据。

## 覆盖与可复现性

- 九个p000 checkpoint：Baseline / Physics / Diffusion，各seeds42/43/44；九个实验组各包含三个种子，合计27个模型—策略组合。
- S102为2,037个窗口、S108为2,027个窗口，每条件4,064个。十种条件使用相同源窗口与固定异常实例，合计1,097,280条全量策略预测。
- 全量分类用真实条件执行的batch128活跃行筛选；计时用已有Batch=1引擎，无验收观测器。64个预先固定源窗口（每被试32），十条件配对、五轮，共86,400次实际计时，全部预测/出口/MAC与全量结果一致。
- 74次预设数值边界单窗口复查，0次预测/出口修正。诊断耗时没有作为部署延迟；MACs按部署逻辑路径记录。
- 原s101_calibration_v2全目录逐文件哈希核对未变；授权副本仅修改final_test_authorized，原始冻结计划继续保留false作为历史记录。阈值、搜索空间、模型和条件不变。

## 主要发现

1. **Confidence-only降低平均模型MACs，但没有普遍维持测试条件的1pp精度界限。** 三训练版本的MAC节省均值为30.96%、27.61%、29.37%；合并被试口径15/90个模型—条件单元下降超过1个百分点。不能把验证约束写成测试保证。
2. **Quality-aware没有展现稳定的净收益。** 六模型的40,640个条件—窗口实例上，预测和退出位置均与Confidence完全一致。Physics seed43的低方差策略改变770个预测/9,629个出口，F1比Confidence低0.1795个百分点；Diffusion seed42改变527个预测/11,275个出口，F1仅高0.0132个百分点。它们都降低MACs，但平均延迟仍更高。
3. **预测熵贡献单独标注。** Diffusion seed43只有熵门控，改变674个预测/2,319个出口，F1比Confidence低0.2041个百分点，平均延迟更高；这不是传感器质量特征的证据。以上策略的置信度阈值也不同，不能当作仅门控因素的因果消融。
4. **平均延迟和尾延迟不同。** 三训练版本的Confidence配对平均延迟节省为16.95%、7.90%、11.15%，Quality为9.35%、2.49%、6.51%；但Quality在九模型上均比Confidence更慢，且本轮所有自适应组的平均轮P95均高于Full。平均MACs降低不意味着尾延迟改善。
5. **训练版本间结果只描述本轮checkpoint与划分。** Full的十条件平均F1为Baseline47.104%、Physics55.123%、Diffusion46.848%，不是对其他训练/划分/被试的泛化保证，不据此再选模型或回调参数。

## 所有被试上的F1超限

每行分母90 = 九个模型×十条件。ΔF1是相对同模型同条件Full的绝对变化；表中最坏值单位为百分点。分被试结果不能被合并指标替代。

| 评价口径 | 策略 | 下降>0.01单元数 | 最坏ΔF1 pp | 对应模型 / 条件 |
|---|---|---:|---:|---|
| S102+S108合并 | Confidence | 15/90 | −2.7992 | diffusion seed43 / sensor_failure_mid |
| S102+S108合并 | Quality | 17/90 | −3.2816 | diffusion seed43 / sensor_failure_severe |
| S102 | Confidence | 9/90 | −4.2192 | physics seed44 / sensor_failure_severe |
| S102 | Quality | 15/90 | −4.2192 | physics seed44 / sensor_failure_severe |
| S108 | Confidence | 28/90 | −4.1691 | diffusion seed43 / sensor_failure_mid |
| S108 | Quality | 30/90 | −4.5685 | diffusion seed43 / sensor_failure_severe |

[完整超限CSV](../outputs/final_main_v1_analysis/test_f1_drop_over_001.csv)保留114条合并/分被试记录；不同评价口径可能来自相同窗口，不能把这些行相加当成114个独立条件或错误样本。测试结果没有触发重新校准、阈值调整或模型筛选。

## 延迟稳定性限制

观察到明显非平稳：Baseline seed42的Full为22.9837 ms，Baseline seed43/44分别5.6391/5.6313 ms，其余同架构模型大约5.6 ms。Baseline seed42的Quality提取平均1.9727 ms，其余模型约0.35 ms。线程数、设备、预热和推理代码一致，但电源、CPU频率及后台负载没有独立监测/控制，原因未单独诊断。

因此保留全部原始记录和跨seed标准差，不将首模型重新定义为“预热”，不剔除慢轮次，不重跑挑选更快数据。**不把训练版本间Full绝对延迟的差别解释为增强方法或架构带来的加速**。本轮配对比例可以描述所测子集的观测，不能给出稳定部署加速或显著性结论。主表节省率是每seed/条件配对比例的平均，通常不等于对总均值再取比值。

计时子集在两被试间等权，与全量2,037/2,027样本权重不完全相同；P50/P95先按每轮64样本计算再平均。尾延迟存在抽样不确定性。MACs来自全量路线，不来自计时子集，报告清楚区分二者。

## 运行环境与验收

Windows11（记录版本10.0.26200）、Intel Core i9-14900HX（32逻辑处理器，CPU品牌在运行后只读核对）、torch单线程，独立 `part3/.venv-keras-torch`。Python3.12.7、Keras3.15.1、torch2.14.1+cpu、NumPy1.26.4；无GPU参与，无新增依赖、WSL2或base修改。完整包版本、CPU标识、代码版本、授权/数据/模型哈希见 [start_manifest](../outputs/final_main_v1/start_manifest.json)。

**149项最终通过，0最终失败、0跳过**：105普通CPU + 13真实框架 + 24权重接入 + 5真实数据 + 1原S101冻结审计 + 1最终执行审计。原141项保留。最终只读审计核验全量预测及逐轮计时、独立重算分类指标/出口/MAC与分位数、验证实际路径日志及控制耗时边界，结果见 [审计JSON](../provenance/final_execution_audit.json)。首轮新框架测试的计数假设失败及修正记录保留，详见执行协议；没有隐藏首次失败或覆盖旧产物。

四张图均已实际打开检查：[计算权衡](../outputs/final_main_v1_analysis/performance_compute.png)、[鲁棒性](../outputs/final_main_v1_analysis/robustness.png)、[延迟](../outputs/final_main_v1_analysis/latency.png)、[出口分布](../outputs/final_main_v1_analysis/exit_distribution.png)。数据量、误差条及计时子集均有标注。

## 本轮新增文件与状态

- `src/adaptivehar_part3/final_bulk.py`：复用原适配器与决定规则的条件批处理，原engine/adapters/policies/quality及冻结模块未改。
- `scripts/final_main.py`、`scripts/summarize_final.py`：授权/固定抽样、执行、汇总与绘图。
- `configs/final_test_authorized.json`、`configs/final_measurement.json`：授权副本与评分前固定的计时名单/哈希。
- `tests/test_final_bulk.py`、`framework_tests/test_final_bulk_real.py`、`final_acceptance_tests/test_completed_main.py`：新正确性/实际框架/最终结果审计。
- `outputs/final_main_v1`、`outputs/final_main_v1_analysis`：正式原始及派生结果；缺少COMPLETE的目录不得视为成功运行。
- 本报告及执行协议、README/实施计划/测试说明更新；所有旧校准、验收、中断记录保留。

主实验完成后停止。未做额外训练、阈值修改、Group Dropout/Compound补充实验、组员/上游代码修改或GitHub push。
