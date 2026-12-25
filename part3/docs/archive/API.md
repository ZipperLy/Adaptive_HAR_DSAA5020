# 第一阶段接口与语义

S101主实验扩展：`QualityConfig(signal_only=True)` 直接提取标准化有限模型窗口的组零值比例、低方差、卡死、相邻不变比例与原有一/二阶变化代理。此模式传入任何 `valid_mask` 都报错；`QualityFeatures.missing_ratio`、各组的 `missing_ratio/suspected_failure` 为 `None`，不会把修复后无NaN等同无缺失。新增组字段仅是信号代理；`PolicyConfig.signal_only` 须与提取模式一致，门槛见 [校准协议](S101_CALIBRATION.md)。执行器对已冻结的 signal-only 配置将实际模型输入 X 作为 observed，不读取独立观测、原始掩码或异常标签。旧遥测模式的默认参数和接口保留。

核心依赖仅 NumPy；导入 `adaptivehar_part3` 不加载任何神经网络后端。测试通过 pytest 的 `pythonpath=src` 导入；演示入口自动加入本地 src。其他项目接入时将本目录安装为包或将 src 加入其 Python 搜索路径。

## 三阶段接口

`contracts.StagedModel` 为结构化 Protocol：

| 成员 | 约定 |
|---|---|
| `input_shape`, `num_classes` | `(T,C)` 与固定 K>=2 |
| `stage1(batch)` | `[1,T,C]` → opaque features1 |
| `head1(features1)` | → `[1,K]` 或 `[K]` 概率 |
| `stage2(features1)` | → opaque features2，不能从原始输入重算 |
| `head2(features2)` | → 概率 |
| `stage3(features2)` | 第三骨干与最终头 → 概率 |
| `inference_context()` | 推理上下文；PyTorch 应传 `torch.inference_mode` 并预先 `model.eval()` |
| `to_numpy(tensor)` | 将已执行出口概率物化到主机；PyTorch 可用 detach/cpu/numpy |
| `synchronize()` | 实际设备同步；CPU 可为空操作，GPU 接入必须提供正确实现 |

`SharedComponentsAdapter` 绑定同一个已加载模型的五个共享 callable，不创建或训练独立网络。`bind_keras_liteattcnn` 可接受已加载模型、匹配版本的 `keras.Model` 工厂和概率转换器，通过 `block1_pool`、`block2_pool` 创建五个共享层/权重的图视图；不重新初始化参数。调用视图时显式 `training=False`。

此 Keras 绑定现已在 **Keras 3.15.1 + torch 2.14.1+cpu、上游随机初始化 default/none 结构**上通过真实图切分、三出口数值、逐层执行、共享权重/特征与状态不变测试，详见 [真实框架验收](REAL_FRAMEWORK_ACCEPTANCE.md)。单输入列表会解包为张量以匹配引擎输入结构。TensorFlow 后端、跨边界残差/自定义 Group Dropout 等结构改变仍需单独适配验收。上游 attention.py 直接使用 TensorFlow 运算，不能据此承诺其自定义注意力可直接运行于 PyTorch 后端。

## 推理入口

```python
engine = InferenceEngine(adapter, policy_config,
                         quality_extractor=extractor,
                         cost_profile=profile)
record = engine.predict_one(model_input, sample_id="stable-id",
                            observed=observed_window, valid_mask=valid_mask)
```

模型输入为有限数值 `[T,C]`，引擎检查并转为 float32，加 batch 维。NaN/Inf 或溢出会拒绝；引擎不插值/不补零。`observed` 是与模型窗口相同形状、可有 NaN/Inf 的当前观测；`valid_mask` 为同形 bool。有效点为 finite(observed) AND mask，不可使用异常生成器隐藏真值。模型实际需要其他 dtype 时应扩展输入契约，第一版仅处理 float32。

所有单窗口状态为局部变量，早退后不会调用下一段。正式神经网络适配器不得在 stage1 隐式计算后续段。模拟实现暴露调用计数和对象引用，测试验证骨干每段至多一次、续算直接接收上段输出。

## 质量与 Router

`QualityConfig.groups` 必须完整、无重复地划分所有通道；真实 PAMAP2 的 18 通道由 Part 1 元数据指定，不硬编码为演示的六通道布局。`channel_scales` 为可选正数向量，用于统一不同物理单位的尺度；若省略，聚合波动保留观测单位，其数值受通道单位影响。

- 缺失率：无效点/总点数，分别计算整体和每组。
- 疑似失效：某组缺失率达到配置门槛；仅为诊断代理，不等同真实故障标签。平坦有效信号不触发此标志。
- 波动：仅在相邻两个点均有效时，计算一阶差分 RMS。
- 噪声代理：仅在连续三个点均有效时，计算二阶差分 RMS / sqrt(6)。运动、尖峰也会影响它，不能将它解释为真实噪声强度。
- 没有有效 pair/triple 时，相应特征为 None；启用了该门控就继续推理，不伪造 0。
- 概率置信度为 max(p)，熵使用自然对数，归一化熵为 H/log(K)。不静默对 logits 做 softmax。

`PolicyConfig` 所有门槛均可配置。Confidence-only 仅使用 E1/E2 置信度；Quality-aware 在置信度合格后依次检查整体/组缺失、疑似失效、可选波动/噪声/熵。缺失率等于最大允许值可通过，置信度等于门槛可退出；疑似失效条件为 `>=`。第三出口无条件结束。`decision_trace` 保留每个访问出口的继续/停止原因。

Router 输入只有 config、exit_id、预测统计和可观察质量；没有 sample_id、真实类别、condition 或 severity。

## 计时与估算预算

`latency_ms` 为实际 `perf_counter_ns` 墙钟时间：开始前同步，计入输入检查/转换、质量提取、后端上下文、实际阶段与头、概率读回、预测统计、Router 与必要同步，截止最终结果物化。磁盘读取、模型加载、上游插值/标准化、MACs 计算和日志序列化不在此区间。

`quality_ms` 和 `router_ms` 均已包含在总延迟中，不可再加到总延迟。未请求质量检测时 quality_ms=0；未执行阶段的 component_ms 为 null。CPU 模拟同步为空；GPU 必须由适配器提供同步，当前没有 GPU 测量。

`CostProfile` 显式提供 stage1/head1/stage2/head2/stage3 的估算 MACs，stage3 含最终头。未知项保留 None，最终 estimated_macs=None，并提供 known_macs_subtotal 与 partial/unknown 标识。模拟网络的矩阵乘法按实际形状解析计数；它不是 LiteAttCNN 的 MACs。ReLU/池化/softmax 等排除项和来源随记录保存。质量和 Router 的耗时计入实际延迟，不混入模型 MACs。

## 输出

`InferenceRecord` 包含样本、策略配置、出口、执行段/头、预测、置信度/熵、质量、决策轨迹、分项/总延迟及成本来源。Full/Confidence 不提取传感器质量，sensor=null，原因明确；它们仍有预测质量统计。

`write_functional_run` 创建新目录，存在则拒绝，输出 CSV/JSON 和醒目标记。CSV 的嵌套对象为 JSON 字符串；JSON 禁止 NaN/Inf。当前聚合按策略及完整配置区分，提供均值、线性插值 P95、出口比例、平均估算 MACs，不输出 Accuracy/Macro-F1。重复 sample_id/policy 会拒绝；多轮正式评测的 repeat_id 和真实评测器留待后续阶段实现。
