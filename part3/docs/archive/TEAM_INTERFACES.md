# 组员交付文件与接口草案 v0.1

此规范是待小组对齐的交付建议；不是已实现的加载器。用 manifest 兼容路径差异，保持原始交付文件只读，不要求组员重写成 Part 3 的目录。

实验框架更新：已实现的v1接入契约见 [实验框架说明](EXPERIMENT_FRAMEWORK.md) 与 `configs/experiment_plan.template.json`，本文早期草案的键名不一定直接可运行。当前必须接收：三variant×各seed的完整.keras/weights、精确keras/torch版本、自定义层注册/可选适配工厂、明确Group Dropout配置、完整MACs来源与排除项；验证/测试NPZ及固定异常实例、通道/类别顺序、源窗口/受试者/会话ID、修复前观测/原掩码、仅训练拟合的归一化统计。还需在测试前固定Macro-F1容忍值、验证条件权重和搜索空间。缺文件时明确拒绝，不伪造正式结果。

## 1. Part 1 必需交付

| 文件/内容 | 最低要求 |
|---|---|
| `dataset_manifest.json` | 数据版本、文件路径与 SHA256、原始来源、预处理版本、窗口/步长/采样率、单位、通道顺序、标签表、划分方式 |
| `val_clean.npz`, `test_clean.npz` | 相同规范的输入与元信息，先冻结划分再增强；不得含训练窗口或其增强后代 |
| 异常验证/测试文件 | 缺失传感器组、噪声、饱和等实际构建的条件/严重度；按干净样本 ID 配对；独立校准与测试源样本 |
| `normalization.npz` 或等价文件 | 仅训练集拟合的逐通道 mean/std、epsilon、归一化顺序、适用模型/数据版本；若三训练版本不同须分别提供 |
| `channels.json`, `label_map.json` | 通道名称、单位、hand/chest/ankle 分组、原始 activity ID → 连续类别索引，固定所有模型一致 |
| `split_manifest.csv` | sample_id、subject_id、session_id、原始起止时间或行号、split、parent_sample_id；足够检查重叠和增强后代泄漏 |
| 预处理说明/脚本 | NaN/Inf、全缺失、插值、滤波/降采样、标签投票、过渡类处理、异常注入在归一化前后的顺序与随机种子 |

Part 3 不需要物理/Diffusion 训练样本本体即可做推理，但需要各版本训练数据的版本/哈希、来源及划分证明；训练样本和生成器交付给 Part 2。所有主对照必须共享相同物理测试窗口；若模型归一化不同，可从同一物理窗口按各自训练统计转换，不能更换评测对象。

### 数组建议

| 键 | 类型/shape | 约定 |
|---|---|---|
| `X` | float32 `[N,T,C]` | 有限值、模型输入，声明是否已标准化，禁止重复标准化 |
| `y` | int64 `[N]` | `[0,K)` 的固定类别；不传给 Router |
| `sample_id` | Unicode `[N]` | 全局稳定唯一，不使用 object/pickle |
| `subject_id`, `session_id` | Unicode 或整数 `[N]` | 用于划分审计和分组统计 |
| `source_sample_id` | Unicode `[N]` | 异常窗口对应的干净窗口 ID |
| `X_observed` | float32 `[N,T,C]` | 可选但推荐：在线可见的物理量、尚未修复的观测，允许无效点；不能含失效前隐藏干净值 |
| `valid_mask` | bool `[N,T,C]` | 在线能够观测到的有效点；如果预处理会修复缺失则必须保留该信息 |

模型输入不能含 NaN/Inf。质量计算优先用 X_observed 和 valid_mask；如果只能交付已插值 X，必须明确质量可辨识能力受限。异常注入器知道的故障真值只用于分组报告，不得当作实时掩码冒充路由输入。condition/severity、真实标签和原始干净配对窗口均不传入 Router。

上游兼容建议是 T=128、C=18、50Hz。通道为 hand acc_xyz/gyro_xyz、chest acc_xyz/gyro_xyz、ankle acc_xyz/gyro_xyz；这必须经组员确认，不能仅凭 shape 判断顺序。K 从冻结 label_map 读取，不能从测试集临时推导。

## 2. Part 2 必需交付

每个训练版本 Baseline / Physics Augmentation / Diffusion Augmentation 分别提供：

- `model.keras`：含所有三个已联合训练的出口，输出顺序/名字明确为 exit1/exit2/exit3；不只交独立的 `.tflite` 前缀。若只给权重，须另附构图函数、完整架构配置与加载示例。
- `model_manifest.json`：model_id、training_variant、seed、checkpoint SHA256、架构/层名、输入 shape/dtype、输出名及概率/logit 语义、K 与标签映射哈希、预处理版本及统计文件哈希。
- 精确 Python、TensorFlow、Keras 版本及依赖锁；注意力、Group Dropout 自定义层源代码、注册信息和 `get_config`；说明推理时是否停用及如何 `training=False`。
- filters、kernel_sizes、exit_hidden_dims、attention、dropout 等实际参数；如改名提供阶段边界映射，以及所有跨阶段依赖。
- 训练/模型选择用到的数据划分、增强版本、损失权重、Group Dropout 设置、随机种子与 checkpoint 选择依据。模型不应由最终测试表现选择。
- 小型固定输入及对应三出口参考概率（用于兼容验证），不把参考概率当实验结果。

三套主模型应保持相同架构、预算及 Group Dropout 设置，以比较训练数据差异。如果另有 Group Dropout 开/关权重，作为独立实验维度标记；不能把其收益与增强收益混为一个因素。单出口权重不能代替三出口模型，也不能让 Part 3 临时训练早期头。

## 3. Part 3 拟定内部接口

```python
# 以下仅接口说明，无实现。
adapter.stage1(x) -> features1
adapter.head1(features1) -> probs1
adapter.stage2(features1) -> features2
adapter.head2(features2) -> probs2
adapter.stage3(features2) -> probs3

quality.extract(observed_window, valid_mask, channel_metadata) -> QualityFeatures
policy.decide(exit_id, probabilities, quality_features) -> Decision
engine.predict_one(model_input, quality_input, sample_id) -> InferenceRecord
calibrator.fit(validation_bundle, adapter, search_config) -> FrozenPolicy
evaluator.run(test_bundle, adapter, frozen_policy) -> RunArtifacts
```

Decision 包含 exit/continue 和 reason；没有 y_true/condition/severity 参数。模型形状、层名、类别顺序不匹配应在运行前拒绝。暂不要求跨框架转换；若 Part 2 用 PyTorch，先明确其三段/三头接口，再增加适配器，不重训网络。

## 4. 待小组对齐事项

### 预验收补充：优先待接收文件

| 来源 | 文件/接口 | 验收要求 |
|---|---|---|
| Part 2 | backend_manifest.json 与依赖锁 | Python/Keras/torch 精确版本、CPU wheel/设备、dtype、KERAS_BACKEND、JIT 设置；不能只说 Keras 3 |
| Part 2 | 三头 .keras + 构图/加载最小例子 | 同一模型全部出口；compile=False 加载方式；自定义层注册导入；训练/推理路径与非 TensorFlow 后端兼容 |
| Part 2 | 层/边界说明及自定义层源码 | block1_pool、block2_pool、三头输出名/概率语义；是否有跨边界依赖；Group Dropout/attention 必须仅用可用后端操作 |
| Part 2 | 固定输入 + 三出口完整参考向量 | shape/dtype、完整概率、参考平台、容差；用于验收，不提供 HAR 性能证据 |
| Part 1 | 修复前观测 + 原始在线有效性掩码 | 与实际模型窗口/通道/降采样对齐；注明掩码在何时生成，不能用修复后有限值检测重建 |
| Part 1 | 预处理流程与逐通道尺度 | 插值/填补/标准化/过滤/采样的顺序，mean/std/epsilon，单位、采样率；说明质量数组是否已被修复 |

本阶段优先接收以上材料以完成实际 checkpoint 验收；正式验证集/测试集清单要求仍保留，但不会用于此阶段选阈值。共享图视图现已通过 Keras 3.15.1 + torch 2.14.1+cpu 的上游 default/none 随机模型真实验收，不能因此承诺任意序列化/自定义层均可直接加载。Keras 3 + torch 接入应在进程导入 Keras 前选择后端，提供 torch.inference_mode 上下文和正确的主机概率转换；原生 torch 网络还需 eval()。仅 CPU 时 synchronize 可为空，未来 GPU 必须实现同步。

1. 三套模型的精确框架版本与 tier/attention，Group Dropout 是否一致。
2. 受试者/会话划分，验证集是否独立于训练和最终测试；上游默认 test_subjects 是否沿用。
3. 通道顺序、物理单位、标签映射、归一化统计及质量掩码能否导出。
4. 实际异常类型/严重度、异常验证集可用性，以及在线质量信息的可获得性。
5. 课程允许的精度下降约束、主要测量平台和重复种子数量。

这些尚未确定也能先实现调度与契约测试；不能据此生成真实策略参数或最终结论。
