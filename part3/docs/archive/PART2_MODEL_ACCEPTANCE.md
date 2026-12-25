# Part 2 正式权重接入验收与待冻结计划

## 本阶段结论

21个Keras三出口分类模型在现有Part3 CPU环境完成验收。组员verify_stages.py输出21条OK；Part3实际加载器/共享适配器对全部21个模型的完整概率向量、真实层执行、共享权重/特征、S101样本及MACs检查通过。没有重训、真实数据阈值校准或测试集模型评测。

`configs/ready_plan.json` 已包含真实模型/数据文件路径、SHA256和候选搜索设置，**不是已冻结策略，也不是质量主实验放行文件**。缺少部署可观测质量输入的前提尚未解决；calibrate/run命令对此计划会明确拒绝，不会悄悄用注入真值或退化策略生成主结论。

## 解压与审查范围

根目录原ZIP：AdaptiveHAR_Part2_to_Part3_Handoff.zip，22,116,959字节，SHA256 `d0f02544edafb78c52bcebc2d1b181ce2c910796e59fdf0135cc6918535c177a`。解压前核查路径、重复成员与符号链接，独立创建part2_handoff（原先不存在），逐文件exclusive写入。48个成员总未压缩27,906,148字节。原ZIP及解压内容保留，没有覆盖项目。

已审查HANDOFF_README.md、outputs_v2/part3_handoff_manifest.json、四组run_config.json、verify_stages.py及模型序列化结构；没有解析summary_matrix.csv、metrics.csv或selection.json来排序/选择模型，也没有复用它们的测试分数。

| 类别 | Baseline | Physics | Diffusion | 总数 |
|---|---|---|---|---:|
| 主实验p000 | seeds42/43/44 | seeds42/43/44 | seeds42/43/44 | 9 |
| Group Dropout补充 | p030，seeds42/43/44 | p065，seeds42/43/44 | p065，seeds42/43/44 | 9 |
| Physics Compound补充 | — | p065_j030，seeds42/43/44 | — | 3 |

主模型按本次用户建议固定为p000，不依据任何测试表现选择。Group Dropout和Compound只进入补充模型目录，不替换主模型。三组Dropout概率不同，不能将它们直接并入要求受控训练设置相同的主矩阵；后续补充实验应按单训练数据版本做配对，或另明确因素设计。

## 环境与数据对应

验收使用现有 `.venv-keras-torch`：Python3.12.7、Keras3.15.1、torch2.14.1+cpu、NumPy1.26.4，单线程、float32、inference_mode、training=False。组员训练配置为Python3.11.18/Keras3.15.1/torch2.12.1+cu130/NumPy2.4.6；没有强行改成训练环境，运行兼容性由本地实际测试确认，不等于跨设备预测逐位保证。

run_config的v1_official版本、标签0–11顺序、wrist/chest/ankle分组及train/val/test被试划分均与已验收meta一致。三个训练文件的数量、实际subject ID集合分别匹配9027/44766/45135。Compound对应同一Physics数据，noise_jitter_std=.3；普通与Group Dropout的noise_jitter_std=0。上游revision与已固定7f1e073...一致。

组员明确要求已标准化X转NTC，不再标准化；模型加载规格使用现有团队适配器的identity/scaler摘要。真实验证样本取val_clean固定行0、100、500，不从交接分数挑窗口。清单不提供训练时数据文件SHA256，故对应关系是配置/接口与本地数据的一致性，不能独立证明当时训练读取了字节完全相同的文件；本地SHA和训练环境声明均保留在模型目录中。

## 实际验证结果

1. 原脚本从解压目录执行，只载模型与模拟输入、不训练/不读数据集。输出完整保存在 `provenance/part2_verify_stages.log`，21条OK。
2. Part3测试调用生产路径 `model_io.load_keras`，用其实际共享adapter对照**同一个被反序列化的完整模型**。普通/整组置零/卡死模拟输入和三条S101验证窗口，各三个完整概率向量均allclose；本次所有观测的最大绝对误差为0.0（rtol=1e-5、atol=1e-6），不泛化成跨GPU/任意输入保证。
3. 全部模型参数量93836；68个权重/状态对象按身份确认共享；每条路径前后所有权重和BN统计不变。
4. 包装实际40个非输入层的call：先用完整模型校验观察器生效，再清空计数。E1后B2/B3各层0次，E2后B3各层0次，E3所有应访问层1次，Full早期头0次。B1/B2池化输出就是后续卷积和投影收到的同一张量对象。
5. 为避免训练后softmax恰为1使阈值1不能强制续算，执行次数测试使用**测试内强制退出决策**触发E1/E2/E3。这检验引擎路径而非校准策略；Full使用真实Full策略。原有确定性Router用例仍完整保留。
6. 每条路径按真实层kernel/输出shape估算MACs，与独立解析组件profile及引擎累计结果核对。观测时延不作为速度基准。

第一轮21项测试失败于脚手架试图从已经切分的视图重建参考整图，产生Keras节点重名；尚未到达模型输出比较。已改为捕获生产加载器实际返回的原完整模型，不改模型/适配器；首次失败JSON/JUnit保留，最终21项全部通过。不能把这次脚手架问题描述为Part2权重损坏，也不能隐藏失败记录。

## 统一成本

| 组件 | MACs |
|---|---:|
| B1 | 1,576,960 |
| H1 | 2,080 |
| B2 | 857,600 |
| H2 | 7,360 |
| B3+H3（stage3） | 1,678,720 |

| 路径 | MACs |
|---|---:|
| E1 | 1,579,040 |
| E2 | 2,444,000 |
| E3（已访问H1/H2） | 4,122,720 |
| Full（跳过H1/H2） | 4,113,280 |

交接的三个累计数对应前三行早退路径；Full必须减去H1+H2=9440，不能直接套用第三出口累计成本。所有21模型的运行层形状计数均一致。这里是Conv/SeparableConv/Dense乘加估计，排除bias、BN、激活、池化、残差加法、softmax等，质量/决策开销只通过总延迟及分项耗时单独记录，不混写为模型MACs。

## ready_plan与具体候选搜索空间

- 文件：`part3/configs/ready_plan.json`。主表9个p000 checkpoint × 3策略 × seeds42/43/44，相当于每seed九格、合计27个模型策略单元；补充12个模型只列ID，不参与核心执行。
- 20份团队验证/测试数据已写成全新 `artifacts/part2_ready_data` 标准NTC副本（每split10条件），保留原始NPZ；转换测试数据仅作格式/来源准备，没有模型执行或性能指标。
- 候选容忍度：macro_f1_tolerance=.01，即绝对1个百分点。**当前代码要求十个验证条件各自不低于同模型Full减.01**；不是只约束clean，也不是只约束平均F1。旧路线报告偏向clean损失1pp，因此这是更强的候选协议，需在实际校准前确认。
- 候选条件：clean；gaussian_noise/missing_burst/sensor_failure分别mild/mid/severe，共十种，每种权重.1；只由validation数据拟合，test对应条件仅用于未来冻结后评测。
- 置信网格（E1、E2独立）：`[.50,.60,.70,.80,.90,.95,.99,1.00]`，64对。
- Quality候选8组：归一化熵上限.3/.6/.9三组；一阶差分RMS上限1/4两组；二阶差分RMS/sqrt(6)上限.5/2两组；联合波动4且噪声2一组。数值基于标准化信号单位，**未查验证分布、未拟合、未被证明合适**。
- 所有Quality候选关闭缺失率/疑似失效的约束（max_missing_ratio=max_group_missing_ratio=1，block_suspected_failure=false），不建议搜索或启用隐藏缺失标志；quality配置中的失效比例.8只是既有接口占位，不是已校准研究门槛。
- 候选计数：Confidence 64；Quality 8×64=512加64个精确Confidence退化候选，共576；每模型640条搜索记录，另有Full基准。无可行解回退Full，退化原因显式记录。**这些候选未执行，也未生成frozen_policy。**
- 预热50、重复5、batch1、CPU单线程、调度seed42沿用已有公平协议；真正时延测试必须关闭观察器，包含实际启用的质量/决策开销。

### 质量输入尚未放行的原因

当前真实数据bundle有意不暴露X_observed/valid_mask。现有完整质量Router收到quality=None会继续深度，禁用缺失门槛也不会改变这个事实。若现在运行，Quality角色最多选中Confidence退化配置或Full，不能称为有效的质量信息研究。

因此ready_plan状态明确为 model_data_ready/search_proposed/quality_observability_blocked。CLI对该计划的calibrate/run添加前提检查；check可做文件/来源检查。后续有两种独立选择：提供有证据的部署有效性遥测，或另行审查实现只依赖当前可见信号/预测的质量策略，使不可观测缺失指标真正可为unknown并跳过相应门控。**本次没有擅自实现后者或把填补后全有限当真实零缺失**。候选数值不是该前提已经解决的声明。

## 验收命令和产物

```powershell
# 从part2_handoff运行；先在当前shell配置局部KERAS_HOME/MPLCONFIGDIR
..\part3\.venv-keras-torch\Scripts\python.exe -B verify_stages.py

# 从part3运行：现有测试，真实验证数据测试，21权重及3计划前提测试
.\.venv\Scripts\python.exe -m pytest tests data_acceptance_tests -q
.\.venv-keras-torch\Scripts\python.exe -m pytest framework_tests -q -W error::UserWarning
.\.venv-keras-torch\Scripts\python.exe -m pytest handoff_tests -q -W error::UserWarning
.\.venv\Scripts\python.exe scripts/experiment.py check --plan configs/ready_plan.json
```

当前原101项回归通过；新增21个权重用例及3个计划检查，共125个不同用例，最终0跳过/失败。框架测试仍只在临时小夹具上搜索参数，没有接入本次真实数据校准。真实验收数据只含验证样本，不加载测试样本做预测，不解析交接测试指标CSV。

产物：`provenance/part2_model_inventory.json`、`part2_model_inventory.csv`、`part2_actual_adapter_final.json/.xml`、`part2_preserved_cpu_data.xml`、`part2_preserved_framework.xml`和 `configs/ready_plan.json`。旧英文稿中“尚无权重”的段落为当时状态，下一次报告更新可据本次验收修订；本轮不覆盖历史稿件或写入新的识别结论。

本阶段到此停止。不运行真实数据阈值校准、正式测试集实验或GitHub push；尚待确认候选协议和解决质量可观测性，再进入后续研究阶段。
