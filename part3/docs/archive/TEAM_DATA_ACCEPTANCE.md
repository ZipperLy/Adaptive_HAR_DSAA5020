# Part 1 共享数据验收与只读适配

结论：共享包已下载、安装和完整性复核；v1 的23份NPZ及验证数据适配通过。**未找到正式LiteAttCNN分类权重，九组实验仍未放行。** 没有训练、真实数据阈值搜索、模型预测或测试集识别性能评估。

## 下载、空间与完整性

从共同仓库 commit `3d4f064962116ac07bfa5d0be607912dc0e20803` 根目录，用现有独立解释器运行：

```powershell
# 本次已成功执行，不需要重复下载；不安装Python依赖
..\part3\.venv\Scripts\python.exe -u -B scripts/get_team.py --install
```

实际通过Part3的标准库日志包装器启动同一命令，stdout/stderr写入 `provenance/team_data_install.log`。下载前D盘可用227,035,213,824字节（约227GB），按至少20GiB余量检查后启动。脚本流式合并到单个partial，最后rename，不额外保留24份下载分卷；空间规划仍为分卷/归档/解包及派生副本留余量。

- 完整ZIP：2,693,155,991字节；24卷和全包SHA256全部独立重算通过。全包SHA256为 `45645827799b931cc44b2e4bf865d21c5c58e4070d3a4f021e19e74d39bbb88a`。
- ZIP有222个非目录成员，无重复成员名；全部未压缩成员共5,054,713,099字节。
- 脚本安装85个文件，5,039,930,515字节；逐一核对大小和包内SHA256SUMS通过。包括v1、v2开发交换包及7位开发受试者的原始Protocol数据等配套文件。
- 归档和安装文件合计约7.733GB；复核后D盘仍约219.3GB可用。没有写入base或两个现有环境的依赖。
- 受跟踪的小组代码与原上游工作树保持干净；实际数据位于团队Git忽略目录。

独立验收工具：`scripts/accept_team_data.py`，只做哈希、数组和来源检查。其本次输出目录为 `provenance/team_data_acceptance/`，包含 archive_inventory.json、team_v1_inventory.json、accepted_meta.json。再次运行应使用不存在的新输出目录，避免覆盖历史证据。

## 实际数据清单

| 组别 | 文件 | 实际N | 受试者 |
|---|---|---:|---|
| Baseline训练 | train_baseline_6subj.npz | 9027 | 103、104、105、106、107、109 |
| Physics训练 | train_physics_30subj.npz | 44766 | 上述6人 + 201–224虚拟ID |
| Diffusion训练 | train_diffusion_aug.npz | 45135 | 上述6人 + 301–324合成ID |
| 干净验证 | val_clean.npz | 1932 | 101 |
| 干净测试 | test_clean.npz | 4064 | 102、108 |
| 验证异常 | 3类型×3级别，共9份 | 每份1932 | 101 |
| 测试异常 | 3类型×3级别，共9份 | 每份4064 | 102、108 |

类型为 gaussian_noise、missing_burst、sensor_failure；级别为 mild/mid/severe，具体参数及固定种子在meta中。两套增强文件的前9027行五个字段逐元素等于Baseline，已经包含真实集，不能再次重复拼接。

23份NPZ都具有且仅具有 X、X_raw、y、subject_id、missing_mask 五键：

- X/X_raw：float32 `[N,18,128]`，全部有限；y/subject_id：int64 `[N]`；mask：bool，同信号形状。
- 所有文件均覆盖固定0–11标签，实际计数保存在inventory；对应原PAMAP2 ID为 `[1,2,3,4,5,6,7,12,13,16,17,24]`，不从测试标签重新构建类别映射。
- 通道顺序取meta：wrist/chest/ankle，各acc_xyz后gyro_xyz；50Hz、128窗、64步长。acc16g以m/s²表示，gyro为rad/s。
- X已由真实训练六人统计标准化。仅用Baseline X_raw重算mean/std，与meta一致；所有23份文件 `(X_raw-mean)/std` 与X的最大绝对误差不超过 `3.814697265625e-06`，使用预先固定的rtol=1e-5/atol=1e-4作数值一致性验收。没有用这些检查改任何策略参数。
- X_raw是未标准化的**修复/退化后信号**，不是尚未插值的原始读数；特别是异常文件的X_raw由退化X逆标准化得到。

## 来源、通道和异常配对

两split各10种条件的y和subject_id顺序与本split清洁文件逐元素一致。burst/failure在未标缺失的位置与清洁X逐元素相同；新增failure掩码位置对应标准化零填充。高斯噪声保留原掩码。所有异常mask包含原生缺失标志，没有丢弃它们。

验证与测试的受试者不相交，也与六人真实训练集不相交。异常不是新的独立受试者或独立源窗口；所有级别都指向同一清洁窗口行。固定生成源码没有重排，检查与文件摘要共同确定配对。v1没有原始时间戳/segment字段，因此不能从y/sid相同单独证明任意未知外部包的完整来源。

针对实际验证集额外做了独立原始来源检查：只读取S101的timestamp、activity和18个选定物理列，按活动/时间断点、2倍降采样及128/64窗重建窗口。所有1932窗的插值前非有限值掩码与v1 mask完全一致；原有效位置的物理值与X_raw完全一致；subject/segment/start_50hz/label与v2 val_index.csv完全一致。这验证了验证集的通道顺序、采样、掩码含义及真实窗口索引。

包内只有七位开发用户的原始记录，没有S102/S108原始Protocol及测试逐窗时间索引。本次测试集只核对哈希、shape/dtype、有限值、标签范围/顺序、sid划分、固定异常配对及标准化关系；没有模型输出、Accuracy/F1、质量门槛或策略选择。其精细时间来源仍依赖团队生成链与元数据，不能声称从原始测试记录重新验证过。

## 独立适配器

新增 `src/adaptivehar_part3/team_data.py`，不改原NPZ或已通过的推理核心：

```python
from adaptivehar_part3.team_data import TeamV1Adapter, export_bundle
adapter = TeamV1Adapter(team_v1_directory, verified_inventory_json)
view = adapter.load("val_clean.npz")
bundle = view.bundle                     # X: [N,128,18]，只读
normalization = adapter.normalization    # identity + 固定scaler内容摘要
# 可选：写全新派生NPZ，用于现有Part3实验计划，目标存在即拒绝
spec = export_bundle(bundle, new_destination_npz)
```

保留原标准化X，不额外重算zscore。input_space绑定scaler内容摘要；因此现有model_inputs的二次zscore路径会拒绝。subject_id转为字符串；稳定source_sample_id由split+清洁文件SHA256+行号定义，所有异常共享；sample_id另外包含case身份，仅作日志，不送Router。session_id明确记录为subject_scope_proxy，按受试者保守分组，**不是伪造的真实会话/时间戳**。源身份类型在spec显式说明。

导出默认只写标准Part3必需字段，没有X_observed/valid_mask；包内原mask仅保留为 `view.audit_missing_mask`，不能由导出默认进入控制器。导出到新位置后有新文件SHA，原始来源另存team_source_file。未来模型接入时应采用同一canonical schema/scaler标识，仍须Part2确认。

## 掩码语义与可观测性

实际核验的 `missing_mask=True` 是“缺失”，反向后才是valid；但**语义正确不等于部署时可获得**。

- clean的原生mask确实来自采样前NaN，来源检查已证实。是否在最终部署输入链中仍保留这类遥测，要由真实接口确认。
- burst/failure掩码还包括模拟器事后写入的额外注入标记，不能默认作为主实验Router可见输入，也不从clean文件偷偷读“反事实”mask替代。
- 默认bundle标记quality unavailable，原mask不会自动取反后喂给Router。现有Quality-aware引擎在缺完整质量输入时走预定义保守回退；**当前还不能据此开展有效的质量门控主研究**。
- `observable_signal_quality`可直接从当前标准化后的实际信号计算波动/噪声代理，用于加载与特征正确性检查；缺失率和疑似失效明确返回None，不把填补后全有限误报为真实零缺失。这些诊断并非可直接用于现有完整质量门控的QualityFeatures，不在本次新增信号专用Router。
- 只有另行取得部署在线有效性遥测时，才调用 `view.with_online_mask(valid_mask_ntc, provenance)`。要求标识deployment_telemetry、具体availability_evidence及当前数据文件摘要。代码声明不能代替实际来源证明，不能把同一包的隐藏注入标记复制并改名绕过。此接口只提供扩展入口，本次没有实际部署遥测，也没有启用该模式处理真实数据。
- Router始终不接收y、subject、source/sample ID、case文件名、异常类型/等级或evaluation_only。质量检查中的示例失效比例仅为既有功能配置，未在真实数据上选取/校准。

## 测试与复现

```powershell
# 在part3目录运行。数据验收命令读取测试结构但不推理
.\.venv\Scripts\python.exe -u -B scripts/accept_team_data.py --repo ../Adaptive_HAR_DSAA5020 --output provenance/new_data_acceptance

# 原79项+5项新的小夹具适配测试
.\.venv\Scripts\python.exe -m pytest tests -q

# 5项真实S101验证数据适配测试；缺文件/验收清单会失败，不静默跳过
.\.venv\Scripts\python.exe -m pytest data_acceptance_tests -q

# 保留的12项真实框架/临时夹具回归，不接入本次真实NPZ校准
.\.venv-keras-torch\Scripts\python.exe -m pytest framework_tests -q -W error::UserWarning
```

本阶段总101个不同用例：84项普通CPU、12项既有框架、5项真实数据适配。真实数据测试仅访问验证数据和S101源记录，未调用calibrate/模型/实验执行器。测试集结构检查单独放在验收脚本，避免误认为测试集策略验证。

## ZIP内部模型搜索与缺失清单

全部222个成员中没有 `.keras/.h5/.hdf5/.pt/.pth/.onnx/.tflite/.ckpt` 权重文件，也没有包含checkpoint/saved_model/weights/liteatt/efficienthar字样的成员。**这个共享ZIP没有正式LiteAttCNN分类权重，也没有Diffusion权重**；后者仍只是发布页上的独立资产，本次无需下载。

仍需Part2提交：

1. Baseline / Physics / Diffusion分别对应每个约定seed的完整三出口分类checkpoint（`.keras`或weights+构图函数），不能只给探针/生成器/结果表。
2. 实际层名/出口边界/概率语义、自定义attention/Group Dropout代码、精确Keras/torch版本、加载样例和训练seed。
3. 三模型受控训练设置及Group Dropout开关/详细配置，所用数据/归一化版本与此团队v1 scaler是否一致。
4. 与真实checkpoint对应的完整MACs来源/排除项，以及固定参考输入/三出口概率便于重新验收。
5. 若要用缺失率做主实验Router输入，补充真实部署可观测有效性遥测与可用性证据；否则需要另行明确不依赖隐藏mask的信号质量策略研究范围。

本次只交付数据验收和适配，保留全部旧测试与验收记录。没有正式训练、真实数据阈值校准、测试集性能评估、组员代码改动或GitHub push；完成后停止。
