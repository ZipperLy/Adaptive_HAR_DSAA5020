# Part 3 整合待提交检查

状态：已在 `part3-final` 准备并暂存，**尚未创建提交、push 或合并**。本地 main 保留原提交；本分支基于最终复核的远程 main `5167d19e0c5fa2b9b736df2f6157e64f7ceb20ce`，包含已合入的 Part 2。

账号为 `yufeisun-ai`，已通过 GitHub API 确认 Write 权限。仓库本地提交作者/提交者均为 **Yufei Sun <90733708+yufeisun-ai@users.noreply.github.com>**；未修改全局 Git 身份。

## 待提交内容

共 212 个新增文件，全部在 `part3/`；所有 215 个原有组员文件按工作树 SHA256 核对未变。主要分组：

- `src/`、`scripts/`：已验收推理框架、适配、路由、预算、校准、实验与可视化代码，以及仓库路径/存储接入。
- `configs/`、`outputs/s101_calibration_v2/`：原冻结策略、授权与计时协议、逐模型策略和汇总。完整搜索 JSON 以九份无损 gzip 存于 `records/calibration_search/`，使用时恢复到被忽略的原路径并检查原哈希。
- `outputs/final_main_v1/`、`final_main_v1_analysis/`：必要最终指标、逐条件/逐种子汇总、诊断与四类图表。306个大型逐窗口/模型级原始结果文件继续保留在原ZIP，不纳入Git；99个离线缓存亦明确排除，未宣称核验其缺失字节。
- `tests/`、`portability_tests/` 等：功能、框架与接入测试；历史审计源码/证据单独标注。
- `README.md`、`CONTRIBUTIONS.md`、`NOTICE.md`、依赖锁、外部材料哈希清单及原始上游许可。
- `.gitignore`、`.gitattributes`：只作用于 Part 3，排除环境、缓存、数据/权重、ZIP与本机注册表，并保护冻结文件换行字节。

## 检查结果

- 115项软件测试通过，0失败、0跳过；本轮没有重新运行真实神经网络测试或HAR实验。
- 仅由历史结果重建的15个派生文件（含四幅图）全部逐字节一致。
- 70个外部/内部材料哈希定位通过；不执行模型推理。
- 未发现匹配规则的GitHub令牌、私钥、AWS访问密钥或明文认证密钥。
- 所有待提交文件小于10 MiB；最大为 `part3/records/calibration_search/diffusion_seed43_p000.json.gz`（4,631,938字节）。
- 历史配置和审计证据保留原机器路径定位字段以维护冻结哈希；运行通过SHA256注册表定位，不依赖这些路径。这些字段属于已说明的历史元数据，非认证凭据。

英文复现说明见 `README.md`，详细核对见 `provenance/INTEGRATION_CHECKS.json`。下一步应由用户审阅后明确授权提交/push；本次不会执行。
