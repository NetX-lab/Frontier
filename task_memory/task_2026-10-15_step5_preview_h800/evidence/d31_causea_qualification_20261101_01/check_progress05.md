# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Both cold attempts terminate at7200s/exit124; shift frontier to parallel cache/cost checks and a concrete recovery decision, with no repeat launch. |
| 2026-11-01 | Adopt analyzer CONFIRM for the unchanged observer after normal acceptance; terminal-check and observer preparations are complete. |
| 2026-11-01 | Terminal acceptance reuse map is complete; current cache evidence still awaits termination and observer analysis remains pending. |
| 2026-11-01 | User-requested continuation confirms the original fits are active; prepare terminal/observer checks and correct the stale handoff. |
| 2026-11-01 | Two once-only cold initializers actually start in parallel under accepted caps; keep completion and downstream gates open. |
| 2026-11-01 | Accept frozen final preparation and primary link/SHA/source checks; cold normal init remains pending explicit execution decision. |
| 2026-11-01 | A/B local chains and analyzer numerical admissions complete; correct conditional cache reuse and advance to frozen runtime configuration. |
| 2026-11-01 | Native terminal/324 receipts pass;two CPUcandidate qualification lines start, numerical decision remainsopen. |
| 2026-11-01 | Native CPU recovery and two direct submissions complete; current frontier is real GPU outputs and final KO acceptance. |
| 2026-11-01 | Check route after verified source promotion; retain native pricing and runtime gates. |

## 1. 规划完成情况

**汇总：** PASS15｜BLOCKED3 / FAILED1｜TODO1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31.11/analyzer方案 | PASS | requirements.md；final CONFIRM |
| R2实现 | PASS | fb55acce |
| 五组KO原分析 | PASS | recovery01确认全部成功，不重跑 |
| cause-B后处理/19keys | PASS | 11命令exit0；712精确R2train行，19/19keys、2058/2058heldouts、126pairs |
| cause-A core修正 | PASS | P1/P2回归及analyzer确认 |
| qualification修正 | PASS | quantize RED2→GREEN2，98 tests |
| source reviews | PASS | 原finding保留、修正完成；新Spec PASS |
| clean verification/代码汇合 | PASS | 345/36、77/519、083f exact21 blobs |
| 完整CE包/提交 | PASS | 324 cells/4dryruns，个人API两作业/本机挂载确认 |
| 完整native输出/receipts | PASS | 两平台/replicaSucceeded；324cells/6480samples/324traces/12SHA通过 |
| 两组A本地资格/keys | PASS | 36/72完整train frames；84/168supported heldouts；10/10former keys |
| B analyzer数值准入 | PASS | CONFIRM；9.090909%witness保留，不改变R2 |
| A analyzer数值准入 | PASS | 双CONFIRM；H64只167/168observations、143/144frames jointly qualified；1/1拒绝保留 |
| final runtime配置/keys | PASS | 六组输入、options、命令、clean604 已冻结；实际抽查 keys miss，seeds=0 |
| 终态验收与 observer 准备 | PASS | 复用检查已核对；analyzer CONFIRM，observer 不需修改 |
| cold normal initialization | FAILED | 两案真实 exit124；258/268 completed calls、各143个缓存文件；进程均结束 |
| 当前缓存核验/恢复决定 | TODO | 缓存审计与耗时分解并行；随后由 primary 与 analyzer 确认下一步 |
| actual position coverage | BLOCKED | 执行等待对应 normal init 通过；observer 合同已确认 |
| routing review | BLOCKED | 等actual coverage |
| clean G/E | BLOCKED | 等routing review |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** `cef0904e` 一次性启动至本次消费真实超时结果｜**当前前沿：** 当前 partial cache 核验 ‖ 耗时归因 → analyzer 恢复决定

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1工具打磨 | CLEAR | 终态/observer 准备已停止；只核验下一步恢复需要的当前文件 |
| D2细节反复重试 | CLEAR | 原两次尝试均已消费；依次检验 preparation/fit/wait 三个耗时假设，没有盲目重跑 |
| D3支线问题修补 | CLEAR | 当前缓存与耗时任务直接处理正常初始化失败，不修复无关代码 |
| D4可并行任务停滞 | CLEAR | 缓存审计与耗时分解并行；primary 核对既有 exact-cache 恢复机制 |
| D5超范围镀金 | CLEAR | 源码、冻结配置和准入范围未改变 |
| D6分析空转 | CLEAR | 真实终态已改为 FAILED；调查限定为是否及如何保留已完成模型继续运行 |
| D7路线违背 | CLEAR | observer 等待 normal 验收；拒绝行和 routing/G-E 门槛保留 |

**文档检查：** S1–S6 均未发现当前明显缺陷。前次 S5 已在 `89c768ae` 修正；本次 plan/progress/handoff 已同步真实 exit124，历史 RUNNING 快照保留。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动；真实失败已同步当前执行记录。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 并行：当前缓存审计 ‖ retained logs/calls 耗时分解 → 完成标志：可恢复文件名单/身份与实际耗时依据明确，失败证据完整保留。
2. Primary 与 analyzer 确认最小恢复方案；冻结原 profiling paths/config、精确文件名及原始证据，不自动增加时限或再次 cold 启动。
3. 每案 normal 验收后执行一次原 observer，核对完整128请求、全部 reached groups 和29-key dispositions，再做 routing review 和 clean G/E；必需 query 超出支持范围时保留实际缺口。

## 4. 最值得关注的 3 点

1. 两路在7200秒均超时；没有 normal COMPLETE，observer 不能启动。
2. 各143个已发布文件仍保留；完整性、实际节省与剩余代价核验决定恢复方式，不能把文件数当完成比例。
3. 候选29个 keys 恢复不代表实际覆盖；H64拒绝行、未测1/1和后续门槛继续保留。
