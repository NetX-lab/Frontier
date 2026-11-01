# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Recovery preparation and startup complete; both current-seeded initializers run concurrently with80 observed seed hits per case and zero refits. |
| 2026-11-01 | Current cache and analyzer recovery decision are accepted; prepare one same-cap seeded attempt, correcting the invalid group-count forecast. |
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

**汇总：** PASS17｜BLOCKED3 / FAILED1｜TODO1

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
| 当前缓存核验/恢复决定 | PASS | 286文件验证通过；analyzer确认实际18/14组，选择一次相同上限的seeded恢复 |
| 新入口验证与恢复启动 | PASS | 准备16/16；主会话preflight通过；两案真实启动、80 seed hits/案 |
| seeded normal completion | TODO | 两案RUNNING；143 seeds/案，等待真实exit及当前cache/pair验收 |
| actual position coverage | BLOCKED | 执行等待对应 normal init 通过；observer 合同已确认 |
| routing review | BLOCKED | 等actual coverage |
| clean G/E | BLOCKED | 等routing review |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 前次恢复决定checkpoint至今｜**当前前沿：** H32恢复终态验收 ‖ H64恢复终态验收

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1工具打磨 | CLEAR | 当前provenance修正和16项检查已用于真实启动；验证后停止扩展harness |
| D2细节反复重试 | CLEAR | 原失败已消费，当前143 seeds有效；历史warm完成支持一次不同于cold的恢复，无自动第三次 |
| D3支线问题修补 | CLEAR | 已否定立即修改core的必要性，重复CSV读取未作为新支线修复 |
| D4可并行任务停滞 | CLEAR | H32/H64已并行运行，各案独立通过即可解锁对应observer |
| D5超范围镀金 | CLEAR | 源码、冻结配置和准入范围未改变 |
| D6分析空转 | CLEAR | 决定已落到实际运行；已观察到80次真实缓存复用/案 |
| D7路线违背 | CLEAR | observer 等待 normal 验收；拒绝行和 routing/G-E 门槛保留 |

**文档检查：** S1–S6 均未发现当前明显缺陷。plan/progress/handoff已同步新root和实际PID，原exit124与历史快照保留；requirements D31.11和ticket10验收范围未变。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 并行消费H32/H64原恢复进程的退出通知 → 完成标志：实际exit0、COMPLETE、双role、zero seeded refits、冻结身份及当前cache/pairs一致；失败保留且不自动第三次。
2. 每案normal验收后执行一次原observer → 完成标志：完整128请求、全部reached groups及29-key dispositions；必需query不支持时保留真实缺口。
3. 覆盖通过后进入analyzer routing review，再执行独立clean G/E验收。

## 4. 最值得关注的 3 点

1. 两路恢复均已真实运行；最初80 calls/案全部seed hit，zero estimator creations/refits，不代表normal COMPLETE。
2. 原cold exit124完整保留；当前仍限7200秒且无自动第三次，不提前承诺完成。
3. 候选29个 keys 恢复不代表实际覆盖；H64拒绝行、未测1/1和后续门槛继续保留。
