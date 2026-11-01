# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Two once-only cold initializers actually start in parallel under accepted caps; keep completion and downstream gates open. |
| 2026-11-01 | Accept frozen final preparation and primary link/SHA/source checks; cold normal init remains pending explicit execution decision. |
| 2026-11-01 | A/B local chains and analyzer numerical admissions complete; correct conditional cache reuse and advance to frozen runtime configuration. |
| 2026-11-01 | Native terminal/324 receipts pass;two CPUcandidate qualification lines start, numerical decision remainsopen. |
| 2026-11-01 | Native CPU recovery and two direct submissions complete; current frontier is real GPU outputs and final KO acceptance. |
| 2026-11-01 | Check route after verified source promotion; retain native pricing and runtime gates. |

## 1. 规划完成情况

**汇总：** PASS13｜BLOCKED3｜TODO1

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
| final runtime配置/keys及正常init | TODO | final准备/decision已接受；两路actualRUNNING、seeds0、7200s/30GiB；completion待真实exit与完整cache证据 |
| actual position coverage | BLOCKED | 等final配置与正常init；local keys不代替完整coverage |
| routing review | BLOCKED | 等actual coverage |
| clean G/E | BLOCKED | 等routing review |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** final配置接受至真实cold启动｜**当前前沿：** 两路cold normalinit实际执行，等待终态

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1工具打磨 | CLEAR | 最小init-only Popen/wait保存真实exit与regularlogs，不串observer；停止其他lifecycle工具扩展 |
| D2细节反复重试 | CLEAR | 不重跑baseline/分析/fit；pathmiss交现有normal init，不强迫命中 |
| D3支线问题修补 | CLEAR | 只清除已有source/rebuild/验证 blocker |
| D4可并行任务停滞 | CLEAR | H32/H64各一次并行实际启动；4creations/3completedcalls与真实PID已记录，不轮询等待 |
| D5超范围镀金 | CLEAR | exact21已验证文件；无额外source改动 |
| D6分析空转 | CLEAR | 决策已落实为两路actualcoldfit；不继续seed/timeout猜测或baseline重跑 |
| D7路线违背 | CLEAR | numerical admission不当fullcoverage；H64拒绝行/未测1/1与下游gates保留 |

**文档检查：** S5：更新本地pipeline和A/B numerical为完成，改正无条件cache reuse断言；不能把它们写成actualcoverage或G/E通过。S1–S4、S6未发现明显缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：同步状态，不改变范围。

**文档更新（先执行）：**
1. plan.md/progress/seam note：写明六候选与A/B数值准入完成、H64一拒绝行保留，cache reuse需精确final配置/indices/identity；actualposition/routing/G-E未通过（已应用）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 最终inputs/options/command与actualkeys检查已接受；冻结保持不动，不能为warm命中改名pkl、改hash或覆写旧inputs。
2. 现有normal init已运行（seeds0）；消费exit通知后记录真实进程终态、完整输出/配对与耗时。7200s不是完成保证，超时保留partial，不盲目续跑。
3. 正常init→complete actualpositioncoverage→analyzer routingreview→cleanG/E。真实必需query超出support才阻断该query/run；不为未证实必需的1/1另开GPU波次。

## 4. 最值得关注的 3 点

1. 六候选和A/B analyzer数值准入均完成；36skips仍是source验证限制，local29keys不等于globalcoverage。
2. allprofilingpaths参与modelhash；新配置会正常miss，需freeze一次，不能为省refit改变既有hash语义。
3. H64 active topk仍拒绝、未测1/1仍拒绝；normalinit/actualcoverage/routing/G-E单独验收，不再采样或重跑已完成项。
