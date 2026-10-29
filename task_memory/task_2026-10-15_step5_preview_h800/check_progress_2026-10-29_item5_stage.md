# D31 Item 5 stage checkpoint

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | DP4 phase milestone complete; correct stale Running status and continue only the measured operator gap. |
| 2026-10-29 | Recheck after the complete-forward review correction; retain the native dependency and stop tooling expansion. |
| 2026-10-29 | Check the resumed route through the verified analyzer review correction. |

## 1. 规划完成情况

**汇总：** PASS 8｜BLOCKED/FAILED/SKIPPED 1｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D、F | PASS | 既有主线记录和 native/operator reports；本轮未重跑。 |
| E/G 30% prerequisite | PASS | 2026-10-29 w01 report，E/G 已完成。 |
| Item 1 workflow | PASS | 2acbf30a。 |
| Item 2a collectives | PASS | b3fa995a。 |
| Item 3 DP4 host term | PASS | 已采纳的 DP4 profile；DP2 acceptance 另行暂缓。 |
| Item 4 queue depth 2 | PASS | w01_q2 结果支持保留。 |
| Item 4 原 dummy cadence | FAILED | G TTFT +44.9%，未采纳。 |
| Item 5 native 执行 | PASS | exp-1029-175619-544883 全部 Succeeded；正式请求384/384，96份trace。 |
| Item 5 phase 归因 | PASS | 50组完整DP4步；闭合误差<0.007 us，24检查通过、DP2逐字段相同。 |
| Item 5 算子/collective 修正 | TODO | collective/wait与kernel gap缺口已定位；尚无可采纳的修正测量。 |
| Item 4 step 4 | TODO | 按用户顺序等待 Item 5。 |
| Item 2b | TODO | 按用户顺序等待 Item 5/4，合并共用修正。 |
| G 最终 10% gate | TODO | w01_q2 失败 6/14。 |
| E host profile acceptance | TODO | exploratory；用户明确暂缓 on/off。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 原生作业成功至 DP4 phase 归因通过｜**当前前沿：** Item 5 算子/collective 修正设计

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用 canonical_stage；新增工作仅准备请求的三段窗口及 DP4 归因；完整性回归通过后停止扩展工具，仅提取四个已有步骤的对照数据。 |
| D2 细节反复重试 | CLEAR | 两窗口60 s超时后测得95% phase分析耗时在重复分类；一次针对性修正后均在35 s内完成，无重复GPU作业。 |
| D3 支线问题修补 | CLEAR | 六个暂缓事项未动。 |
| D4 可并行任务停滞 | CLEAR | 用户明确规定 Item 5→4→2b；GPU 只能一项64卡作业。 |
| D5 超范围镀金 | CLEAR | 无新增模拟能力或预测方法。 |
| D6 分析空转 | CLEAR | stage 和 DP4 分析器已验证，唯一作业成功；已有 Frontier 对照已保存，进入真实 DP4 归因，没有进入后续 item 或重复分析已完成内容。 |
| D7 路线违背 | CLEAR | 沿用 D31.10，诊断结果不进入预测。 |

**文档检查：** S5：plan/summary/handoff仍写Running，与terminal receipt矛盾；本轮已改为Succeeded及phase结果。S1–S4、S6未发现明显缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan.md、summary.md、handoff_prompt.md当前状态：原生作业改为Succeeded，下一步改为phase归因及修正；已执行（可直接执行）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Item 5：review算子/collective修正设计；完成标志为可由独立op profiling验证的具体假设和方案，不能从phase缺口直接填价格。
2. 必要的collective或operator测量、实现和77/77验证；重跑G，以clean native reference的10% gate评价。
3. Item 4 step 4，再Item 2b；用户明确要求串行，共用修正只做一次。

**暂缓事项：** DP2 on/off、late-join fixture、7个 selector 失败、FP8 warning、PREFILL output host time、simulator wall time → 保留在 plan.md 的既有暂缓记录。

## 4. 最值得关注的 3 点

1. 原生作业已成功，现有50组完整DP4步足以定位缺口；不要重复提交。
2. G仍失败6/14；新测量仅诊断，E仍为exploratory。
3. DP collective/wait与kernel gaps偏低，同时routed/TP偏高；不能只用group-min统计降价，也不能把残差写入整步表。
