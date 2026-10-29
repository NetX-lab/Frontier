# D31 Item 5 stage checkpoint

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Recheck after the complete-forward review correction; retain the native dependency and stop tooling expansion. |
| 2026-10-29 | Check the resumed route through the verified analyzer review correction. |

## 1. 规划完成情况

**汇总：** PASS 6｜BLOCKED/FAILED/SKIPPED 1｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D、F | PASS | 既有主线记录和 native/operator reports；本轮未重跑。 |
| E/G 30% prerequisite | PASS | 2026-10-29 w01 report，E/G 已完成。 |
| Item 1 workflow | PASS | 2acbf30a。 |
| Item 2a collectives | PASS | b3fa995a。 |
| Item 3 DP4 host term | PASS | 已采纳的 DP4 profile；DP2 acceptance 另行暂缓。 |
| Item 4 queue depth 2 | PASS | w01_q2 结果支持保留。 |
| Item 4 原 dummy cadence | FAILED | G TTFT +44.9%，未采纳。 |
| Item 5 stage/native/attribution | TODO | 新 stage verify/dry-run 完成，唯一 RJob 已全部 Running；DP4 分析检查24通过，review P2 已关闭，尚无 native 结果。 |
| Item 4 step 4 | TODO | 按用户顺序等待 Item 5。 |
| Item 2b | TODO | 按用户顺序等待 Item 5/4，合并共用修正。 |
| G 最终 10% gate | TODO | w01_q2 失败 6/14。 |
| E host profile acceptance | TODO | exploratory；用户明确暂缓 on/off。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** f111e1c3 handoff 至 d56a049f 与四个已有 Frontier 步骤的 operator 对照提取｜**当前前沿：** Item 5 native DP4 device timeline

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用 canonical_stage；新增工作仅准备请求的三段窗口及 DP4 归因；完整性回归通过后停止扩展工具，仅提取四个已有步骤的对照数据。 |
| D2 细节反复重试 | CLEAR | 一次新 stage build 成功；未提交重复 GPU 作业。 |
| D3 支线问题修补 | CLEAR | 六个暂缓事项未动。 |
| D4 可并行任务停滞 | CLEAR | 用户明确规定 Item 5→4→2b；GPU 只能一项64卡作业。 |
| D5 超范围镀金 | CLEAR | 无新增模拟能力或预测方法。 |
| D6 分析空转 | CLEAR | stage 和 DP4 分析器已验证，唯一作业运行；已有 Frontier 对照已保存，没有进入后续 item 或重复分析已完成内容。 |
| D7 路线违背 | CLEAR | 沿用 D31.10，诊断结果不进入预测。 |

**文档检查：** S1–S6 均未发现新的明显缺陷；历史 ticket 内容由 Current plan — D31 明确取代。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Item 5：确认 Pi 创建的唯一 RJob、资源和 mount，获得三窗口 trace；完成标志为 native terminal/business evidence 和可归因的 DP4 phases。
2. 逐项比较已有 Frontier DP4 curve；发现根因后按 op profiling/collective 输入修正，完成设计 review、验证并重跑 G。
3. Item 4 step 4，再 Item 2b；接受准则维持用户规定。

**暂缓事项：** DP2 on/off、late-join fixture、7个 selector 失败、FP8 warning、PREFILL output host time、simulator wall time → 保留在 plan.md 的既有暂缓记录。

## 4. 最值得关注的 3 点

1. Offline stage PASS 不表示 native 执行或精度通过。
2. G 仍失败 6/14；新 trace 只回答 7–9 ms 缺口的原因。
3. 既有 critpath5 使用 DP2 的 `1-dp` peer 假设；DP4 分析已修正为四个 engine 的 collective group，24 项检查通过，review P2 已关闭；新 trace 的 clock offsets 仍需核对。
