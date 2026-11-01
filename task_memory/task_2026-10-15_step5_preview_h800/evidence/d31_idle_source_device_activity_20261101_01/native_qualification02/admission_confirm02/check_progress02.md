| Date | Modification History |
| --- | --- |
| 2026-11-01 | Check the admission-confirmation route after three failures in the optional saved-artifact reader; stop treating differing receipt layouts as admission requirements. |
| 2026-11-01 | Apply the correction; final saved-artifact check passes and both scoped admission decisions are archived. |

## 1. 规划完成情况

**汇总：** PASS 4｜BLOCKED/FAILED/SKIPPED 0｜TODO 0

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 阅读当前 D31/D31.11、plan/progress、ticket 10 | PASS | requirements.md:110–117、193–197；plan.md:243–245。 |
| 核对两案完整作者证据和适用范围 | PASS | 两案 test_report、candidate summary、拒绝行、schema/cache audit 已读。 |
| 可选保存表格读取核对 | PASS | 修正 reader 后 verification05.json exit0；78 作者文件未变，原错误保留。 |
| 交付两案及合并准入决定 | PASS | summary.md 和 test_report 已写；两案及合并 CONFIRM，未扩大准入范围。 |

## 2. 偏离检测

**结论：** 检测窗口曾偏离：命中 D2；纠正已完成，停止进一步 reader 工作。
**检测窗口：** 本子任务启动至今｜**当前前沿：** 两案数值准入确认和报告

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 重复 reader 修正归入 D2；没有产品工具改动。 |
| D2 细节反复重试 | HIT | verification02/03/04 三次把不同 receipt/identity 格式误当统一必填字段，拖延报告。 |
| D3 支线问题修补 | CLEAR | 未改核心代码或作者产物。 |
| D4 可并行任务停滞 | CLEAR | 用户明确禁止本子任务委派；两案已在同一范围核对。 |
| D5 超范围镀金 | CLEAR | 未扩展 simulator、profiling policy 或候选范围。 |
| D6 分析空转 | CLEAR | 当前交付物就是准入分析；现有证据已得到确定结论。 |
| D7 路线违背 | CLEAR | 无分析/训练/runtime 重跑，无平台或云访问。 |

**文档检查：** S1–S6 均未发现明显缺陷。
**归因：** D2 执行偏离。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：**
- D2：停止逐次猜测 metadata 必填字段；已查看两案实际格式，删除自写 reader 多余的统一字段要求，仅核对保存数值、准入、范围和当前文件哈希。不得要求作者改 receipt 或重跑候选。

**接下去的路线：**
1. 本子任务核对和报告完成，直接交回 primary；不再增加辅助核对或扩大检查范围。
2. Primary 记录 scoped candidate admission：保留 H64 167/168 qualified、143/144 heldout joint，以及两案未测 (1,1) 拒绝。
3. Primary 继续 actual position coverage → routing review → clean G/E；各自用对应实际证据判定，不把局部误差或五个历史 keys 当成完成证据。

## 4. 最值得关注的 3 点

1. 两案训练物理帧全部准入，作者候选与数值核对已完成；不应被辅助 reader 的格式错误卡住。
2. H64 拒绝行仍可查询，但不是 qualified 精度证据；不能把 4.31% 误差改成质量通过。
3. 两案局部 heldout 误差小于 10% 不证明当前 workload 完整覆盖或 clean G/E 通过。
