## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Native bounds 复核结束，删除预设新增 queue 上限的路线，继续分项定价。 |
| 2026-10-29 | Join 前置完成，继续 native host 和 dummy 定价分析。 |

**汇总：** PASS 8｜BLOCKED/FAILED/SKIPPED 1｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D/F 前置 | PASS | plan 当前主线已验收。 |
| E 30% gate | PASS | 既有 clean comparison。 |
| Item 3 host profiles | PASS | DP4 已接受；DP2 保持 exploratory。 |
| Item 4 queue=2 | PASS | w01 报告，cadence 未采纳。 |
| Item 5 timeline/phase analysis | PASS | 既有 50 groups。 |
| Item 5 collective/queue diagnostic | PASS | 2076cdb7：无新价格，分支结束。 |
| Item 5 correction/G | TODO | 残差未解决。 |
| Item 4 real join | PASS | 16/16 ×2，17 条 dummy 汇总不变。 |
| Item 4 native host bounds | PASS | 2,976/2,976 独立复核，条件和覆盖限制已记录。 |
| Item 4 112 ms split | TODO | 首个 all-dummy group 已记录，正在核对分项。 |
| Item 4 design/review/实现与 G/E | TODO | 等待归因。 |
| Item 2b | TODO | 用户要求 Item 4 后推进。 |
| E/G 最终 10% gate | TODO | G 6/14 失败；E exploratory。 |
| 六个 deferred 项 | SKIPPED | 用户明确暂缓。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 025621bd 至 native bound 复核｜**当前前沿：** Item 4 dummy component split 和后续 design

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 用户明确要求先修 join；16/16 验证后停止扩展。 |
| D2 细节反复重试 | CLEAR | 全窗口 offset 被实际约束否决后检验短区间假设；不调 offset。 |
| D3 支线问题修补 | CLEAR | 未碰 deferred、其他任务或完成的 queue 诊断。 |
| D4 可并行任务停滞 | CLEAR | Curie 修 join，lead native；Bohr 随后拆 Frontier 112 ms。 |
| D5 超范围镀金 | CLEAR | 仅既有日志恢复，无 simulator/config 扩展。 |
| D6 分析空转 | CLEAR | join 已完成；native 分析已结束，剩余分项核对直接服务 design。 |
| D7 路线违背 | CLEAR | 按既有最新计划进入 Item 4；D31.10 保持。 |

**文档检查：** S5：plan 原先预设需要新增 dummy 上限，native source/观测未支持；已改为按证据决定，并优先拆分定价。其他 S 项无缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan Item 4 step 4：删除预设新增上限的路线，保留测量与验收条件，先检查定价（可直接执行，已完成）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 完成 Frontier priced work / EP waits 核对，区分 all-dummy 与 mixed；native 已完成，不扩大采集。
2. 以 source 和测量写 design；Codex review 后才改 simulator。不得将观测的排队数直接设为容量。
3. 必要回归、77/77 fidelity、clean G/E；G TTFT 优于 w01_q2 且 E 保持原误差范围才采纳。

**暂缓事项：** 六个 deferred 项 → plan.md / progress.md，保持原范围。

## 4. 最值得关注的 3 点

1. 两份旧日志的 real join 均已 16/16；这一前置无需再做。
2. 112 ms 是 stage elapsed，包含等待；定价归因是下一个决定性证据。
3. Native 14 是内部区间有条件的 preceding-pending 最大值，不是容量；4,392 次首尾 launch 未覆盖。
