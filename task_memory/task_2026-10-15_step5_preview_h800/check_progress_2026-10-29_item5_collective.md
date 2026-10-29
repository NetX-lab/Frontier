## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Check resumed Item 5 work against D31 mainline. |

**汇总：** PASS 4｜BLOCKED/FAILED/SKIPPED 1｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 已完成前置 A–D/F 和 E 30% gate | PASS | plan.md Current plan，已有 clean references 和实测 profile。 |
| Item 4 queue=2 的验证与采纳 | PASS | w01 报告；cadence 未采纳。 |
| Item 5 native timeline | PASS | 00ac4064，384/384；有效范围为 9–10、12–13。 |
| Item 5 phase attribution | PASS | 50 groups，24 tests，closure <0.007 us。 |
| 15–16 requests native timeline 覆盖 | SKIPPED | 第三窗口失效；先根据两个有效窗口归因。 |
| Item 5 correction design/measurement/G | TODO | 首轮 review 要求修订；source comparison 已完成。 |
| Item 4 step 4 | TODO | 按用户顺序等待 Item 5。 |
| Item 2b 剩余算子修正 | TODO | 与 Item 5 共用修正只做一次。 |
| E/G 最终 10% acceptance | TODO | G 6/14 未过；E exploratory。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 00ac4064 至本次修订设计｜**当前前沿：** Item 5 source alignment、配对测量与 G rerun

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅增加下一次测量所需的 kernel 边界证据；尚未实现。 |
| D2 细节反复重试 | CLEAR | 未重复 GPU 作业；一次 source 检查排除镜像修改假设。 |
| D3 支线问题修补 | CLEAR | 只读 position_routing；未修改该任务。 |
| D4 可并行任务停滞 | CLEAR | 用户要求 Item 5→4→2b；独立 review 与 source 检查并行。 |
| D5 超范围镀金 | CLEAR | 不增加 simulator 接口或整步表。 |
| D6 分析空转 | CLEAR | Review 已产生具体 revision 和可区分原因的实验；之后应执行。 |
| D7 路线违背 | CLEAR | 先 design/review；没有把诊断时间换成价格。 |

**文档检查：** S1–S6 均未发现明显缺陷；历史状态以顶部 dated entries 为准。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 完成修订设计 review，仅实现下一次测量必要的 kernel 边界记录 → 完成标志：focused checks 通过、明确 standalone cost 与 graph 边界的证据范围。
2. 新 stage verify/dry-run 后，经 Pi 测量同一 allocation 的控制和 5→1→5 → 完成标志：正确 native 分支、实际计时、kernel 证据、终态与 CV；结果可以否定假设。
3. 只对已解释且可准入的 operator 生成新表/修正，重跑 G；再继续 Item 4 和剩余 Item 2b。

**暂缓事项：** 用户列出的六项保持暂缓，见 plan.md。

## 4. 最值得关注的 3 点

1. 旧表和 native 的 RING_LL kernel 名称相同；API 名称不同尚不能说明设备价格不同。
2. event 单调用上涨本身不能逐层加价；需把 graph 边界和算子内部成本分开。
3. G 仍未过 10%，下一里程碑必须得到可行动测量和 G rerun，不能继续扩展分析工具。
