## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Check verified sequence and sole queued job; correct the stale B admission wording. |
| 2026-10-29 | Check resumed Item 5 work against D31 mainline. |

**汇总：** PASS 5｜BLOCKED/FAILED/SKIPPED 1｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 已完成前置 A–D/F 和 E 30% gate | PASS | plan.md Current plan，已有 clean references 和实测 profile。 |
| Item 4 queue=2 的验证与采纳 | PASS | w01 报告；cadence 未采纳。 |
| Item 5 native timeline | PASS | 00ac4064，384/384；有效范围为 9–10、12–13。 |
| Item 5 phase attribution | PASS | 50 groups，24 tests，closure <0.007 us。 |
| 15–16 requests native timeline 覆盖 | SKIPPED | 第三窗口失效；先根据两个有效窗口归因。 |
| Item 5 诊断设计、必要观察、stage 与提交 | PASS | dde68f92，221 tests，verify/dry-run；唯一作业 exp-1029-193456-740626 已排队。 |
| Item 5 measurement/correction/G | TODO | GPU 等待配额；不据诊断结果自动换价。 |
| Item 4 step 4 | TODO | 按用户顺序等待 Item 5。 |
| Item 2b 剩余算子修正 | TODO | 与 Item 5 共用修正只做一次。 |
| E/G 最终 10% acceptance | TODO | G 6/14 未过；E exploratory。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 上次 collective checkpoint 至 11:35 UTC 提交回执｜**当前前沿：** Item 5 source alignment、配对测量与 G rerun

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 必要观察已完成并停止扩展；verify 后已提交下一次测量。 |
| D2 细节反复重试 | CLEAR | 未重复 GPU 作业；一次 source 检查排除镜像修改假设。 |
| D3 支线问题修补 | CLEAR | 只读 position_routing；未修改该任务。 |
| D4 可并行任务停滞 | CLEAR | 用户要求 Item 5→4→2b；独立 review 与 source 检查并行。 |
| D5 超范围镀金 | CLEAR | 不增加 simulator 接口或整步表。 |
| D6 分析空转 | CLEAR | Proceed review 已落到四段实验和一次实际提交；未重复归因。 |
| D7 路线违背 | CLEAR | 先 design/review；没有把诊断时间换成价格。 |

**文档检查：** S5：plan.md Item 2b B 原先直接要求改用 group-minimum，落后于 Item 5 review 的诊断限定，已改为先验证 DP endpoint/scope/CV。S1–S4/S6 未发现明显缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan.md Item 2b B：与已完成的 Item 5 review 一致，保留 group-minimum 为待验证候选；已直接执行。
2. progress.md、summary.md、handoff_prompt.md：写入已 verify 的 stage 和唯一排队作业；已直接执行。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Pi 监控已提交的 exp-1029-193456-740626，保持 launcher 存活 → 完成标志：四段运行终态、实际 native 分支和测量输出；不重提。
2. 分析控制与 5→1→5 的 timing、CV、kernel 边界 → 完成标志：接受或否定 burst 原因，明确尚缺的价格准入证据。
3. 只对已解释且可准入的 operator 生成新表/修正，重跑 G；再继续 Item 4 和剩余 Item 2b。

**暂缓事项：** 用户列出的六项保持暂缓，见 plan.md。

## 4. 最值得关注的 3 点

1. 旧表和 native 的 RING_LL kernel 名称相同；API 名称不同尚不能说明设备价格不同。
2. event 单调用上涨本身不能逐层加价；需把 graph 边界和算子内部成本分开。
3. G 仍未过 10%，下一里程碑必须得到可行动测量和 G rerun，不能继续扩展分析工具。
