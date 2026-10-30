**Modification History**

| 日期 | 修改 |
| --- | --- |
| 2026-10-30 | 核对完整H20064原采集、L2形状复用和等待原coverage的实际补测步骤。 |

## 1. 规划完成情况

**汇总：** PASS 20｜BLOCKED/FAILED/SKIPPED 2｜TODO 7

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| A 文档主线重置 | PASS | D31 及已提交记录。 |
| B Frontier 快速 E2E 路径 | PASS | 原验证完成，未重跑。 |
| C H20032 native | PASS | 原 clean 参考完成。 |
| D 首版 H200 profiles | PASS | 原输入已验证，补测另列。 |
| E 最终 H20032 校准 | TODO | w01_q2 仍是探索结果。 |
| F H20064 native | PASS | 原 clean780s 参考完成。 |
| G 最终 H20064 校准 | TODO | 最终10% gate 未关闭。 |
| Item3 host attribution | PASS | 原 DP4 证据已接受。 |
| Item4 join、边界、w02 判定 | PASS | E 否决 cadence，候选已关闭。 |
| Item5 timeline 及归因 | PASS | 原归因完成。 |
| Item5 修正后的 G 接受 | TODO | 等有效算子输入。 |
| Item2b E/L2/A3/D/C 源码与 CPU | PASS | 原 review、77/77、519/519 保留。 |
| Item2b stage04 收取 | PASS | 原2,304 cells 和终态已验证。 |
| Item2b 有限 MoE 数值评估 | PASS | 原336/336支持；BF16最大误差12.6176%保留。 |
| Item2b source-support 能力 | PASS | 原0ee9be6f及 CLI 验证。 |
| Item2b stager/selector 能力 | PASS | 原9723ea6f/b8600b8a已提交。 |
| Item2b H20032 实际输入 | PASS | source02的128 requests和准确tokens。 |
| Item2b H20032 实际缺口检查 | PASS | 原collector完成129,924 queries，支持仍缺失。 |
| Item2b H20064 实际输入 | PASS | 原session26050 exit0，128requests/4,512forwards已收取。 |
| Item2b H20064 实际coverage | TODO | 原唯一collectorPID2759170/child2013904继续；无最终回执。 |
| Item2b H20064 必要stage | TODO | 90070/PID2130621只等待原coverage成功后选择和验证缺口。 |
| Item2b 必要 H20032 stage | PASS | 3套stage、6次原dry run、13,284 planned cells。 |
| Item2b L2 linear stage | PASS | 2套stage、4次原dry run、44 planned rows。 |
| Item2b H20032 MoE 实测 | BLOCKED | Pi当前openai登录已过期，前次invalid_grant。 |
| Item2b L2 linear 实测 | BLOCKED | 同一Pi登录前提；现有stage保留。 |
| Item2b 真实 timing/count/CV/held-out 接受 | TODO | 无新native行，非精确active证据未验证。 |
| Item2b position schedule和routing | TODO | 当前balanced输入不能证明未来schedule覆盖。 |
| 用户要求的清理和OSS归档 | PASS | 原归档与恢复索引保留，磁盘约196GiB可用。 |
| L2与实际H20032两个验证小步的证据记录 | PASS | L2已在a909f747提交；H20032本报告49个文件hash一致。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 6fdb02ed实际H20032交付至本轮H20064 source收取｜**当前前沿：** 原H20064 coverage、其实际补测stage、当前Pi登录恢复。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只复用现有selector/stager，source形状检查避免重复L2包；未改通用工具。 |
| D2 细节反复重试 | CLEAR | 无OAuth重试。局部receipt reader一次字段错误后先查真实arguments，再一次通过；未重复原测量。 |
| D3 支线问题修补 | CLEAR | 六项deferred未动；source归档和L2复用直接服务补测。 |
| D4 可并行任务停滞 | CLEAR | 原coverage与依赖CPU continuation继续，source归档和复用检查同步完成。 |
| D5 超范围镀金 | CLEAR | 无core、schema、extra L2包或整步计价。 |
| D6 分析空转 | CLEAR | 原128-request source完成验收；实际补测在等待原coverage的明确依赖上。 |
| D7 路线违背 | CLEAR | 保持原collector、Pi、64非抢占H200上限、D31.10、cadence-off、B和queue2。 |

**文档检查：** S1–S6均未发现新的明显缺陷；本轮状态及依赖已记录，实际stage成功前不扩展GPU提交清单。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 原coveragePID2759170/child2013904 → 完成标志：完整成功回执和实际支持/缺口summary；不重新运行。
2. 90070/PID2130621等待上述依赖后选择并验证真实H20064stage → 完成标志：各必要stage的verify和实际dry-run计划吻合；如实保留held-out限制。
3. 并行：当前Pi登录恢复后测已有2L2+3H20032包 ‖ 完成H20064补测准备；只有新stage验收后才加入对应精确包。
4. Native count/sample/CV<=5%、held-out、实际position schedule → 完成标志：new inputs/routing接受后cleanG/E关闭D31 gate。

**暂缓事项：** 六项原deferred留在plan.md；不重复Item5诊断、fixtures、已完成fidelity/拟合或原inventory。

## 4. 最值得关注的 3 点

1. 当前Pi登录仍被既有invalid_grant阻塞；5个已验证GPU包均未提交。
2. 原H20064已经完成128requests/4,512forwards；唯一collector和单个依赖CPU continuation继续，不能重复启动。
3. 现有L2形状覆盖H20064，无需新增包；仍无新G/E或native timing admission，BF16误差12.6176%和非精确held-out限制保留。
