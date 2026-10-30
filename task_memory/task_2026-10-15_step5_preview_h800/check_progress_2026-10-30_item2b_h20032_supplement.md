**Modification History**

| 日期 | 修改 |
| --- | --- |
| 2026-10-30 | 核对实际 H20032 补测交付与五个 package 清单，保留原 H20064 采集和 Pi 登录前提。 |

## 1. 规划完成情况

**汇总：** PASS 19｜BLOCKED/FAILED/SKIPPED 2｜TODO 6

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
| Item2b H20064 输入与缺口 | TODO | 原inventory已exit0、128requests/4,512forwards；唯一collector继续coverage。 |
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
**检测窗口：** a909f747及前次L2 checkpoint至本轮H20032证据收取｜**当前前沿：** 提交实际stage证据、恢复Pi登录、保留原H20064采集。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只收取已成功原命令和必要ready清单，未扩展selector/stager。 |
| D2 细节反复重试 | CLEAR | 遵循前次纠正，无OAuth refresh重试，无重复dry run或fits。 |
| D3 支线问题修补 | CLEAR | 六项deferred未动，登录元数据只确认实测前提。 |
| D4 可并行任务停滞 | CLEAR | 原H20064inventory完成，collector继续coverage；H20032证据同时归档。 |
| D5 超范围镀金 | CLEAR | 无core、schema、额外机制或整步计价。 |
| D6 分析空转 | CLEAR | 已完成stage转为具体五package提交清单和可review证据。 |
| D7 路线违背 | CLEAR | 保持D31.10、Pi路径、64 non-preemptible上限、cadence-off、B与queue2。 |

**文档检查：** S5 `plan.md` Immediate continuation仍写继续CPU staging，实际五package已ready；更新为保存完成、登录恢复后提交。`summary.md`和handoff补齐独立报告及清单路径。S1–S4/S6未发现新缺陷。
**归因：** 无执行偏离；S5为实际结果已超过旧状态。

## 3. 纠正建议

**分支：** B：spec/tickets存在状态缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. `plan.md` Immediate continuation、`summary.md` Status/Next、`progress.md`和`handoff_prompt.md`：加入H20032独立报告、durable evidence和五package清单，删除继续已完成CPU staging的下一步（可直接执行）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 本轮H20032报告与49个原文件、6个stage输入一致性检查 → 完成标志：必要记录与独立scoped commit。
2. 并行：当前Pi登录恢复后收取2个L2+3个H20032package的native证据 ‖ 原sole collector继续H20064 coverage → 完成标志：精确job终态与完整H20064缺口。
3. Native count/sample/CV<=5%、held-out和实际position schedule → 完成标志：支持与限制如实记录，新输入和routing接受后clean G/E关闭D31 gate。

**暂缓事项：** 原六项deferred保留在plan.md，不重复Item5诊断、fixture、fidelity或已完成拟合。

## 4. 最值得关注的 3 点

1. 五个已验证package均未提交；登录过期是真实实测前提，本轮没有再次refresh或换账号。
2. 原H20064完成128requests/4,512forwards；唯一collector继续coverage，不重复采集。
3. 新交付为实际补测准备，仍无新G/E；两类非精确active held-out证据未验证，BF16误差12.6176%保留。
