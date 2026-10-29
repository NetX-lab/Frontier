# D31 C 实现与 operator 初始化恢复检查

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | 接续已有验证，定位 fixture 与 EP32 初始化失败，纠正旧状态。 |

## 1. 规划完成情况

**汇总：** PASS 9｜BLOCKED/FAILED/SKIPPED 3｜TODO 2

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Item5 timeline/collective/queue诊断 | PASS | 已完成；保留 no-price 决定 |
| Item4 join/bounds/family/原G/E收取 | PASS | 原G/E已核验 |
| Item4 cadence接受条件 | FAILED | E未满足5.4%，继续关闭 |
| Item2b E shuffle | PASS | 已提交且77/77 |
| Item2b L2 producer | PASS | 已提交且77/77；native另验 |
| Item2b A3/D producer/runtime | PASS | a0833acf，既有检查未重跑 |
| 有限stage准备、单次提交和收取 | PASS | 3441 pins、四条dry run、终态与8/8 RCA |
| H200 operator measurements | FAILED | 原_02在constructor被拒绝；0/2304 rows |
| EP32 constructor恢复 | PASS | 原失败已复现，修正71 checks/ordinary review0 |
| 新stage03准备与单次提交 | PASS | clean16d83e79、3441pins、四条dry run、exp-1030-040958-272607 |
| stage03实际测量和admission | TODO | 平台Starting；worker与测量待收取 |
| Item2b C | PASS | public5/5、review0、clean77/77与519/519 cache相同 |
| Item5 residual/最终G/E | TODO | 尚无新测量输入；最终10% gate未完成 |
| B与既有暂缓项 | SKIPPED | 保持原决定 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 45ee4452与上一stage checkpoint至本轮收取｜**当前前沿：** C/constructor/新stage已验证；收取当前测量。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | fixture仅验证C真实completion，结束后停止扩展 |
| D2 细节反复重试 | CLEAR | progress记录每次fixture失败及下一验证假设；core未随fixture修改；public03已到dummy completion |
| D3 支线问题修补 | CLEAR | baseline failures与deferred topics保持不动 |
| D4 可并行任务停滞 | CLEAR | GPU收取、C review/public/fidelity并行 |
| D5 超范围镀金 | CLEAR | C五文件范围不扩张；constructor恢复已有EP32设计 |
| D6 分析空转 | CLEAR | C代码已写、review完成；GPU明确终态与原因已收取 |
| D7 路线违背 | CLEAR | 无whole-step price，无routing切换或未审计价格采纳 |

**文档检查：** S5：plan/summary/handoff的queued/no-C-code与实际失败/实现冲突，已更新。S1–S4/S6未发现实质缺陷。
**归因：** 无执行偏离；S5为接续状态滞后。

## 3. 纠正建议

**分支：** B：spec/tickets存在状态记录缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan/progress/summary/handoff：记录EP32初始化失败、零测量行、C实施与验证状态（可直接执行；已更新）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. C：验证已完成，单独commit；不重复已完成public/fidelity。
2. Constructor：71 checks与review已通过，独立commit后构建新stage。
3. 新stage已verify/dry run并通过Pi单次提交；收取exp-1030-040958-272607 → 完成标志：实际timing、CV与held-out判断；不重用失败stage。

**暂缓事项：** DP2 probe、moe_dp4_late_join、selector failures、FP8、PREFILL output host time、simulator wall time，继续记在plan.md。

## 4. 最值得关注的 3 点

1. 原GPU初始化失败已修正；新stage已单次提交，继续核对实际worker和业务结果。
2. C与constructor的review/CPU已完成；不重跑已完成A3/D/C验证。
3. 有限DECODE operator inputs不等于canonical coverage，G/E仍待实际测量支撑。
