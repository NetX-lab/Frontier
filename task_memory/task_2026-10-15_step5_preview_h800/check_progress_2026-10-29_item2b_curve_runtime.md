# D31 operator-curves 执行检查

## Modification History

| Date (UTC) | Change |
| --- | --- |
| 2026-10-29 | 核对最终公开调用、warm-point 回归、review 和77/77 fidelity；进入有限算子 stage。 |

## 1. 规划完成情况

**汇总：** PASS 9｜BLOCKED/FAILED/SKIPPED 2｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Item 5 timeline 与 phase attribution | PASS | 已有 native 报告，未重复 campaign |
| Item 5 collective/queue 诊断 | PASS | 已接受 no-price 结论 |
| Item 4 join/native bounds | PASS | 已有 join/dummy 报告 |
| Item 4 family correction | PASS | c6526b39 与既有验证 |
| Item 4 原 G 收取 | PASS | 915d2a2d，原请求和汇总已核对 |
| Item 4 cadence 接受条件 | FAILED | E 超过5.4%条件，继续关闭 |
| Item 2b E shuffle | PASS | 3f34d6c0 |
| Item 2b L2 producer | PASS | 90f74790；native timing另验 |
| Item 2b producer/identity | PASS | 4a07ce70 与既有clean77 |
| Item 2b count-domain/shared runtime | PASS | public17通过3项；review无遗留，最终77/77一致与519/519清洁缓存一致；提交本步骤 |
| Item 2b H200 rows/held-out | TODO | 首个有限测量方案准备中，尚未提交 |
| Item 2b C boundary counts | TODO | 两项小型stage gap待单独修正 |
| Item 5 residual与最终G/E | TODO | 最终10% gate未关闭 |
| Deferred topics与B新统计量 | SKIPPED | 保持既有暂缓与no-price决定 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** producer checkpoint至最终fidelity比较｜**当前前沿：** 提交已验证runtime，再进行有限算子测量。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 新增断言对应设计明确要求的两个返回路径、native歧义和精确count/phase对账；通过后停止扩展 |
| D2 细节反复重试 | CLEAR | public11/13定位identity fixture序列化；regression12/binding15/16区分FFN重复解析与feature构造的实际解析开销，原阈值不变且public17通过 |
| D3 支线问题修补 | CLEAR | 8项baseline失败仅记录，7项selector失败及其他暂缓项未处理 |
| D4 可并行任务停滞 | CLEAR | ordinary review与本地验证并行；有限measurement plan与fidelity并行；GPU提交等待最终source验证 |
| D5 超范围镀金 | CLEAR | 交付仍是已review的shared-manager count-domain能力，无新CLI或registry机制 |
| D6 分析空转 | CLEAR | 产生实际P/D调用结果；后续测量调查已要求返回首个有限stage方案，不扩展成完整campaign设计 |
| D7 路线违背 | CLEAR | 只使用operator模型与既有communication；未引入step表、提前切routing或重复native campaign |

**文档检查：** S5已直接修正：plan/summary的当前条目原先仍将runtime写为未实现，现已记录public17、最终review和77/77通过；历史报告保留其当时结论。S1–S4/S6未发现新的实质问题。
**归因：** 无执行偏离；当前状态落后于代码的文档问题已修正。

## 3. 纠正建议

**分支：** B：spec/tickets存在状态记录缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan.md当前Item2b与summary.md的Status/Next：更新已实现runtime、public17和最终fidelity通过状态（可直接执行；已完成）。
2. progress.md/handoff_prompt.md：将最终run/review/commit结果写回，保留失败原因与未完成native验收（可直接执行）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 提交当前已验证的27b6609f对应代码 → 完成标志：独立commit；77/77、缓存清单及review均已通过，不再扩展测试。
2. 准备首个明确列出cells和held-out queries的role/topology stage → 完成标志：verify与dry run通过，再由Pi提交；未覆盖形状明确记录。
3. native运行时可并行处理C的两项boundary gap；测量后检查CV、held-out误差和实际P/D覆盖，再切routing并重跑G/E。

**暂缓事项：** DP2 probe、moe_dp4_late_join、7项selector失败、FP8 warning、PREFILL output host time、simulator wall time，继续保留在plan.md。

## 4. 最值得关注的 3 点

1. 最终CPU公开调用与旧physical-point回归均通过，但不能据此宣称H200 timing或canonical coverage通过。
2. 默认数值77/77及清洁缓存519/519已通过；最终source commit之后再提交新的native测量。
3. G仍以w01_q2为接受基线，E继续拒绝cadence；B无新价格，最终accuracy目标未完成。
