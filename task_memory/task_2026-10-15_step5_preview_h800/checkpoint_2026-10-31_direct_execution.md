## 1. 规划完成情况

### Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | 对照六包终态、CSV reader恢复和首个MoE分析更新前沿。 |
| 2026-10-31 | 对照原完成回执和八包直接提交修正接续路线。 |

**汇总：** PASS 7｜BLOCKED/FAILED/SKIPPED 1｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D、F 基础运行与输入 | PASS | plan.md 当前主线保留已有执行结果 |
| Item 3 host correction | PASS | 原 DP4 host profile 与实现完成 |
| Item 4 queue2 | PASS | w01_q2 已采纳 |
| Item 4 cadence acceptance | FAILED | E w02 超出允许区间；默认关闭 |
| Item 2b E/L2/A3/D/C source、review、CPU | PASS | clean16d83e79；77/77 与519/519保留 |
| 原 source02、coverage、八个补测 package | PASS | H20064 STAGES_VERIFIED；原六次 dry run PASS |
| 八个 package 的直接提交与平台身份 | PASS | 八个作业各提交一次；creator/resource/image/NFS与重复检查PASS |
| 两个 L2 native CSV收取 | PASS |44/44行、四个云盘/本地SHA256一致；准入待review |
| 八个 native operator measurements | TODO |六包Succeeded、两包Running；MoE分析继续，L2有94个CV失败 |
| 新输入 generation 与 position schedule/routing | TODO | 依赖实际 measurement admission |
| E 正式校准 | TODO | w01_q2 14/14、最大5.36%，仍为探索结果 |
| G 最终10%校准与 Item 5 correction | TODO | w01_q2 8/14；集体统计 B 尚未采纳 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** e3f7d5b5 至首个native收取与分析｜**当前前沿：** 原作业收取、算子准入和实际schedule支持

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | CSV reader修复是收取原文件的最小条件；已经恢复，不扩充工具 |
| D2 细节反复重试 | CLEAR | 在原CSV复现128KiB limit并针对性修复；未重测或重提GPU |
| D3 支线问题修补 | CLEAR | 本轮工作直接支持 Item2b measured coverage |
| D4 可并行任务停滞 | CLEAR | 八包已并行执行；L2 review与MoE收取并行推进 |
| D5 超范围镀金 | CLEAR | 无新增 core、flag 或 fixture |
| D6 分析空转 | CLEAR | 原 H20064 从等待更新为完成；下一步明确为实际执行 |
| D7 路线违背 | CLEAR | 最新用户明确取消 Pi；D31.10、资源和云盘约束保留 |

**文档检查：** S5 plan.md、summary.md和handoff_prompt.md仍写Starting/collector10029，和六包终态及恢复collector7958冲突；已直接更新。S1–S4、S6未发现明显缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续

**文档更新（先执行）：**
1. plan.md、summary.md、progress.md、handoff_prompt.md：记录六包Succeeded/两包Running、唯一collector7958、L2质量与MoE部分support（可直接执行，已完成）。
2. test_report_2026-10-31_item2b_collection.md：保留CSV reader原错误、恢复脚本和真实准入限制（可直接执行，已完成）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 八个补测 package：已完成各 stage 一次提交和身份检查；保留 launcher 与单个collector → 完成标志：native CSV/sample/device/source 与平台/container/launcher终态。
2. 已并行提交：两套 L2 ‖ 三套 H20032 MoE ‖ 三套 H20064 MoE；总8张不可抢占 H200。
3. admission→新输入→实际 position schedule/routing review→clean G/E；完成标志沿用 plan.md 与 D31 的 gate，不能把 dry run 当作 native 精度证据。

**暂缓事项：** 原六项 deferred → plan.md 暂缓记录。

## 4. 最值得关注的 3 点

1. 当前无需Pi/OpenAI登录；六包已Succeeded，两包decode继续，禁止重复提交。
2. L2的94/264 CV失败和embedding40/21计数需要有证据的准入判断。
3. 首个MoE分析只有76/84 held-out受支持；没有新G/E结果，保留BF1612.6176%与active held-out缺口。
