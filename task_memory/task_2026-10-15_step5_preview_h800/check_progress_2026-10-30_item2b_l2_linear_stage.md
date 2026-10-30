**Modification History**

| 日期 | 修改 |
| --- | --- |
| 2026-10-30 | 核对 L2 和真实 H20032 stage 进度，记录 Pi OAuth 阻塞并停止授权重试。 |

## 1. 规划完成情况

**汇总：** PASS 18｜BLOCKED/FAILED/SKIPPED 2｜TODO 7

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| A 文档主线重置 | PASS | D31 及已提交的主线记录。 |
| B Frontier 快速 E2E 路径 | PASS | 原运行和一致性验证完成。 |
| C H20032 native | PASS | clean 参考已完成。 |
| D 首版 H200 profiles | PASS | 原输入已验证，补测另列。 |
| E 最终 H20032 校准 | TODO | w01_q2 仍为探索结果。 |
| F H20064 native | PASS | 原 clean780s 参考已完成。 |
| G 最终 H20064 校准 | TODO | 最终 10% gate 尚未关闭。 |
| Item3 host attribution | PASS | 原 DP4 证据已接受。 |
| Item4 join、边界、w02 判定 | PASS | E 否决 cadence，该候选已关闭。 |
| Item5 timeline 及归因 | PASS | 原 50 组归因完成。 |
| Item5 修正后的 G 接受 | TODO | 等有效算子输入。 |
| Item2b E/L2/A3/D/C 源码与 CPU | PASS | 原 review、77/77、519/519 保留。 |
| Item2b stage04 收取 | PASS | 原 2304 cells 及终态已验证。 |
| Item2b 有限 MoE 数值评估 | PASS | 原 336/336 支持与缓存保留。 |
| Item2b source-support 能力 | PASS | 原 0ee9be6f 及 CLI 验证。 |
| Item2b stager/selector 能力 | PASS | 原 9723ea6f/b8600b8a 已提交。 |
| Item2b H20032 实际输入 | PASS | 原 source02 完成 128 requests 和准确 tokens。 |
| Item2b H20032 实际缺口检查 | PASS | 原 collector 完成 129924 queries；支持仍缺失。 |
| Item2b H20064 输入与缺口 | TODO | 原 inventory 和唯一 collector 继续。 |
| Item2b 必要 H20032 stage | PASS | 3 套 stage、6 次实际 dry run、13284 planned cells。 |
| Item2b L2 linear stage | PASS | 2 套 stage、4 次原 dry run、44 planned rows。 |
| Item2b H20032 MoE 实测 | BLOCKED | Pi 当前 openai OAuth 返回 invalid_grant；0 GPU 操作。 |
| Item2b L2 linear 实测 | BLOCKED | 同一 Pi 登录前提；已有 stage 保留。 |
| Item2b 真实 timing/count/CV/held-out 接受 | TODO | 无新 native 行，非精确 active 证据未验证。 |
| Item2b position schedule 和 routing | TODO | balanced 输入不能证明未来 schedule 覆盖。 |
| 用户要求的清理及 OSS 归档 | PASS | 原归档及恢复索引保留；无新增大文件清理需要。 |
| 本轮两个验证小步的记录与 commit | TODO | 报告、checkpoint 和具体 evidence 保存后分别提交。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D2；继承的 OAuth 自动重试已终止，网络原因已定位，剩余登录前提已明确。
**检测窗口：** 前次 moe_selection checkpoint 至本轮 stage 验证｜**当前前沿：** 保存已验证结果、恢复 Pi 登录、保留 H20064 原采集。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 使用已有 selector/stager；未扩展工具、fixtures 或重复 fits。 |
| D2 细节反复重试 | HIT | 原 Pi 连续 OAuth refresh 失败且无工具动作；same-session proxy 修复后得到明确 invalid_grant，已停止重试。两个零操作 receipts 为证。 |
| D3 支线问题修补 | CLEAR | 六项 deferred 未动；凭证检查仅用于真实提交前提。 |
| D4 可并行任务停滞 | CLEAR | 原 H20064/collector 持续运行；H20032 三个 stage 并行验证，L2 证据同时收取。 |
| D5 超范围镀金 | CLEAR | 无 core、schema、额外机制或 whole-step 定价。 |
| D6 分析空转 | CLEAR | 收取完整 H20032，并得到必要的实际补测 stage；没有重复诊断 Item5。 |
| D7 路线违背 | CLEAR | 保持 D31.10、Pi 路径、64 non-preemptible 上限、cadence-off、B 与 queue2。 |

**文档检查：** S5 `plan.md` 原 Immediate continuation 仍要求 commit 已提交的 b8600b8a，并称 H20032 未完成；已修正。当前 H20032 stage 已完成，须把“正在构建”更新为“已验证、native 待测”。S1–S4/S6 未发现新的明确缺陷。
**归因：** D2 执行偏离；无动作的认证重试不能推进实测，明确 invalid_grant 后须等待登录恢复。

## 3. 纠正建议

**分支：** B：实际状态已超过旧文档，先更新再继续。

**文档更新（先执行）：**
1. `plan.md` Immediate continuation、`summary.md` Status/Next、`progress.md`、`handoff_prompt.md`：记录 selector 已 commit、H20032 原采集完成、3 个实际 stage 已验证、5 个所需 GPU package 均未提交（可直接执行）。
2. 两个 test report 及 evidence：L2 与 H20032 实际 stage 分别记录并 commit；保留非精确 active 证据未验证状态（可直接执行）。

**需停止的偏离行为：**
- D2：停止 Pi OAuth refresh 自动重试；先恢复当前 Pi openai 登录，再做一次同 session 的重复提交检查和实际提交。

**接下去的路线：**
1. 保存 L2 验证与 H20032 source/stage 的两个小步 → 完成标志：各自报告、证据、checks 和 scoped commit 完成。
2. 并行：恢复 Pi 登录后运行 2 个 L2 + 3 个 H20032 operator package ‖ 保留原 H20064 inventory/collector → 完成标志：精确 job 终态、实际行及 H20064 完整输入。
3. Native timing/count/CV/held-out、实际 position schedule → 完成标志：实际查询支持成立，非精确估计证据如实记录；后续 routing 与 clean G/E 达到 D31 gate。

**暂缓事项：** 六项原 deferred 留在 plan.md；不重复原 Item5 诊断或 fixture/fidelity campaign。

## 4. 最值得关注的 3 点

1. 新交付是完整 H20032 demand 和必要实际 stage，尚无新的 G/E 校准结果。
2. 当前 Pi 登录返回 invalid_grant，5 个已验证 GPU package 都没有提交；明确该前提后停止重试。
3. 保留原 H20064 与唯一 collector；不能把 planned cells 或无非精确候选的 held-out 检查写成已测精度。
