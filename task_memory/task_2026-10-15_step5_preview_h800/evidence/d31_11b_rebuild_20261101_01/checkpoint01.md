# D31.11b rebuild checkpoint

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | 完成输入预检后记录首个路线自查。 |

## 1. 规划完成情况

**汇总：** PASS 1｜BLOCKED/FAILED/SKIPPED 1｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 0 输入、SHA 和固定源码 | PASS | preflight01.json：10 CSV、5 argv、fb55acce；14,948,240,228 bytes。 |
| 1 五个分析 | TODO | 五个独立后台进程已启动；等待各自真实退出。 |
| 2 新 collection | TODO | 已准备；真实退出后补齐。 |
| 3 最小改动脚本与 assembly 新计数 | TODO | 新脚本准备中；计数依赖新 observations。 |
| 4 导出与 consumer | TODO | 等待对应分析。 |
| 5 qualified fits 与验收 | TODO | 已定位兼容的 gate_physical/models01 exact-cache。 |
| 两个 PREFILL CUDA_EVENT | SKIPPED | 本次明确不在范围内，等待 cause-A 重新 profiling。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本次执行开始至输入预检完成｜**当前前沿：** 五个分析并行、最小脚本副本和基线准备。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 预检和副本只用于用户明确指定的 rebuild。 |
| D2 细节反复重试 | CLEAR | 无失败重跑。 |
| D3 支线问题修补 | CLEAR | 无 Frontier 核心、GPU、cloud 或 SSH 操作。 |
| D4 可并行任务停滞 | CLEAR | 五个分析并行；free -g 可用约 99 GiB。 |
| D5 超范围镀金 | CLEAR | 仅创建任务局部脚本和验收证据。 |
| D6 分析空转 | CLEAR | 原始 argv 核对后实际启动分析。 |
| D7 路线违背 | CLEAR | requirements.md D31.11b、plan.md:242 与本次五代范围一致。 |

**文档检查：** S1–S6 均未发现明显缺陷；旧 ticket 日期条目受当前 plan.md:232、242 的替代规则约束。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 五个分析：等待自动完成通知，核对 exit 0 与 quality_policy。
2. 并行：最小脚本副本与 diff、旧计数/误差和 exact-cache 基线记录。
3. 对应分析完成后：whole-cell 导出 → consumer PASS → qualified fit COMPLETE。

## 4. 最值得关注的 3 点

1. 固定使用 clean fb55acce，不能引入另一 agent 的 dirty Frontier 改动。
2. assembly 的 11,431/12,819 旧总数必须从新 verdict 独立重算，而非删掉断言。
3. 19 cause-B keys 的恢复不等于 cause-A 或完整 runtime/G/E 已通过。
