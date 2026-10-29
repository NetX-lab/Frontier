## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | 核对 c6526b39 已提交，启动 clean G/E；纠正残留的待 commit 记录。 |
| 2026-10-29 | 完成定价归因和短 DES，关闭初始化 design blocker；继续回归和 clean G/E。 |

**汇总：** PASS 11｜BLOCKED/FAILED/SKIPPED 1｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D/F 前置 | PASS | plan 当前主线已验收。 |
| E 30% gate | PASS | 既有 clean comparison。 |
| Item 3 host profiles | PASS | DP4 已接受；DP2 exploratory。 |
| Item 4 queue=2 | PASS | w01 报告。 |
| Item 5 timeline/phase | PASS | 既有 50 groups。 |
| Item 5 collective/queue diagnostic | PASS | 2076cdb7：无新价格，结束采集。 |
| Item 5 correction/G | TODO | 设备残差仍未解决。 |
| Item 4 real join | PASS | 4dad40c6：16/16 ×2。 |
| Item 4 native bounds | PASS | 26cc28ea：2,976/2,976 复核。 |
| Item 4 112 ms split | PASS | 112.336498 ms 定价 + 0.003946 ms 等待。 |
| Item 4 design/review/短 DES | PASS | review 无 blocker；实际 32.232165 ms 闭合，92 root 不变。 |
| Item 4 回归/77 fidelity | PASS | 234 checks，7 旧失败；77/77 identical，519 cache 名一致；官方 clean-cache flag 未验证。 |
| Item 4 clean G/E | TODO | clean c6526b39 的 G/E 已启动（978135 / 978137），结果待收取。 |
| Item 2b | TODO | 用户要求 Item 4 后。 |
| E/G 最终 10% gate | TODO | 既有 G 6/14 失败；E exploratory。 |
| 六个 deferred 项 | SKIPPED | 用户明确暂缓。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** c6526b39 完成至 G/E 启动｜**当前前沿：** Item 4 G/E；Item 2b design 准备

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | dense 调用记录补齐用于验证当前组件闭合，通过后停止扩展。 |
| D2 细节反复重试 | CLEAR | 首次 checker 漏 include_ffn=False 后的实际 dense 调用；补充观测后闭合。 |
| D3 支线问题修补 | CLEAR | 未改 deferred 或其他任务。 |
| D4 可并行任务停滞 | CLEAR | G/E CPU 两条同时运行；Item 2b 只准备设计，不提前实现。 |
| D5 超范围镀金 | CLEAR | 2 个现有 core 边界新增 20 行，未增加配置或机制。 |
| D6 分析空转 | CLEAR | 归因已经形成代码并通过实际 DES；无需再采 native。 |
| D7 路线违背 | CLEAR | 先 design review 后实现；D31.10 无整步价格输入。 |

**文档检查：** S5：handoff/progress/plan/summary 仍写待提交 family 修正，与实际 c6526b39 冲突；已更新为已提交及 G/E 运行中。S1–S4/S6 未见新缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. handoff/progress/plan/summary：修正 commit 状态，记录 clean checkout、G/E PID、runner 和验收条件（可直接执行，已完成）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 收取 G/E w02 wave 完整结果，检查请求数、命令、原始输出和 30%/10% 比较。
2. G TTFT 优于 w01_q2 且 E 全部误差仍在 5.4% 内才采纳 cadence；未满足则保留未接受状态并说明原因。
3. 并行准备 Item 2b design；Item 4 结果判读后再实现下一项修正，保持本轮归因独立。
4. Item 5 的设备残差保留；完成的 native/collective/queue 采集不重跑。

**暂缓事项：** 六项 deferred → plan.md；不扩展本轮。

## 4. 最值得关注的 3 点

1. 112 ms 的主因是错误的非 attention family；修正后实际 DES 32.232 ms，算子求和闭合。
2. manager 必须独立初始化 PREFILL graph compute，不能靠 DECODE 恰好提供同形状模型。
3. 短 DES 与 native 的 +0.44% 不是 G/E gate；完整波形和 10% 精度仍待重跑。
