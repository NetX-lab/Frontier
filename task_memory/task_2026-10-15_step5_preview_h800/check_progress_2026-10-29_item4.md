## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Item 2b 普通 review 完成并落实 E/L2 条件；保留 A3/D 设计前置，原 G/E 继续运行。 |
| 2026-10-29 | 核对 c6526b39 已提交，启动 clean G/E；纠正残留的待 commit 记录。 |
| 2026-10-29 | 完成定价归因和短 DES，关闭初始化 design blocker；继续回归和 clean G/E。 |

**汇总：** PASS 12｜BLOCKED/FAILED/SKIPPED 1｜TODO 5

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
| Item 4 回归/77 fidelity | PASS | 234 checks，7 旧失败；77/77 identical；官方 clean-cache flag 未验证。 |
| Item 4 clean G/E | TODO | 原 simulator 978278/978280 活跃；尚无最终指标。 |
| Item 2b E/L2 design/review | PASS | review_2026-10-29_item2b.md 条件已落实到 design。 |
| Item 2b A3/D design | TODO | curve/exact coverage、physical width 和空 rank 测量仍需明确。 |
| Item 2b 实施和实测 | TODO | 用户规定先判读 Item 4；不提前修改或提交 profiling。 |
| E/G 最终 10% gate | TODO | 既有 G 6/14 失败；E exploratory。 |
| 六个 deferred 项 | SKIPPED | 用户明确暂缓。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** a5d59bd8 的 G/E 启动记录至 Item 2b preparation review 完成｜**当前前沿：** Item 4 G/E 判读；并行 A3/D coverage design

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅核对实际表和测量循环；未扩展运行 harness，也未重跑已完成测试。 |
| D2 细节反复重试 | CLEAR | bare python、猜错路径和一次文档字符串错误均直接修正；不是 runtime 故障重试。 |
| D3 支线问题修补 | CLEAR | 未改 deferred 或其他任务；680 行和内部 repeat 核对服务于 Item 2b。 |
| D4 可并行任务停滞 | CLEAR | 原 G/E 并行运行；同时完成 design/review。代码与 profiling 的顺序来自用户要求。 |
| D5 超范围镀金 | CLEAR | 未增加代码、配置或价格；保留 exact path，不把新 coverage schema 当成已决定。 |
| D6 分析空转 | CLEAR | 本阶段交付已审阅设计：E 可实施，L2 repeat 位置已决定，A3/D 的缺口明确。 |
| D7 路线违背 | CLEAR | Item 4 verdict 前只准备设计；无整步价格，无重复 GPU campaign。 |

**文档检查：** S5：原 Item 2b 文字仅列 geometry 放宽和外层 flush，不足以覆盖实际 source path 与内部 repeat。design/plan/summary/handoff 已补入 review 条件和 A3/D 未决项。S1–S4/S6 未发现新缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. design/plan：记录 L2 内部 repeat 方案、E selected-model/count 条件和 A3/D coverage-design 前置（可直接执行，已完成）。
2. progress/summary/handoff：标明 review 已完成、原 G/E 仍运行和下一项实施条件（可直接执行，已完成）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 收取原 G/E w02 的请求完整性、原始指标和 30%/10% comparison；G TTFT 绝对相对误差低于 0.07988164158741655 且 E 全部 14 行不超过 0.054 才采纳 cadence。
2. 并行：A3/D 明确一个贯通 registration、backend binding、feature/query 的 coverage contract，并确定 physical width/load 及空 rank 的测量要求；不直接开启 routing flag。
3. Item 4 判读后按已审阅设计实施 E、L2，分别验证和 commit；A3/D 未决项不阻塞这两项。B 不重开，C 只处理两项 boundary gap。

**暂缓事项：** 六项 deferred → plan.md；继续保持暂缓。

## 4. 最值得关注的 3 点

1. 原 G/E 还没有完整结果；32.232 ms 的短 DES 不能替代 cadence 或最终精度验收。
2. E 能用现有表的 native identity 去掉重复收费；L2 必须覆盖内部 20 次测量，不能只 flush 外层一次。
3. A3/D 的 source counts 已有实现，但曲线预测仍缺 coverage contract 和 physical width/load 定义；不能用缺失 exact point 后的 fallback 绕过。
