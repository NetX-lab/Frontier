## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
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
| Item 4 clean G/E | TODO | 等待已验证源码，不能用短 DES 关闭 E2E。 |
| Item 2b | TODO | 用户要求 Item 4 后。 |
| E/G 最终 10% gate | TODO | 既有 G 6/14 失败；E exploratory。 |
| 六个 deferred 项 | SKIPPED | 用户明确暂缓。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 26cc28ea 至短 DES 通过｜**当前前沿：** Item 4 回归、fidelity、commit 和 G/E

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | dense 调用记录补齐用于验证当前组件闭合，通过后停止扩展。 |
| D2 细节反复重试 | CLEAR | 首次 checker 漏 include_ffn=False 后的实际 dense 调用；补充观测后闭合。 |
| D3 支线问题修补 | CLEAR | 未改 deferred 或其他任务。 |
| D4 可并行任务停滞 | CLEAR | lead 实现/DES，Bohr 回归，Curie review，fidelity 同时执行。 |
| D5 超范围镀金 | CLEAR | 2 个现有 core 边界新增 20 行，未增加配置或机制。 |
| D6 分析空转 | CLEAR | 归因已经形成代码并通过实际 DES；无需再采 native。 |
| D7 路线违背 | CLEAR | 先 design review 后实现；D31.10 无整步价格输入。 |

**文档检查：** S5：summary 的 Next 仍写恢复已完成 collective 和重做 native bounds；已改为当前验证及 G/E。其余 S1–S4/S6 无明显缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. summary.md 的 Next、plan.md 的 Item 4 和 design section 8：记录已完成归因、manager 初始化修正及实际短 DES；删除重复已完成工作的下一步（可直接执行，已完成）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 验证已完成，提交已审查的独立修正；保留比较器 cache-clean flag 的验证限制。
2. 在已提交的 clean worktree 启动 G/E，保留原 host 输入、cadence 和 native reference。
3. clean G/E 沿用 host inputs；G TTFT 优于 w01_q2 且 E 全部误差仍在 5.4% 内才采纳 cadence。
4. 之后 Item 2b；Item 5 无价格证据的设备残差继续保留。

**暂缓事项：** 六项 deferred → plan.md；不扩展本轮。

## 4. 最值得关注的 3 点

1. 112 ms 的主因是错误的非 attention family；修正后实际 DES 32.232 ms，算子求和闭合。
2. manager 必须独立初始化 PREFILL graph compute，不能靠 DECODE 恰好提供同形状模型。
3. 短 DES 与 native 的 +0.44% 不是 G/E gate；完整波形和 10% 精度仍待重跑。
