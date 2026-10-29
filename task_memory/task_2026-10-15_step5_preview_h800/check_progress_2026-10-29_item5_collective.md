## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | queue01 成功完成，数值与 profiler 对照及 Codex review 完成；无新价格，推进 Item 4。 |
| 2026-10-29 | Review 与实现/CPU/新stage准备完成；Pi 只执行一次 b16 queue 对照。 |
| 2026-10-29 | stage04 已成功完成，配对数据齐全；返回数值归因，停止扩展 launcher。 |

**汇总：** PASS 12｜BLOCKED/FAILED/SKIPPED 4｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D/F 与 E 30% gate | PASS | plan 的已完成前置。 |
| Item 4 queue=2 | PASS | w01 报告；cadence 未采纳。 |
| Item 5 native timeline | PASS | 384/384，前两窗口覆盖 9–13 requests。 |
| Item 5 phase attribution | PASS | 50 groups、24 checks。 |
| 15–16 requests timeline | SKIPPED | 第三窗口只有 mixed step；不重复采集。 |
| 原 collective allocation | FAILED | control5 后无关 native probe 参数错误，保留历史。 |
| 原失败 RCA / recovery design | PASS | CPU 复现与 Proceed review。 |
| kernel-count review | PASS | 88 waves、2,654 explicit gaps。 |
| stage02 CPU preparation | FAILED | fixture 错误反改输出布局，已拒绝。 |
| stage03 CPU preparation | PASS | 38 checks/dry-run，仅 CPU 覆盖。 |
| stage03 GPU measurement | FAILED | tests.integration 导入失败，零测量。 |
| stage03 exact-job RCA | PASS | 两个 traceback；launcher 退出，四个云目录不存在。 |
| stage04 import repair / verification | PASS | 39 checks 和真实入口对照。 |
| 四段 collective 测量 | PASS | 12:31:52 UTC Succeeded；138 measurement、46 kernel、16 exits。 |
| collective no-price review | PASS | Godel 认可不准入；选定唯一 queue 对照。 |
| b16 queue 对照 | PASS | 唯一作业 Succeeded，9 数值行、864 samples、四个 exit0；无新价格结论获 Franklin review 认可。 |
| Item 5 correction/G rerun | TODO | 单次事件时间升高，但 CV/计时范围尚不支持新价格。 |
| Item 4 step 4 | TODO | queue 诊断按停止条件结束；下一项从现有 hostprobe 与 wave 证据开始。 |
| Item 2b 剩余修正 | TODO | 共用修正只做一次。 |
| E/G 最终 10% acceptance | TODO | G 6/14 未过，E exploratory。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。此前 D1 已纠正。
**检测窗口：** f46f1ac7 的 stage/dispatch 记录至本次成功测量和 review｜**当前前沿：** Item 4 step 4，Item 5 correction/G 保留未解决

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 复用现成 stage/monitor，仅修复真实样本暴露的一行 sleep 名称匹配，随即结束工具修改。 |
| D2 细节反复重试 | CLEAR | 无 GPU 重提；未进入平台的 shell 权限失败以 bash 启动纠正，唯一 marker/job。 |
| D3 支线问题修补 | CLEAR | 原 transport parser 与六个 deferred 项均未修改。 |
| D4 可并行任务停滞 | CLEAR | Pi 收取 runtime，lead 分析，Franklin review；后续按用户指定顺序。 |
| D5 超范围镀金 | CLEAR | 无 simulator/config/价格变化。 |
| D6 分析空转 | CLEAR | 诊断以明确无新价格结论结束，不因归因不充分启动另一 campaign。 |
| D7 路线违背 | CLEAR | 保留 D31.5/D31.10 与 Item 5 未解决状态，下一项为原定 Item 4。 |

**文档检查：** S5：旧 top-level docs 仍把 queue01 标为待提交；已补入终态、证据及下一步。S1–S4/S6 无缺陷。
**归因：** 无执行偏离；状态文档已同步。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan/progress/summary/handoff/test report：记录唯一作业 Succeeded、无新价格、无活跃作业和 Item 4 下一步（可直接执行，已完成）。

**需停止的偏离行为：** 无。保持原诊断停止条件，不重复 campaign。

**接下去的路线：**
1. Item 4 step 4：修复 real-batch/stage-end join，现有16个请求完整匹配；利用 hostprobe01 测 host run-ahead，拆分 dummy 定价与 EP 等待。
2. Item 4：形成有 source/测量支撑的 design 并取得 Codex review，再实现、必要检查、77/77 fidelity 与 G/E；G TTFT 改善且 E 留在原区间方可采纳。
3. 剩余 Item 2b：复用共享修正，只由 op profiling/实测 collective 输入驱动；Item 5 correction/G 残差仍须解决。

**暂缓事项：** 六个 deferred 项及 transport parser 字面量遗漏 → progress/test report。

## 4. 最值得关注的 3 点

1. queue01 运行与分析已经完成；本任务没有活跃 GPU 作业，禁止重提旧 stage。
2. 约 68–69 us/replay 的 profiler outer residual 不能成为每个 collective 的价格；单次调用变慢仍缺合格归因。
3. Item 4 的 dummy 队列上限必须由 source 和实际 stamps 证明；不能直接把 async batch queue=2 当成 dummy 上限。G/E 最终 gate 未完成。
