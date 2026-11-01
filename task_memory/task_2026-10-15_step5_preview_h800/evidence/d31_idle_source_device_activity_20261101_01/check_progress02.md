## Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Check the D31.11 implementation and partial rebuild milestone; correct stale admission text. |

## 1. 规划完成情况

**汇总：** PASS 4｜BLOCKED/FAILED/SKIPPED 0｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31.11 决策与 analyzer 方案 | PASS | requirements.md:110–117；采用同宽 paired device activity 和 R2 |
| cause-B 准入代码 | PASS | fb55acce；60 个单元测试通过 |
| 精确原始 CSV 恢复 | PASS | restore01.json：10/10 size/SHA256 相同 |
| 两份 PREFILL KERNEL_ONLY 重建 | PASS | 36/72 cells；consumer PASS；42/42、84/84 heldouts supported |
| DECODE 重建及 19-key 验收 | TODO | 原进程和退出事件驱动的后续流程继续运行 |
| cause-A core 与 qualification 集成 | TODO | core 已实现；分析/consumer 仍在补齐 |
| ordinary review 与 clean fidelity | TODO | 两轴 review 已启动；现有 77/77 只证明数值一致 |
| 两个 H200 测量包 | TODO | staging 依赖 reviewed、committed source；尚未提交 |
| actual position coverage → routing → clean G/E | TODO | 依赖新合格输入；旧结果未升级 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** D31.11 决策及 fb55acce 完成后至本次 checkpoint｜**当前前沿：** cause-A 集成/review 与 cause-B DECODE 重建

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 重建脚本复用原始链；review snapshot 只冻结待验收代码 |
| D2 细节反复重试 | CLEAR | 原分析进程继续运行，没有相同作业重启 |
| D3 支线问题修补 | CLEAR | 未改 position_routing、attention census 或其他 session 工作 |
| D4 可并行任务停滞 | CLEAR | cause-B 后续执行与 cause-A qualification、两轴 review 并行 |
| D5 超范围镀金 | CLEAR | 唯一新增 target 支持已决定的 idle pricing；无新配置或 fallback |
| D6 分析空转 | CLEAR | 方案已决定；代码和两份 PREFILL 重建有实际产物 |
| D7 路线违背 | CLEAR | 诊断不计价；不放宽 width/source；GPU submission 等待 source 验收 |

**文档检查：** S5：requirements.md 的 D31.5、plan.md 表格 D(g)、ticket 10 的 D31 status 仍写 CV-only；progress.md 的 cause-A design/implementation 状态过期。S1–S4、S6 在当前 D31.11 切片未发现明显缺陷。
**归因：** 无执行偏离；S5 是决策同步遗漏。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. requirements.md D31.5、plan.md D(g)、ticket 10 D31 status：引用 D31.11a/b，保留其他 profile gates（可直接执行；本次已更新）。
2. progress.md D31.11：区分 core 实现、qualification 集成、数值 fidelity 与 clean provenance（可直接执行；本次已更新）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. cause-A qualification ‖ ordinary review：闭合 pricing quality/target/count 契约并处理 actionable findings。
2. 同时等待 cause-B 现有 DECODE 后续流程：以全部导出、consumer、fits 和 19/19 key 结果验收。
3. cause-A source 验收后 commit、clean fidelity、staging/verify；两个新 H200 包生产后检查实际 device samples 和完整 cell inventory。
4. 合格输入及实际 position coverage → analyzer/routing review → clean G/E；不得用 CPU tests 或 profiling job exit 代替这些结果。

## 4. 最值得关注的 3 点

1. 236 PASS / 36 SKIP 与 77/77 数值一致不是 GPU timing 或 clean provenance 验收。
2. 两份 PREFILL KO 已恢复全部 36/72 cells，19-key 完整验收仍等待 DECODE。
3. cause-A 保留同宽 native binding，使用 kernels plus copies；diagnostic 与旧 KO 数据不能成为替代价格。
