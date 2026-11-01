# Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Primary checkpoint after qualification integration and actual native-KO consumer verification. |

## 1. 规划完成情况

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 5｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31.11 决策与 analyzer 方案 | PASS | requirements.md:110–117；R2 已在 fb55acce 提交 |
| cause-B 五组 KO 重建及最终验收 | TODO | 两份 PREFILL 已完成；后续 supervisor 终态 BrokenPipeError、0 commands；仅恢复缺失后处理 |
| cause-A producer/pricing 与 P2 修正 | TODO | P1 的 59 tests PASS；角色隔离修正仍在执行 |
| cause-A qualification CPU 接入 | PASS | 123 tests PASS；实际 KO consumer 为 36/42 和 72/84 |
| 完整源码 review、commit 与 clean fidelity | TODO | 五文件 review 已冻结；core P2 和 clean provenance 仍未完成 |
| 两个完整 PREFILL CUDA_EVENT 包 | BLOCKED | 等源码验收；尚未提交 GPU |
| 新 device-target 资格与 10-key 覆盖 | BLOCKED | 等新完整测量包 |
| 新运行时的完整 actual position coverage | BLOCKED | 等 cause-A/B 合格输入 |
| routing review | BLOCKED | 等实际覆盖 |
| clean G/E | BLOCKED | 等 routing review |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** checkpoint02 至本次 qualification 交付及新收到的后续 supervisor 终态｜**当前前沿：** core P2、qualification review、cause-B 后处理恢复

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | actual consumer 使用既有入口和隔离副本，两次通过后停止；无 harness 泛化 |
| D2 细节反复重试 | CLEAR | P1 一次修正通过；qualification applicability fixture 修正后 123 tests PASS |
| D3 支线问题修补 | CLEAR | P1/P2 均阻塞本次源码验收，没有修理无关问题 |
| D4 可并行任务停滞 | CLEAR | qualification、core P2、原 DECODE 重建并行；review 和后处理恢复也已并行启动 |
| D5 超范围镀金 | CLEAR | 统计选择、raw verdict、配对身份和角色隔离都直接来自 D31.11；没有新增 family/fallback |
| D6 分析空转 | CLEAR | analyzer 的 P2 复现已转成实现；qualification 和 actual consumer 有新结果 |
| D7 路线违背 | CLEAR | 原进程保留；没有 dirty-source GPU、新诊断价格或提前 G/E |

**文档检查：** S5：progress.md:331 仍把 qualification 标为进行中，与 123 tests 和 actual consumer 完成证据不一致。S1–S4、S6 未发现明显缺陷；ticket10 的整个 acceptance 仍为 open。
**归因：** 无。

## 3. 纠正建议

**分支：** B：先同步交付记录。

**文档更新（先执行）：**
1. progress.md 的 D31.11 段：记录 qualification 已完成、实际 KO consumer 数值和冻结 review；保留 P2/GPU/coverage 未完成（可直接执行）。
2. test_report_2026-11-01_item2b_causea_qualification.md：追加 actual native-KO consumer 的命令、结果、原文件 SHA 不变和验证边界（可直接执行）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. core P2：完成真实 shared-manager 双顺序、冷/暖缓存及严格 binding 检查。
2. 并行：消费 qualification Standards/Spec review ‖ 原 rebuild owner 诊断后续 BrokenPipeError，仅恢复缺失后处理，保留 FAILED01/原分析。
3. core/integration 完整验收后提交 scoped 源码，再做 clean 77/77 与 519/519；随后封两个新完整 CE 包。
4. 新资格和 keys 验收 → actual position coverage → routing review → clean G/E。

## 4. 最值得关注的 3 点

1. actual KO consumer 为 H20032 36 frames/42 observations、H20064 72/84；各 3 行按精确 std 获准入，未改变原输入或 receipt。
2. 这不证明新的 device prices、19 keys 全部恢复、完整 runtime coverage 或 clean provenance。
3. 等 source 验收，不在仍 dirty 且 P2 未关闭的源码上提交 GPU；原 DECODE 工作只恢复通知，不重启。
