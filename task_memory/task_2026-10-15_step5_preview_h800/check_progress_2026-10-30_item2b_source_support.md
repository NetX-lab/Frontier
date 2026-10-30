**Modification History**

| 日期 | 修改 |
| --- | --- |
| 2026-10-30 | 验证 source-support 工具后自查，保留原运行并修正首份 measurement plan 的过时作业状态。 |

## 1. 规划完成情况

**汇总：** PASS 13｜BLOCKED/FAILED/SKIPPED 0｜TODO 7

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| A 文档主线重置 | PASS | plan.md 的 D31 主线已记录并沿用。 |
| B Frontier 快速 E2E 路径 | PASS | 原短请求一致性与完整运行结果已归档。 |
| C H20032 native | PASS | 固定 workload 的 clean 参考已完成。 |
| D 首版 H200 profiles | PASS | 首版实测数据已完成，后续算子修正单列。 |
| E 最终 H20032 校准 | TODO | w01_q2 为探索结果；正式接受仍缺输入和完整验证。 |
| F H20064 native | PASS | clean780s参考已完成。 |
| G 最终 H20064 校准 | TODO | 最终10% gate未关闭。 |
| Item3 host attribution | PASS | 原DP4 profile与接受已完成。 |
| Item4 join、边界、w02判定 | PASS | 原G/E均收齐；E否决cadence，维持关闭。 |
| Item5 timeline与阶段归因 | PASS | 50组归因完成，不重跑。 |
| Item5 修正后的G接受 | TODO | 与Item2b共享有效算子输入依赖。 |
| Item2b E/L2/A3/D/C源码与CPU | PASS | ordinary review、77/77、519/519已有证据。 |
| Item2b stage04原生收取 | PASS | 2304cells、10/10文件一致，原作业终态已归档。 |
| Item2b有限数值评估 | PASS | 九模型已拟合；KERNEL_ONLY336/336支持、count误差零。 |
| Item2b source-support工具能力 | PASS | 零review findings；完整构造CLI验证624queries符合预期。 |
| Item2b 实际128-request输入清单 | TODO | 原source02 PIDs持续推进，完整输出未完成。 |
| Item2b 实际measured-support缺口 | TODO | 单一collector50581已等待原运行，未输出实际清单。 |
| Item2b 必要算子补测 | TODO | 等实际tuple清单；不提交历史stage或扩大有限包的覆盖声明。 |
| Item2b position schedule与routing | TODO | balanced清单不能证明position schedule覆盖。 |
| 用户要求的磁盘清理与OSS归档 | PASS | 五归档和恢复索引已完成，约224GB可用；本轮不重复。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** checkpoint_2026-10-30_storage_recovery.md数值完成记录至本轮source-support验证｜**当前前沿：** 原source02输入收取、实际support缺口。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 两工具和一次CLI验证直接补齐当前输入/support验收；验证完成后转入实际collector。 |
| D2 细节反复重试 | CLEAR | optional-key原因已明确；没有重启source02，也没有重试429审查。 |
| D3 支线问题修补 | CLEAR | 不动其他session或六项deferred工作。 |
| D4 可并行任务停滞 | CLEAR | 两个原inventory并行；review/CLI与其并行，G/E有真实数据依赖。 |
| D5 超范围镀金 | CLEAR | 无core、registry机制或新定价方式；工具只输出需求与支持状态。 |
| D6 分析空转 | CLEAR | 可执行工具与624-query调用验证已完成；下一动作是收取原运行，未重做已完成分析。 |
| D7 路线违背 | CLEAR | D31.10、balanced基线、cadence-off和零GPU操作均保持。 |

**文档检查：** S1/S2/S3/S4/S6未发现新增缺陷。S5：measurement_plan_2026-10-29_item2b_curves.md的顶部仍称stage04在运行，和终态收取及有限数值结果冲突；已加入权威当前段落，并明确旧段落为历史。
**归因：** 无执行偏离；S5为长任务中的过时状态。

## 3. 纠正建议

**分支：** B：存在过期文档，先更新文档再继续。

**文档更新（先执行）：**
1. measurement_plan_2026-10-29_item2b_curves.md：将首包标记为终态和有限评估完成，下一步为实际输入清单；保留原recipe，禁止重提（可直接执行，已完成）。
2. plan/progress/summary/handoff及当前报告：记录review、构造CLI的范围和原collector50581，明确完整128请求仍未验收（可直接执行，已完成）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 原source02 ‖ 原source02：collector50581收取两份完整128请求的P/D输入 → 完成标志：完整请求/token计数和输入文件齐备。
2. 实际support：沿真实family/native/width选择枚举每个tuple → 完成标志：每个需求有实测支持或明确补测项。
3. 必要补测：复用既有descriptor/stage owners，新的stage先verify/dry run，再Pi → 完成标志：目标tuple的CV/count/held-out及support成立。
4. position schedule与G/E：验证其实际覆盖再接受routing并clean重跑 → 完成标志：D31指标接受，默认77/77保持。

**暂缓事项：** DP2 probe开关对照、moe_dp4_late_join、七个selector失败、FP8 warning、PREFILL output host time、模拟器耗时 → 沿用plan.md的deferred条目。

## 4. 最值得关注的 3 点

1. 原两组CPU模拟仍在运行；985/664个已flush forward和29/21个见到的请求ID均不是完整请求验收。
2. 新工具与构造CLI已验证；实际缺口仍等待原inventory，不将336/336有限支持当成完整canonical覆盖。
3. stage04终态和数值工作已完成；下一份GPU包只补实际所需tuple，保持B不变和cadence关闭。
