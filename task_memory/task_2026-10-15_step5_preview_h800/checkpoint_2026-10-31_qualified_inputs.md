## 1. 规划完成情况

### Modification History

| Date | Change |
| --- | --- |
| 2026-10-31 | width64 数值审查已完成；当前推进受影响 support、新 qualified 模型和64卡输入组装。 |
| 2026-10-31 | 对照实际 width64 作业、qualified-input 导出和并行归档更新下一步。 |

**汇总：** PASS 10｜BLOCKED/FAILED/SKIPPED 1｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D、F 基础运行 | PASS | plan.md 的 native、profile 和基础模拟证据 |
| Item3 host correction | PASS | 已完成测量和实现 |
| Item4 queue2 | PASS | w01_q2 已采纳 |
| Item4 cadence 验收 | FAILED | E w02 不满足采纳条件，默认关闭 |
| Item5 device/collective 归因 | PASS | 已完成，collective B 未采纳修正 |
| Item2b E/L2/A3/D/C 与 role input 实现 | PASS | clean359e142a；77/77 和519/519 |
| 原 H20032/64 fit 与 support 分析 | PASS | 两原始分析完成，保留缺口，未宣称全覆盖 |
| width64 设计、stage 与唯一提交 | PASS | 05027511；10:25:56UTC Succeeded/PASS、launcher0 |
| width64 新数值与独立 review | PASS | 七分区、160个合格预测、最大9.09%，保留两个source缺口 |
| width64 受影响 support | TODO | 原consumer处理2054组/172536查询，未重启 |
| qualified-model 新数值证据 | TODO |1134原查询已复现，review/8tests完成；首个7分区fit已完成，其余4份待运行 |
| qualified-input 导出与生产消费者验证 | PASS | 五份全部通过；12480frames/14306observations |
| 用户要求的并行归档/清理 | PASS | 十个云端文件哈希一致；本轮原raw清理释放6.202GiB |
| compatible inputs、实际 position schedule 和 routing review | TODO | 依赖完整可用输入，原 source96/PREFILL/L2 缺口保留 |
| clean E/G 最终精度 | TODO | G8/14；E14/14、最大5.36%，仍为探索结果 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 39895e0b至width64独立数值review完成｜**当前前沿：** 原support、新qualified模型、H20064输入组装

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 导出和消费者检查解决 raw CSV 会重新引入拒绝行的具体输入问题；不改 core 或泛化工具 |
| D2 细节反复重试 | CLEAR | 原测量、fit和support未重跑；新runner的CSV rank和counts API错误分别根据原始异常修复，原1134查询复现PASS |
| D3 支线问题修补 | CLEAR | 归档/清理由用户明确要求，原六项仍暂缓 |
| D4 可并行任务停滞 | CLEAR | 原support、实现review、H20064组装准备和清理检查并行 |
| D5 超范围镀金 | CLEAR | 无新 core flag/schema，无重做已通过 fidelity |
| D6 分析空转 | CLEAR | width64数值review完成，新runner已复现1134查询且首个新fit完成 |
| D7 路线违背 | CLEAR | 本机 personal StepMind，D31.5/D31.10 及资源约束保持 |

**文档检查：** S5：plan/summary仍把已完成width64 collector/fit列为待收集；已按10:44UTC review更新。S1–S4、S6未发现有证据支持的缺陷。
**归因：** 无。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续

**文档更新（先执行）：**
1. plan.md、summary.md、handoff_prompt.md、progress.md：记录width64 collector/fit已完成、原support仍在运行及新evaluator验证状态，避免下一次接续重复启动（可直接执行，已完成）。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. qualified inputs导出/消费者/云归档已完成；下一步核查既有heldout实际值和冻结输入能否覆盖新模型评估，再按原trainer拟合受影响输入。完成标志：保留所有原评估行、真实新模型误差和明确缺口，不借用旧source模型精度结论。
2. 并行：原support ‖ 新qualified模型 ‖ H20064输入组装。完成标志：172536查询完整状态；五份新输入保留1134评估行；64卡输入逐分区绑定对应generation。
3. 根据实际未覆盖输入完成兼容输入与实际 position schedule，再进行 routing review 和 clean G/E；最终以 D31 四指标10%要求判定。

**暂缓事项：** 原六项和已关闭的 source96/PREFILL/L2 CV 重试 → plan.md 与既有 review；如仍阻塞完整输入，记录具体事实，不以重复测量或阈值放宽替代解决。

## 4. 最值得关注的 3 点

1. 当前没有新 G/E 精度结果；profiling 质量、输入兼容性和 E2E 验收是不同证据。
2. 完整 frame 筛选会改变部分 source 观测子集；相同 key availability 不代表模型或时延不变。
3. width64作业/collector已结束；仅support仍在运行。两个CV source缺口保持失败，不为获得通过而重测。
