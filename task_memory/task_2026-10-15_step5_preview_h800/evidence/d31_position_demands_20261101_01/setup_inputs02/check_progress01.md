## 1. 规划完成情况

**Modification History**

| Date | Change |
| --- | --- |
| 2026-11-01 | 核对 Simulator setup 的 cache 输入；保留原初始化和唯一 consumer，清理完成后停止侧任务。 |

**汇总：** PASS 6｜BLOCKED/FAILED/SKIPPED 1｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Item 2b source/CPU 修正 | PASS | cabcff41；原160项回归与77/77 fidelity复用 |
| 六份 candidate 数值审核 | PASS | 原2205/2219 qualified/supported；没有重新拟合 |
| support02 与保存结果审核 | PASS | 原444402查询与19/10 missing keys保留 |
| 实际 position observer 入口 | PASS | b05240cf；原独立review02与30项检查已闭合 |
| Simulator setup 的 cache 输入 | PASS | setup_inputs02/result.json；四role的34配置项、quant signature及四FFN identity均未改变 |
| 原 exact-config manager/cache 初始化 | TODO | 原PID3691163/3691192继续；唯一consumer119660等待 |
| 实际 Simulator 与完整 position coverage | TODO | 实际cache loads和初始化尚未验证 |
| 完整兼容 profiling 输入 | TODO | 所有PREFILL/source96/L2、CV exclusions与BF16限制保留 |
| Routing review | TODO | 依赖兼容输入及完整实际coverage |
| 新 clean G/E | TODO | 尚无新结果；不能用setup检查代替 |
| G当前10%终验 | FAILED | w01_q2仍8/14；E14/14仍为exploratory |
| 用户要求的并行新文件清理 | PASS | cleanup03零候选、零删除、零allocated bytes；检查已结束 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** b05240cf observer闭合至setup_inputs02完成｜**当前前沿：** 原cache初始化、唯一consumer的实际Simulator结果。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 一个有界检查回答handoff中的cache身份问题；闭合后不扩展checker |
| D2 细节反复重试 | CLEAR | 初次checker假设动态replica字段已存在；只修正读取方式，保留原失败；无fit/runtime重启 |
| D3 支线问题修补 | CLEAR | 清理由用户明确要求，有限范围检查后结束；未恢复六项暂缓工作 |
| D4 可并行任务停滞 | CLEAR | 原两路cache、setup核对及清理并行；runtime仍由原consumer等待对应终态 |
| D5 超范围镀金 | CLEAR | 无frontier改动、新配置或schema；只保留当前问题的检查结果 |
| D6 分析空转 | CLEAR | setup结果已有四role的明确结论；后续必须读实际Simulator结果，不能继续静态讨论 |
| D7 路线违背 | CLEAR | 不改hash、不绕过CV、不提前routing/G/E；D31.10、queue2、cadenceoff和B保持 |

**文档检查：** S1–S6均未发现本窗口的新缺陷；原normal_init02与唯一consumer状态仍与实际一致。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。

**需停止的偏离行为：** 无。

**接下去的路线：**
1. 消费原normal_init02和唯一consumer的终态 → 完成标志：原初始化结果及cache保留，每份成功cache只执行一次实际runtime。
2. 区分初始化失败、首个实际position/operator拒绝与完整128-request运行 → 完成标志：实际记录核对完成；setup不代替cache loads，拒绝前缀不代替后续需求。
3. 处理真实需要的兼容输入 → 完整position coverage → routing review → clean G/E；所有原数值、CV和10%门槛保持。

**暂缓事项：** 六项非主线工作与已关闭CV诊断继续保留plan.md的原记录；清理不再扫描旧sparse logs。

## 4. 最值得关注的 3 点

1. Simulator setup会新增cluster_num_replicas=1，但当前cache使用的配置和FFN身份均不改变；实际cache-load结果仍待原consumer。
2. 原两路初始化和唯一consumer持续运行；不要因为这个检查建立替代fits或runtime。
3. 当前仍没有新G/E；所有19/10缺口、whole-frame exclusions和PREFILL精度限制继续约束后续准入。
