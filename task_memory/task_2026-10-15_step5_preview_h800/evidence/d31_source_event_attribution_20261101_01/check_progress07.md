## 1. 规划完成情况

**汇总：** PASS 14｜BLOCKED/FAILED/SKIPPED 4｜TODO 2

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Item 2b 已接受的 source/CPU 修正 | PASS | cabcff41；原 160 项检查和 77/77 fidelity 沿用 |
| 六份 candidate 数值审核 | PASS | 2205/2219 qualified/supported |
| support02 和保存结果审核 | PASS | 19/10 个缺失 key 和整帧排除都保留 |
| 原 position observer 能力 | PASS | 原审查结论和 30 项检查已接受 |
| Simulator setup cache 输入 | PASS | 沿用原 setup 检查 |
| 原终态和完整 pickle 清单 | PASS | 原 exit124 和 consumer1 都保留 |
| 恢复流程的设计、实现和启动 | PASS | 两路各启动一次，并通过独立审查 |
| H20064 normal exact-cache 恢复 | PASS | exit0；301 次 seed load、17 次 fit |
| H20032 normal exact-cache 恢复 | PASS | exit0；336 次 seed load、46 次 fit |
| scheduler DP4 几何修正 | PASS | 实际回归通过 79 项检查；fidelity 77/77 |
| H20032 输入替换设计 | PASS | 独立审查接受；全上下文采集暂缓，输入缺口仍在 |
| 条件 masked-source 同轮诊断 | PASS | exp-1101-133108-318346 成功；200/200 个样本对应成功；所有 event 区间的解释误差 ≤ 0.67 µs；commit cec2c8a2/5a55cf4f |
| cause-B 准入选项量化 | PASS | R1/R2/R3 都能补回 19/19 个 key；结果已交用户 |
| 用户要求的并行新文件清理 | PASS | cleanup07 已处理 |
| 实际 Simulator 和完整 position coverage | BLOCKED | 修正后的 H20064 停在 idle-lane source key，H20032 停在一个 cause-B key；两者都等用户决定 |
| 完整兼容 profiling 输入 | BLOCKED | 等用户决定两件事：cause A 的计价语义、cause B 的 D31.5 规则 |
| Routing review | TODO | 依赖兼容输入和完整的实际 coverage |
| 新 clean G/E | TODO | 还没有新结果 |
| G 当前 10% 终验 | FAILED | w01_q2 仍是 8/14；E 14/14 只作探索性参考 |
| 原 exact-config manager 初始化 | FAILED | 两路原 7200 s 都超时 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** check_progress06 至今｜**当前前沿：** 两项用户决定（cause A 计价语义、cause B 的 D31.5 规则）

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 生命周期检查和 fixture 对照是 GPU 运行前验证诊断的最低成本方式，作业通过后没有再扩展 |
| D2 细节反复重试 | CLEAR | 三轮审查各指出具体缺陷，每个修正都附反例；没有出现调参式重跑；GPU 只提交一次 |
| D3 支线问题修补 | CLEAR | 诊断和 cause-B 量化都在当前前沿上 |
| D4 可并行任务停滞 | CLEAR | cause-B 分析和诊断构建并行进行；其余工作都依赖用户决定 |
| D5 超范围镀金 | CLEAR | 没有价格、准入或 schema 改动；event 区间的解释模型用于给出诊断结论 |
| D6 分析空转 | CLEAR | 诊断项从 TODO 变为 PASS，并得出需要用户决定的明确结论 |
| D7 路线违背 | CLEAR | C01 满足后才执行；C02–C04 落实；只发布观察结果 |

**文档检查：** S1–S6 均未发现明显缺陷。plan/summary 当前指针已更新为两项用户决定。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无

**接下去的路线：**
1. 用户决定 cause A 的计价语义和 cause B 的规则（R1/R2/R3 或不改）→ 完成标志：requirements.md 记录这两项决定。
2. 按决定修改准入代码、补充测试，重新生成 verdict 和 export → 完成标志：29 个缺失 key 按决定补齐或明确排除，受影响的测试通过。
3. 新 runtime 跑出完整的实际 position coverage → routing review → clean G/E；原 10% 终验和所有准入限制保持不变。

## 4. 最值得关注的 3 点

1. cause A 的 event 区间测到的是 host 下发时间，加上它与计时外 L2 驱逐读取之间的竞争；device 时间本身是稳定的。所以只调 CV 阈值解决不了 cause A，需要先定计价语义。
2. cause B 三个规则都能补回 19 个 key，包括 H20032 构造阶段缺的那个；推荐 R2，等用户确认。
3. 主线目前卡在这两项决定上；G 仍是 8/14（10% 标准）。
