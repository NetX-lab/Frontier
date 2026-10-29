## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Apply the fixture-loop correction; stage03 passes 38 checks and is ready for the measurement. |
| 2026-10-29 | Reconcile failed collective allocation, completed RCA/count review, and the recovery route. |

**汇总：** PASS 7｜BLOCKED/FAILED/SKIPPED 3｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D/F 与 E 30% gate | PASS | plan.md Current plan 的已完成前置。 |
| Item 4 queue=2 | PASS | w01 报告；cadence 未采纳。 |
| Item 5 native timeline | PASS | 384/384，9–10 和 12–13 requests 覆盖。 |
| Item 5 phase attribution | PASS | 50 groups、24 tests、closure <0.007 us。 |
| 15–16 requests timeline | SKIPPED | 第三窗口只有 mixed step，保留覆盖限制。 |
| 原 collective allocation | FAILED | control5 后 native probe 参数错误；30/0/0/0 行。 |
| 失败 RCA | PASS | Pi 原始日志与 CPU parser 复现一致。 |
| kernel-count review | PASS | 88 waves、2,654 explicit gaps，旧计数无效。 |
| stage02 CPU preparation | FAILED | node-zero fixture 错误导致不应采纳的 output-root 改动；已停止并保留。 |
| stage03 CPU preparation | PASS | 真实 prepare_output、38 checks 和 dry-run 通过。 |
| 四段 collective 测量 | TODO | stage03 是唯一候选，尚未提交。 |
| Item 5 correction/G rerun | TODO | 没有准入新价格。 |
| Item 4 step 4 | TODO | 用户要求 Item 5 之后。 |
| Item 2b 剩余修正 | TODO | 共用修正只做一次。 |
| E/G 最终 10% acceptance | TODO | G 6/14 未过，E exploratory。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D2、D7；两项已落实恢复纠正。
**检测窗口：** 上一 collective checkpoint 至 collective03 CPU 验证｜**当前前沿：** Item 5 collective launch scope 与配对测量

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | task-local launcher 是避免无关 probe 的最小恢复；不扩共享 schema。 |
| D2 细节反复重试 | HIT | stage02 的 fixture 多次修订，最终错误改变了生产输出布局；lead 停止该轮，改测真实 prepare_output，stage03 一次验证通过。 |
| D3 支线问题修补 | CLEAR | 无关任务与六个 deferred 项未动。 |
| D4 可并行任务停滞 | CLEAR | 用户要求 5→4→2b；review 与失败记录整理并行。 |
| D5 超范围镀金 | CLEAR | 不增加 simulator 功能或价格输入。 |
| D6 分析空转 | CLEAR | RCA 给出可执行的 launch-scope 修正；kernel review 撤回错误公式。 |
| D7 路线违背 | HIT | 原完整 worker 在 collective 后运行无必要 native qualification，违背 D31.4；其参数错误截断四段实验。 |

**文档检查：** S5：summary/handoff/checkpoint 仍称作业 queued，progress 仍称 RCA/count review pending；已由明确终态和完成证据纠正。S1–S4/S6 无明显缺陷。
**归因：** D2、D7 执行偏离；已有 worker 输出契约和 D31.4 足够明确。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan/progress/summary/handoff：写 Failed、CPU 根因、已退出 launcher、新 stage 依赖；可直接执行，已更新。
2. plan/slope report：撤回约 1,400 和由此推算的缺口，引用已完成 count review；可直接执行，已更新。

**需停止的偏离行为：**
- D7：停止把整个 native qualification worker 当作 collective 实验入口；stage03 已仅调用现有 collective CLI。
- D2：停止用错误 fixture 反向修改生产路径；已改用真实 prepare_output，38 项通过后停止扩展 CPU harness。

**接下去的路线：**
1. stage03 的 CPU 验证已完成 → 提交已验证代码/证据并只使用该 stage。
2. Pi 提交一次新 32-H200 allocation → 四段终态/identity/30/36/36/36 行与 kernel evidence 完整。
3. 判定 burst 假设与 price scope → 有因果证据才修正、review、测试并重跑 G，然后 Item 4/2b。

**暂缓事项：** 用户列出的六项保持在 plan/handoff 中暂缓。

## 4. 最值得关注的 3 点

1. 原始 native timeline 已完成；新的 GPU 工作仅为尚未完成的配对 collective 实验。
2. 2,654 explicit counts 与 inclusive attention scope 使旧 missing-gap 推算失效，禁止常数补价。
3. 新实验只决定 burst 假设，不自动准入 collective statistic 或替换预测表；G 仍未过 10%。
