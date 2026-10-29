## 1. 规划完成情况

Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | 核对 stage03 Failed 与 RCA；新 stage04 只修准确入口导入，完成实际子进程验证后回到测量。 |

**汇总：** PASS 9｜BLOCKED/FAILED/SKIPPED 4｜TODO 5

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| D31 A–D/F 与 E 30% gate | PASS | 当前 plan 的已完成前置。 |
| Item 4 queue=2 | PASS | w01 报告；cadence 未采纳。 |
| Item 5 native timeline | PASS | 384/384，前两窗口覆盖 9–13 requests。 |
| Item 5 phase attribution | PASS | 50 groups、24 checks。 |
| 15–16 requests timeline | SKIPPED | 第三窗口只有 mixed step。 |
| 原 collective allocation | FAILED | control5 后无关 native probe 参数错误。 |
| 原失败 RCA / recovery design | PASS | CPU 复现与 Proceed review。 |
| kernel-count review | PASS | 88 waves、2,654 explicit gaps。 |
| stage02 CPU preparation | FAILED | 错误 fixture 反改输出布局，已拒绝。 |
| stage03 CPU preparation | PASS | 38 checks/dry-run，仅 CPU 覆盖。 |
| stage03 GPU measurement | FAILED | 22 秒后因 tests.integration 导入退出，零测量。 |
| stage03 exact-job RCA | PASS | 两个 traceback；launcher 退出，四个云目录不存在。 |
| stage04 import repair / verification | PASS | 39 checks，真实入口失败/成功对照和 lead 独立验证。 |
| 四段 collective 测量 | TODO | 新 stage 验证之后。 |
| Item 5 correction/G rerun | TODO | 无新价格准入。 |
| Item 4 step 4 | TODO | 用户要求在 Item 5 后。 |
| Item 2b 剩余修正 | TODO | 共用修正一次完成。 |
| E/G 最终 10% acceptance | TODO | G 6/14 未过，E exploratory。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D2；入口纠正已完成，下一步回到测量。
**检测窗口：** collective launcher 恢复开始至 stage03 RCA 完成｜**当前前沿：** Item 5 配对测量

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 准确入口修复直接清除测量阻塞，不扩大共享工具。 |
| D2 细节反复重试 | HIT | stage02 fixture 与 stage03 导入先后阻塞同一测量；38 项模拟检查未覆盖实际环境入口。 |
| D3 支线问题修补 | CLEAR | 六个 deferred 项未动，误写日志副本只记录不扩展清理。 |
| D4 可并行任务停滞 | CLEAR | 用户明确要求顺序 5→4→2b；RCA 与新 CPU 修复独立并行。 |
| D5 超范围镀金 | CLEAR | 不加依赖、共享 schema 或 simulator 分支。 |
| D6 分析空转 | CLEAR | 新 traceback 已导出具体修复和可推翻的 CPU 假设。 |
| D7 路线违背 | CLEAR | 已改为 collective-only；保持 D31.5/D31.10。 |

**文档检查：** S5：plan/summary/handoff 仍称 stage03 待提交，与 12:12:36 UTC Failed 回执冲突；已更新。S1–S4/S6 无明显缺陷。
**归因：** D2 执行偏离；现有计划要求验证实际运行入口，前次覆盖不足。

## 3. 纠正建议

**分支：** B：spec/tickets 存在缺陷，先更新文档再继续。

**文档更新（先执行）：**
1. plan/progress/summary/handoff：改为精确 Failed、零行和已退出 launcher；记录 stage04 入口修复与验证边界（可直接执行，已完成）。
2. collective test report：保留 CPU PASS 的局限、原始异常和 RCA 覆盖，不能把 Pi exit 0 当测量通过（可直接执行，已完成）。

**需停止的偏离行为：**
- D2：停止只靠模拟检查确认可运行；以实际 CLI 子进程和准确 worker 路径验证已观测的导入问题。通过后停止扩展 harness，使用新 stage 回到测量。

**接下去的路线：**
1. stage04 已完成：旧入口可复现失败，新入口在同一环境通过；39 checks/dry-run PASS，旧 stage 完整保留。
2. 经 Pi 提交一次 32-H200 非抢占作业：四段完成、身份核验、30/36/36/36 行及 16 exits。
3. 用已有分析器判定 burst 假设与价格作用范围：有算子/collective 因果证据后才设计、review、修正、测试并重跑 G，再 Item 4/2b。

**暂缓事项：** 六个用户列出的项，以及误写的日志副本清理，保留在 plan/handoff 与本轮 test report。

## 4. 最值得关注的 3 点

1. 此次是 launcher 导入失败，零测量；已完成的 native timeline 不重跑。
2. 验证必须触达真实启动入口；不能继续用更多模拟检查掩盖环境差异。
3. 新实验只判断 burst 假设，不自动采用新统计量或价格；G/E 最终验收仍未完成。
