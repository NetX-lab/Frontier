## 1. 规划完成情况

### Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | 自检冻结输入和 key 检查后的准备路线。 |

**汇总：** PASS 2｜BLOCKED/FAILED/SKIPPED 0｜TODO 3

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| source/recipe | PASS | clean604、已初始化 submodule、accepted recovery 已检查 |
| links/config | PASS | frozen_manifest02：六映射、逐字段差异 |
| seed/key inventory | TODO | 四个 KO 样本全部 miss；非 MoE 样本尚未完成 |
| executable binding | TODO | 输入已固定，可直接准备；不得执行 |
| final static acceptance | TODO | 等待清单和 recipe 文件 |

## 2. 偏离检测

**结论：** 已偏离：命中 D2。
**检测窗口：** 输入冻结至今｜**当前前沿：** 种子清单、recipe binding。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | key seam 是请求的直接验收手段 |
| D2 细节反复重试 | HIT | inventory 三次失败，核心准备状态未改变 |
| D3 支线问题修补 | CLEAR | 未修复源码的 import 问题 |
| D4 可并行任务停滞 | CLEAR | 用户明确禁止 delegation，单线程受限 |
| D5 超范围镀金 | CLEAR | 未新增 flags、hash 或兼容分支 |
| D6 分析空转 | CLEAR | 已形成四组 final-config miss 的实证 |
| D7 路线违背 | CLEAR | 未启动 initializer、fits、runtime 或 publication |

**文档检查：** S5 progress 原仍标输入准备中，与 frozen_manifest02 不符；已更新。S1–S4、S6 未发现明显缺陷。
**归因：** D2 执行偏离。

## 3. 纠正建议

**分支：** B：文档需反映最新冻结状态。

**文档更新（先执行）：**
1. requirements/progress：记录后续 cache-config 决定及冻结/key 证据（可直接执行，已应用）。

**需停止的偏离行为：**
- D2：停止继续试探非 MoE hash；仅按已检查 trainer 的 plain-name 机制修正一次。若仍不匹配，诚实标未验证并继续必需 recipe。

**接下去的路线：**
1. 清单：只选择已证实匹配的 seeds；当前零；完成精确名称冲突检查。
2. recipe：复用原 seed-copy 和普通 missing-key fitting；保留安全断言；不执行。
3. 静态验收：报告 final options hashes、命令顺序和 7200s 超时风险。

## 4. 最值得关注的 3 点

1. 四组 KO duration/count 的 final-config hash 均改变，不能承诺 warm load。
2. 当前没有已证明匹配的 seed；普通初始化可能比此前 recovery 昂贵。
3. A admission、实际位置覆盖、routing 和 G/E 仍未完成；仅准备不能关闭这些 gate。
