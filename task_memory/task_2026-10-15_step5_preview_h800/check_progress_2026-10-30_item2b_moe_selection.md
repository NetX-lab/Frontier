**Modification History**

| 日期 | 修改 |
| --- | --- |
| 2026-10-30 | 完成筛选小步自查，停止辅助核对重试，保留原采集并明确L2 linear实测待完成。 |

## 1. 规划完成情况

**汇总：** PASS 15｜BLOCKED/FAILED/SKIPPED 0｜TODO 8

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| A 文档主线重置 | PASS | D31已采纳。 |
| B Frontier快速E2E路径 | PASS | 原运行及一致性验证完成。 |
| C H20032 native | PASS | clean参考已完成。 |
| D 首版H200 profiles | PASS | 原输入已验证，补测单列。 |
| E 最终H20032校准 | TODO | w01_q2仍为探索结果。 |
| F H20064 native | PASS | clean780s参考已完成。 |
| G 最终H20064校准 | TODO | 10% gate尚未关闭。 |
| Item3 host attribution | PASS | DP4已接受。 |
| Item4 join、边界及w02判定 | PASS | E否决cadence，关闭该候选。 |
| Item5 timeline及归因 | PASS | 原50组归因已完成。 |
| Item5修正后的G接受 | TODO | 等有效算子输入。 |
| Item2b E/L2/A3/D/C源码与CPU | PASS | 原review、77/77及519/519保留。 |
| Item2b stage04收取 | PASS | 原2304cells及终态已验证。 |
| Item2b有限MoE数值评估 | PASS | 原336/336支持和缓存保留。 |
| Item2b source-support能力 | PASS | 原0ee9be6f与构造CLI已验证。 |
| Item2b补测stager能力 | PASS | 原9723ea6f已commit。 |
| Item2b补测筛选能力 | PASS | 当前反例、入口、受影响dry run、7/7及review完成。 |
| Item2b实际128-request输入 | TODO | 两个原source02仍运行。 |
| Item2b实际support缺口 | TODO | 唯一collector等待完整输入。 |
| Item2b必要MoE补测 | TODO | 等实际缺口；工具已可用。 |
| Item2b L2 linear实测 | TODO | design的复测要求仍在；stage04只测了MoE。 |
| Item2b position schedule及routing | TODO | balanced输入不证明未来schedule覆盖。 |
| 用户要求的清理及OSS归档 | PASS | 原归档保留，本轮仅移除14个已验证的派生CSV。 |

## 2. 偏离检测

**结论：** 已偏离：命中 D2；最终辅助核对已收尾，须停止继续重写验证脚本。
**检测窗口：** 前次moe_stage checkpoint至当前筛选验证｜**当前前沿：** 原source02收取、实际补测与既有L2 linear实测。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | selector直接减少必要补测，并在当前交付停止扩展；失败核对归入D2。 |
| D2 细节反复重试 | HIT | 新辅助脚本接连遇到API、tuple/JSON和dry-run日志解析错误；一度反复修改报告入口，真实补测尚未启动。参见本轮报告的failed auxiliary checks。 |
| D3 支线问题修补 | CLEAR | 原六项deferred未动；清理属于用户授权。 |
| D4 可并行任务停滞 | CLEAR | 两个原inventory持续推进且未重启；下一步利用等待时间检查已要求的独立L2 linear实测。 |
| D5 超范围镀金 | CLEAR | 无core、profile schema或新定价功能。 |
| D6 分析空转 | CLEAR | 本轮形成可用selector及明确缺证据状态；随后不再新增泛化分析。 |
| D7 路线违背 | CLEAR | D31.10、cadence-off、B不变及资源/目录约束均保持。 |

**文档检查：** S5 `plan.md` Immediate continuation仍要求commit已完成的9723ea6f stager，未反映当前selector交付；直接更新。S1–S4/S6未发现新的明确缺陷。L2 linear实测属于既有设计要求，须与已完成的有限MoE测量分开记录。
**归因：** D2 执行偏离；遵循既有工具并先读取实际输出格式可避免辅助核对重试。

## 3. 纠正建议

**分支：** B：存在当前状态文档陈旧，先更新后继续。

**文档更新（先执行）：**
1. `plan.md` Immediate continuation、`summary.md` Next及`handoff_prompt.md`：记录selector已验证，下一步改为原采集与实际补测（可直接执行）。
2. 同一主线状态：明确L2 linear实测仍待完成，原stage04只覆盖MoE（可直接执行；不改变范围或接受条件）。

**需停止的偏离行为：**
- D2：停止重写辅助核对脚本和重跑已完成的fits/fixtures；改为读取现有collector与实际profiler输出。

**接下去的路线：**
1. Commit已验证的selector/analysis入口及记录 → 完成标志：只包含本步文件，review与7/7已记录。
2. 并行：保留原source02/唯一collector ‖ 检查并推进既有L2 linear复测 → 完成标志：完整128请求及准确tokens；L2实际行的timing/count/CV合格。
3. 实际MoE缺口及必要补测 → 完成标志：新stage verify/dry run、Pi实测、count及held-out支持成立。
4. Position schedule与clean G/E → 完成标志：routing前实际coverage成立，D31指标接受，默认77/77保持。

**暂缓事项：** 原六项deferred继续记在plan.md；不增加observer/census或whole-step定价。

## 4. 最值得关注的 3 点

1. 当前没有新G/E校准结果；软件PASS、planned cells和flushed forwards均不能替代它。
2. D2辅助核对已结束；下一步必须使用实际采集/测量，停止继续工具重试。
3. 原采集仍在推进；完整coverage必须收取，独立的L2 linear复测也不能被有限MoE结果覆盖。
