**Modification History**

| 日期 | 修改 |
| --- | --- |
| 2026-10-30 | 完成数值评估后复查：coverage 为当前主线，新增分析归档完成。 |
| 2026-10-30 | 核对 D31 当前进度，记录磁盘恢复完成与剩余数值分析，修正过时作业状态。 |

## 1. 规划完成情况

**汇总：** PASS 12｜BLOCKED/FAILED/SKIPPED 0｜TODO 4

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| A 文档主线重置 | PASS | plan.md 的 D31 主线已建立。 |
| B Frontier 快速 E2E 路径 | PASS | 原有短请求一致性和运行结果已记录。 |
| C H200 32 卡 native | PASS | 已有完成的固定 workload 和请求指标。 |
| D 首版 H200 算子 profiles | PASS | 2026-10-26_h200_profiles 报告；后续修正单列。 |
| E 最终 32 卡校准 | TODO | 探索结果接近；新算子输入和正式接受尚未完成。 |
| F H200 64 卡 native | PASS | 已有 clean 780 s 参考。 |
| G 最终 64 卡校准 | TODO | w01_q2 和 w02 均未关闭最终 gate。 |
| Item 3 host attribution | PASS | 已完成原 DP4 probe 与 profile 接受。 |
| Item 4 join、host 边界和 w02 评估 | PASS | 原 G/E 均收齐；E 否决 cadence，保持关闭。 |
| Item 5 native timeline 和阶段归因 | PASS | 原 DP4 capture 与归因已完成，不重跑。 |
| Item 5 修正后的 G 接受 | TODO | 与 Item 2b 的有效算子修正共享依赖。 |
| Item 2b E/L2/A3/D/C 源码与 CPU 验证 | PASS | 已有 ordinary review、77/77 和 519/519；无 core 新改动。 |
| Item 2b stage04 原生数据收取 | PASS | 原 job Succeeded，2,304 cells、10/10 文件哈希一致。 |
| Item 2b 数值评估 | PASS | resume02 完成；复用六个旧缓存，KERNEL_ONLY 336/336 查询有支持，误差与 count 均记录。 |
| Item 2b canonical coverage 与 routing 接受 | TODO | 构造的合法 context6162 查询已确认缺少 count-domain 支持；其余 P/D、DP2/DP4 输入待列清。 |
| 用户要求的磁盘清理及归档 | PASS | 199 目录删除；五包 8,375 文件全部 SHA256 校验通过。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 7cef81ad 存储恢复检查至数值评估完成｜**当前前沿：** canonical 输入清单与 measured coverage 缺口

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 清理由用户明确要求，解除实际 ENOSPC；完成原四包后回到分析；完成结果随后归档。 |
| D2 细节反复重试 | CLEAR | 同一 ENOSPC 只做一次存储修复；完成模型从缓存载入。 |
| D3 支线问题修补 | CLEAR | 存储是用户当前请求，同时是 Item 2b 的实测阻碍。 |
| D4 可并行任务停滞 | CLEAR | 归档与恢复分析同时完成；G/E 仍依赖完整有效输入。 |
| D5 超范围镀金 | CLEAR | 未增加产品功能、参数或 core 修改。 |
| D6 分析空转 | CLEAR | 数值结果和 context6162 拒绝形成明确补测依据；没有重复 timeline/host 诊断。 |
| D7 路线违背 | CLEAR | 无新 GPU 提交、价格发布或 whole-step lookup。 |

**文档检查：** S1–S6 均未发现新增缺陷。上个 checkpoint 的 S5 已修正；本次 plan/summary/handoff 与完成结果一致。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动

**需停止的偏离行为：** 无。

**接下去的路线：**
1. Item 2b coverage：从当前源码与 workload 得出实际 P/D 输入清单，按 topology、width、gating context 和 ordered counts 列出缺口 → 完成标志：每个目标分区有明确支持或对应补测项。
2. Item 2b 测量：沿既有审核设计补齐所需算子 cells → 完成标志：样本/CV、held-out 与 source scope 都有实测记录，完整 coverage 成立。
3. Item 5/2b：切换已验证输入后重跑 G/E → 完成标志：按 D31 gate 接受，默认 fidelity 保持 77/77。

**暂缓事项：** DP2 probe 对照、moe_dp4_late_join、七个 selector 失败、FP8 warning、PREFILL output host time、模拟器耗时 → 沿用 plan.md 暂缓条目。

## 4. 最值得关注的 3 点

1. 用户要求的磁盘清理完成；五份 OSS 包逐文件一致，1,168 个大文件删除后仍有恢复索引和拟合缓存。
2. 原生有限模型已完成数值评估；active FP8/BF16 最大误差为 8.4460%/12.6176%，没有发布新价格。
3. context6162 的实际模型拒绝证明有限 count domain 仍有缺口；下一步是目标输入清单与补测，不能直接把该包作为完整 G/E 输入。
