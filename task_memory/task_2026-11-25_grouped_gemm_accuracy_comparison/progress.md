# GroupedGEMM comparison progress

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-25 | Found the archived comparable table, froze and ran the holdout, checked 54 prospective route geometries, and completed the two-ticket design. |

- **01 completed.** `git ls-remote https://github.com/casys-kaist/LLMServingSim refs/heads/main` matched local `4c7f0ad9bf72dbcb216fcb901117447fe8faa44a`; Frontier baseline `89ccc143`. Checked the v0.28 DSV4 image pin and source, then located the 902-row H200 **0.10.2** C6 table with both feature sets, 20 repeats and 4 kernels. Selected it to avoid a new measurement for the first result. Fixed policies/split in `plan.md` before scoring. Directly importing the whole Frontier predictor package in system Python pulled in missing `fasteners`; no dependency changes: use the existing independent feature module and sklearn/SciPy for these estimator-only comparisons. Measured kernel labels, input identity, native numerical parity and `holdout.csv` results verified as recorded in the [test report](test_report_2026-11-25_grouped_gemm_holdout.md). Independent CSV readback checked absolute errors and absence of errors for refusals.
- **02 design/CPU complete; timed run pending.** The original hot alternative `(16,32,6)` activated only 21 experts with the proposed fixed-hot rule; replaced the A=32 hot calibration alternative with A=16. The initial six test pairs all crossed a padding boundary; selected a milder hotspot for exactly one pair to isolate what the 14-feature representation adds at identical padding. The geometry check in the report now passes for all 54 cases. No new GPU job or profiler framework. The raw performance order of the new full-call and strong-skew cases is unknown.

## 1. 规划完成情况

**汇总：** PASS 1｜BLOCKED/FAILED/SKIPPED 0｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| 01 四个 kernel 的样本外对照 | PASS | 676 条盲测、两种等预算训练策略，逐行结果已写入。 |
| 02 完整 expert 调用与热点对照 | TODO | 方案和可行性已验证；未采新 GPU 标签。 |

## 2. 偏离检测

**结论：** 未偏移，正常推进。**检测窗口：** 选定版本至交付。**当前前沿：** 02 实测；本次交付为设计和可复用数据的首轮结果。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 01 一个 CPU 分析脚本，02 复用已有 fused_experts bench。 |
| D2 细节重试 | CLEAR | 02 的几何与 padding 检查各解决一个不同问题。 |
| D3 支线问题 | CLEAR | 不修公共 profiler，不移植 0.31。 |
| D4 并行停滞 | CLEAR | 硬件与源码核查、训练表与特征检查同时推进。 |
| D5 超范围 | CLEAR | 单设备、单精度，未新开 GPU。 |
| D6 分析空转 | CLEAR | 版本选择直接导出实测对照和后续具体样本。 |
| D7 路线违背 | CLEAR | 按 N 隔离，模型不读取盲测标签。 |

**文档检查：** S1–S6 当前均无明显缺陷；已纠正 02 初稿不可实现的 A=32 热点样本。**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。**需停止的偏离行为：** 无。

**接下去的路线：** 02 若进入实测，先复用现有 bench 验证 rank 掩码、计时边界和 block，再采 54 个条件；以 12 条配对盲测和 2 条 coverage 探针完成。没有为本次设计提交 GPU 作业。

## 4. 最值得关注的 3 点

1. Native 可预测范围依赖训练坐标覆盖，不能把稀疏均衡采样的 40.4% 写成其固有限制。
2. 混合训练时共同区间 native 误差最低，但 Frontier 返回的测试点更多；小 N 的共同样本很少。
3. 现有结果针对四个计算 kernel；完整调用和固定远端路由后的本地热点效应仍是 02 的问题。
