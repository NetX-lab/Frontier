**ACCEPT（targeted implementation review）：assembly F001 已关闭，无剩余代码 blocking finding。49-partition fit 仍等待既定 consumer 与真实1176行原预测复现。**

2026-10-31，独立 Codex 对照已接受的 H20064 generation-specific assembly design，完成 `fa636dd7` 之后 origin 扩展及本轮 F001 修复的 scoped review。当前 `tests/integration/step5_pd/moe_qualified_models.py` SHA256：`e967e46ba337fff14b140f68ea8dfde202a961242ea8d23d1f53270dd05442ed`；对应 unit test SHA256：`eeaa54d17dc3d8da4c63dc2ed52aaf8ff069498af00753deb214ebffa6e2a405`。

**F001 关闭依据：`moe_qualified_models.py:72,171,176,193,316`。**

Manifest 先登记完整 partition→origin；旧 partition 缺失时保留该映射，identity 冲突记录在 `pairing_errors`，两者均不再中断清单构建。原评估行仍由所选 partition 的 origin 选择，旧 width64 行被排除。`paired_partition` 在 fit 的既有 `try` 内、`original_model` 和 `heldout_binding` 中统一拒绝未配对 partition；错误早于 trainer 和输入查找，沿既有边界输出 unpaired，健康 origin 可以继续。

Receipt、manifest 和 source reference 的 hash 检查保持。单源路径初始化空 `partition_origins`/`pairing_errors`，沿用相同函数；本轮修复没有引入跨 origin 替代身份、输入或 actual 的路径。

已检查新增测试源码与 `fault_tests05.log`：12项 PASS / 1.49s。参数化测试通过真实 `load_case` manifest 分支与 `evaluate_heldout`，替换外部引用读取、generation loader 和预测，覆盖正常、缺失旧 partition、identity 冲突：均保留两行 actual `0.005/0.02`、原 quality/CV，排除旧 width64 的 `999`；故障行 unpaired，健康行继续。另一测试调用真实 `heldout_query` 身份检查，交换新 generation 的候选模型为旧 generation 模型后仅该行 unpaired，且没有旧预测残留。原8项故障测试一并 PASS。Reviewer 仅读取日志，未重复执行这些测试。

此前 scoped 检查结论保留：正常路径按完整 partition key 选定 origin，冻结输入、expert counts 和旧模型均沿同一 origin 查找，config equality 已检查。复制 cache 使用新 output 目录并拒绝文件名覆盖；完整 measurement/layer 对照、round-trip 读取和逐行结果分类沿用既有实现。Standards 无独立 finding。

真实1176行原预测复现仍按 Parent 计划等待 exporter/consumer receipt；本 review 没有将该尚未完成的检查计为 PASS。Synthetic 回归证明本次 origin 选择和故障处理，实际1176行的输入/API/预测复现由既定检查确认。

本次实现 review 完成。Main 继续既定 consumer 与1176行无 refit 复现，随后按 accepted design 执行49-partition fit。此前 `fa636dd7` 单源实现的接受结论保持。本 reviewer 未启动 fit、扫描真实 CSV、操作平台、修改 core 或实现文件。
