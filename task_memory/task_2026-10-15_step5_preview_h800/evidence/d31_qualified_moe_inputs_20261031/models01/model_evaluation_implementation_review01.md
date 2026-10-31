**ACCEPT：F001 已关闭，无剩余 blocking finding。剩余四个已验证输入的 fit/eval 通过本次 implementation review，可由 Main 使用当前实现启动。**

2026-10-31，独立 Codex targeted 复核当前 `tests/integration/step5_pd/moe_qualified_models.py`，对照 accepted design 的 Fresh models and unchanged evaluation observations。当前实现 SHA256：`0e6665590d8c0d0da361435f98f4eeb122525c1173639f4da73b9e8d3d2d6d9d`；`tests/unit/test_step5_moe_qualified_models.py` SHA256：`dff3421721b9fe3806ee7a5c99699d239d2021acf27e25274b849bb59064d930`。

**F001 关闭依据：`moe_qualified_models.py:250–254,282–283`；测试第86–115行。**

旧 partition 缺失检查已放入现有 `try`，在筛选和 trainer 调用前抛出 `PairingError`。`part` 先登记，异常处理保留 `pairing_error`，随后实际 evaluation/output 路径写出原评估行。新 partition 重复的断言独立保留，不再阻止旧身份缺失的保留路径。

新增 `test_fit_missing_original_partition_writes_all_observations` 调用真实 `fit_case`，使用单个合成 frame 和被调用即失败的假 trainer。测试从实际写出的 CSV 读回2行，确认两行均为 `unpaired`，actual median/kernel count、CV、quality verdict 保持原字段；summary 记录2行 unpaired，partition 为 unfitted。

已读新增测试源码和 `fault_tests02.log`：完整8项 PASS / 1.44s。Reviewer 没有重复运行测试。另用 `python3 -B` 对当前源码逆向替换这唯一入口改动，所得 SHA256 精确等于上一轮 `a5287fe19ec7cdca1613f345d86bd39d10f08982a845f463d0a22ef0bf1040f3`，确认正常路径和 evaluator 无其他变化。

**已通过的 targeted 检查**

- `PairingError` 在 `ValueError` 前处理；旧 identity carrier 缺失、旧/新完整 measurement identity 与 selected-layer 冲突、gating context/name 冲突均有明确配对失败路径。
- `evaluate_heldout` 遍历原 observations，清除旧 prediction 字段，保留 actual/quality，并分别记录 `unpaired`、缺失训练的 `unavailable` 和 support 的 `rejected`。单行错误可以继续处理下一行。
- 原7项测试覆盖六种身份故障的实际 evaluation 返回行，以及缺失训练 partition；新增第8项补齐 fit 入口到持久化输出的保留证据。
- `first_fit_evaluation02.json` 为 PASS，84行、`fit_repeated=false`、`current_pairing_checked=true`、`original_fit_results_unchanged=true`；其 source hash 为上一轮 `a5287fe1…`。本轮已确认只改变缺失旧 partition 的入口，故无需重复该正常路径回放。

此前 API/cache/round-trip 检查结论保留：正常 shared manager/full key、独立复制 cache、生产 `float_precision='round_trip'`、原 actual/CV 字符串保留均未发现其他 blocker，本次 diff 未改变这些路径。Standards 无独立 finding。

Parent 原 query 复现证据仍为1,134行、1,100精确预测、32相同 rejection、2 unavailable、60 quality-rejected。未重复该审计或原 query 复现；首个 H20032 PREFILL CUDA_EVENT fit 按用户决定保留，由 Main 管理。本 reviewer 未启动或重跑 fit、扫描 raw/qualified CSV、操作平台、修改 core 或实现文件。

本次仅关闭 F001，不宣告尚未运行的四个 case 数值达标。首个 fit 的执行快照 `moe_qualified_models_executed01.py` 保留；后续 fit、结果判读及 generation-specific heldout 归属由 Main 按 accepted design 继续。此 implementation review 完成。
