**ACCEPT：P1、P2 均已在设计中关闭；本次 targeted review 无剩余 blocking findings。**

2026-10-31 仅核对原 design 同节的两条修订：

- **P1 CLOSED（第52行）：** 明确要求旧 `summary.json` 的完整 measurement identity 与旧 selected-layer cache identity，逐 partition 唯一关联并对照新 context/model；身份缺失或冲突保留 UNPAIRED 结果。H20064 DECODE 原/新 partitions 各用自身 generation 的 heldout，禁止旧 width64 actual 配新 generation。
- **P2 CLOSED（第50、54行）：** 训练采用现有 Step5 loader 的 `float_precision="round_trip"` 语义，原 actual/CV 也 round-trip 保留；默认 parser 的既有检查仅用于 enumeration/physical-contract compatibility。

第54、56、60行保留全部1,134个原评估行（含60个 quality-rejected 行），以及缺失新 partition 的显式结果。接受的是修订后的设计；实现与数值验证由 Main 负责。

以下保留首轮 finding 与依据，两项现均已关闭。

审查对象：`design_2026-10-31_item2b_qualified_moe_inputs.md:46–60`，首轮源码基线 `a40ea13f`。范围仅当前五份已验证输入，各自对应同一原 generation；不包括 Ohm 的 live width64 数值审查。

1. **原 P1（已关闭）— 补齐 heldout 的完整身份对照。** `heldout_predictions.csv.native_binding` 只有 backend、experts class、layout 等选择信息；冻结 JSON 也没有 `native_source`、generation/source receipt、runtime/model revisions。`query_model` 的 support 校验只比较模型与自身 support 的身份，不能证明旧 actual 属于该模型的测量来源（`moe_operator_curves.py:141–146`）。必须额外读取现存旧 `summary.json.partitions[*].measurement_identity`，按 generation/case/role、method、operator、layer group、width、native binding、gating context 唯一关联，比较新训练 context/模型的完整身份及 selected layer contract。旧 analyzer 已检查 train/heldout 身份相等（`moe_curve_analysis.py:149–159`）；其完整身份生成在 `step5.py:542–564`。缺失或冲突保留该评估行并明确不可配对，不能从新模型反推旧观测身份。后续 H20064 DECODE 按 native partition 分别绑定原/新 generation 的 heldout，禁止拿旧 width64 actual 配新 generation。

2. **原 P2（已关闭）— 改正“默认 parser 等同生产训练”的指令。** 生产 `position_moe_operator_facts(pd.read_csv(...))` 仅枚举 partitions；真正训练经 `_load_moe_df` 的 Step5 分支使用 `float_precision="round_trip"`（`prediction_family_trainers.py:141–146,272–279`；`profiling_dataframe_loaders.py:690–696`）。默认解析后直接 `_train_single_model` 不等价，可能改变浮点 feature 的 exact-lookup 命中。应采用现有 loader，或一次读取 qualified 文件时保持同样的 round-trip 参数，再复用现有筛选和 feature selection。旧 actual/CV 也必须 round-trip 保留；不能经旧 predicted 回填。

其他必要检查与已确认边界：

- 以旧报告为评估行清单，按原 generation 命名空间加 `method/operator/native_binding/width/CELL_COLUMNS` 做唯一关联并核对键集合；不能从新训练 partitions 枚举行。只读紧凑报告和冻结 JSON 验证五组分别为 **84/42/756/168/84 行，共1,134行**，其中 **60行 quality rejected**；无重复键、缺失 actual/verdict 或 input/width/lane/rank 关联错误。H20032 PREFILL KERNEL_ONLY 即使只有五个新 partitions，也须保留原42行。
- source-local 完整 features 为 physical/live 两列；grouped 为现有15列。直接用 `source_counts`、连续 EP expert 切片和 `moe_operator_curve_features`，核对模型 feature 名称/顺序及原生维度，再调用 `query_model`。`all_dummy` 从全部 source 的 live queries 判断，不能从本 rank 零 counts 推断；已有 `query_model` 会分别验证并选择 `empty_local/all_dummy` 的 exact 模型。五组冻结输入均为 `standalone_legacy`，仍应通过 `get_moe_gating_prediction_model_name` 选择模型。
- 原报告的 `observation_admitted/observation_cv` 足够沿用既有质量结论；不包含完整 samples/reasons，不能声称重新执行了质量审定。质量拒绝行与新模型的 support verdict 分开记录；零 actual 的 relative error 为 undefined。
- 缓存隔离设计可接受，但 `_train_single_model` **命中缓存后仍会重建 support 并写回 duration pickle**（`prediction_family_trainers.py:1693–1703`）。最小做法是新建独立空 cache，直接保留返回模型；若复用，只能复制完整 key、selected observations 和 measurement identity 均一致的条目到新 cache，禁止链接原目录或改 key。无需调用 `load_models`、coverage CLI 或原 analyzer 主流程；`input_queries` 只报告 support，不能代替逐旧行数值查询。

首轮验证方式：有界源码读取及 `timeout 60s python3 -B` 的标准库 CSV/JSON 关联检查。本轮仅核对上述设计修订并更新此 review，未重复 CSV audit。两轮均未执行 fit、平台操作、raw/qualified CSV 扫描、模型加载或 core 修改；新模型数值尚未验证。本 review 已结束，实现交由 Main。
