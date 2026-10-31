独立 Codex design review · 2026-10-31 · D31 H20064 width64

**决定：接受当前 width64-only replacement 设计及 34 training + 2 heldout 的具体选择；0 项未解决的阻断性设计问题。** 在保持当前 generation 语义、selector 和 paired-source 归属不变的条件下，没有发现更窄的合法 same-scope merge。父端可按既定顺序 build、verify、执行生成的 dry runs，再开展这一项新测量。此结论不代表新数据已通过 CV、拟合或实际 schedule support 验收。

审查了主任务 [design_2026-10-31_item2b_h20064_width64.md](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-10-31_item2b_h20064_width64.md)、当前 requirements D31/plan、完成的 [support_metrics.json](/data/ycfeng/tmp/d31_h20064_result_independent_review_20261031_01/support_metrics.json)、原始 analysis summary，以及本目录的 `select_width64.py`、`selection_summary.json`、`train_inputs.json`、`heldout_inputs.json`。359e142a 的已完成 review/fidelity 不重复审查或执行。

**1. Width 是实际复合 partition 的一部分，但不在裸 `native_binding` 字符串中。** [moe_dataset_training.py:69](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/execution_time_predictor/moe_dataset_training.py:69) 按 layer group、native binding、coverage 和 `gathered_physical_rows` 分组，并把 width 放入 `row_metadata`。`filter_moe_operator_rows` 在 source identity 检查前按这些 metadata 过滤；`step5.py:545–564` 再保留 role 和完整 `native_source`。Registry 的复合键保留这些字段，运行时 `step5_moe_curves.py:144–148` 按实际 width 选择唯一 binding。原完成 summary 的 49 个 partitions 确实是 widths 4/8/16/32/64/96/128，各有七个算子模型。

因此，旧非 width64 行与新 width64 行可以保留不同 generation：每个被选中的 operator partition 仍只有一个真实 receipt。文件级 architecture 检查不要求所有 widths 共享 generation；实际 source identity 检查发生在选定 partition 内。新测量仍须保留真实 image、installed-source pins、model/config、native scope 和 generation 记录；不能把新 generation 或 revision 填回旧行。

**2. 同 width 追加、只补 source operators、或保留两套 width64 模型，都不能满足现有归属。** `step5_operator_training_rows` 不按 generation 分割同一 width/operator，直接追加会继续触发 `Step selected scope mixes installed source receipts`。`profile_generation` 由 `profiling/common/step5_job.py:134` 记录真实 run ID；新 run 不能冒用旧值。

[step5_moe_curves.py:74](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/execution_time_predictor/step5_moe_curves.py:74) 要求 grouped GEMM 的完整 binding 同时拥有所有适用 source operators；`prediction_model_registry.py:399–412` 比较完整 native/source/selected-metadata。因此旧 grouped GEMM 无法消费新 receipt 的 source 模型，反之亦然；同时注册两套 grouped GEMM 又会在同 role/group/width 产生 ambiguity。

两个 routed groups 均有实际缺口，故需替换 width64 的七个 partitions：FP8 layers3–87 的 gating_linear、gating_routing_topk、input_quantize、grouped_gemm，以及 BF16 layers88–90 的两个 gating 和 grouped_gemm。其余 42 个 DECODE partitions、两个 PREFILL 输入及 width96 的两个 CV 拒绝保持原状。更细的 source-key/count-vector 模型拼接需要新的归属机制，超出本设计。34 个输入是既有 greedy/domain selector 的结果，不宣称全局最优基数。

**3. 具体选择和 heldout 声明成立，适用范围明确。** 独立只读检查得到：

| 检查 | 实际结果 |
| --- | --- |
| 完成的 width64 需求 | 2,054 个输入 owner、172,536 条 queries；其中 5,880 条未支持，等于 5,810 source queries + 70 gathered queries。 |
| 完整 replacement 需求 | 11 个 source physical/live/context keys、174 个 ordered vectors。脚本重建全部 source/count 需求并清空 `supported_counts`，未借用旧 generation 的支持。 |
| 选中训练输入 | 34 条均与原实际 workload input 完整相等；全部 width64，包含全部 11 个 source keys、160 个直接观察的 ordered vectors。剩余 vectors 的凸域覆盖由父端已完成的 selector 检查及其 receipt 支持；本 reviewer 未重复求解。 |
| 空执行类别 | 实际 width64 需求仅有 `all_dummy=False` 的 empty-local 类别；选中输入包含该类别。没有漏掉实际要求的 all-dummy 类别，也不据此承诺未来 all-dummy coverage。 |
| 原缺失 vector | `[0,0,0,0,0,0,0,0,3,3,3]` 由实际训练输入 `h200_64_decode_01217` 直接提供；未提升旧 heldout CSV 行。 |
| 新 heldout | 来源 `h200_64_decode_02319` 不在新训练中；训练与新 heldout、训练与原 heldout 均无完整输入或逐 lane position-multiset 重合。 |
| Heldout 新颖性 | 相对新训练有 2 个未见 ordered vectors、1 个未见 histogram。两条 heldout 是同一输入的原顺序/重排，逐 lane positions multiset 相同；这是一个独立输入及一个顺序对照，不是两个独立统计样本。RF feature novelty、CV 和估计误差仍待原生测量后判断。 |
| 物理 cells | 每个输入为两个 routed groups ×（4 source lanes + 32 EP ranks）；training 2,448、heldout 144，与选择记录一致。 |

**执行边界。** 当前设计保留 unchanged 20-sample/CV<=5% admission；新 generation 的 planned coverage 可能因实际 CV 排除而缩小，应保留残余缺口。新 width64 的 train/heldout 必须来自同一真实 generation，所有七个 paired partitions 保持一致；整合时从活动输入/模型选择中完整移除旧 width64，保留旧证据和其他 widths。新 worker/source/terminal receipts 尚未产生，其实际一致性由既定 build/verify 和完成后检查确认。width96、PREFILL、L2、position-priced schedule 与 G/E 验收均未被此审查关闭。

只读证据：[selection_review_evidence01.json](/data/ycfeng/tmp/d31_h20064_width64_20261031_01/selection_review_evidence01.json)。检查脚本 [inspect_selection_review01.py](/data/ycfeng/tmp/d31_h20064_width64_20261031_01/inspect_selection_review01.py) 通过 `timeout 60s python3 -B` 执行，退出 0；只读取已完成 queries 和输入并比较记录，没有调用 selector、domain solver、模型、fit、support 或 GPU。另以同样的 JSON-only 方式核对了逐 lane position multiset。仓库未修改；本次审查到此完成，无需扩展分析或测试框架。
