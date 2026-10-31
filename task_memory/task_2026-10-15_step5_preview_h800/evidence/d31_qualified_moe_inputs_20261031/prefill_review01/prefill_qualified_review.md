**PASS：四份已完成 PREFILL 的限定 heldout 数值证据。未发现数值、保留规则或来源不一致；此结论不构成完整 support、实际 position-priced workload 或 E2E 准入。**

独立 Codex，2026-10-31。逐行核对 `models01/{h200_32,h200_64}/prefill/{CUDA_EVENT,KERNEL_ONLY}`，并读取各自原 generation 的 heldout predictions、summary、冻结输入 ID、export/consumer receipts 及缓存元数据。完整结果与来源 hash 见 `prefill_qualified_review.json`；执行日志为 `audit_prefill_outputs01.log`。

| 结果 | Gathered width | 可用模型 / 原 partitions | 原评估行 | 原 quality 拒绝 | 合格且可预测 / 合格 | Rejected / unavailable | 合格可预测最大相对误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H20032 CUDA_EVENT | 6129 | 7/7 | 84 | 9 | 74/75 | 10/0 | 4.189373% |
| H20032 KERNEL_ONLY | 2 | 5/7 | 42 | 3 | 37/39 | 0/4 | 1.515823% |
| H20064 CUDA_EVENT | 6131 | 7/7 | 168 | 27 | 137/141 | 30/0 | 7.150439% |
| H20064 KERNEL_ONLY | 4 | 7/7 | 84 | 3 | 81/81 | 0/0 | 3.109265% |
| 合计 | | 26/28 | 378 | 42 | 329/336 | 40/4 | 7.150439% |

378行的完整原 identity、顺序、actual duration/kernel count、quality verdict 和 CV 字段均逐项一致，无丢行、重复、actual 替换或 quality 提升。334行有预测，其中5行为原 quality-rejected，仅保留结果，不计入合格 aggregate。40行 rejected 和4行 unavailable 均保留原 actual/quality、明确原因及空 prediction/error 数值字段；unpaired 为0。

334行已保存预测的 absolute/relative duration error 和 kernel-count error 已独立重算，所有字段及 summary aggregate 一致。334行的 kernel count 不匹配均为0，包含全部329行合格可预测结果。误差重算使用原 CSV 数字的 `Decimal` 值，比较容差为 relative `1e-12`、absolute `1e-15`；actual 为0时要求 relative error 为空。本次329行合格可预测 duration relative error 均有定义。

**最差合格可预测行**（时间单位 ms；完整 row identity 在 JSON 的 `worst_qualified_row`）：

| 结果 / operator / layer | Actual | Predicted | Absolute error | Relative error | Actual / predicted kernel count |
| --- | ---: | ---: | ---: | ---: | ---: |
| H20032 EVENT / gating_routing_topk / 88-90 | 0.0469760000705719 | 0.04500799998641014 | 0.0019680000841617584 | 4.189373% | 12/12 |
| H20032 KERNEL / grouped_gemm / 88-90 | 0.0108625 | 0.01102715625 | 0.000164656249999999 | 1.515823% | 6/6 |
| H20064 EVENT / gating_routing_topk / 3-87 | 0.04520000144839287 | 0.04843199998140335 | 0.003231998533010483 | 7.150439% | 12/12 |
| H20064 KERNEL / gating_routing_topk / 88-90 | 0.014928499999999999 | 0.014464333333333334 | 0.0004641666666666648 | 3.109265% | 12/12 |

原不可预测行和过滤造成的新缺口均保留。H20032 EVENT 在原8行 rejection 上新增2行，H20064 EVENT 在原24行上新增6行，原因均为缺少 exact physical/live source-local key。H20032 KERNEL 的两个 `88-90` gating partition 无 jointly qualified training data：原2行 unavailable 保留，另2行由 inside 变为 unavailable，总4行，其中2行原 quality 合格；不能称为7个已拟合 partition。

**来源核对通过。** 四个 compressed input 的实际 SHA256 与各自 summary、export receipt 和 consumer receipt 一致；未解压或重扫 training CSV。26个可用模型逐个读取缓存元数据，model hash、完整 measurement identity、selected-layer identity、cache model name、target 和 feature names 与原 identity/consumer 对应项一致，训练行数合计与 consumer 对齐，training input IDs 属于冻结 train 集且与 heldout 分离。模型中22个使用新 key，4个为 exact-cache reuse，分别是两份 EVENT 的 `3-87` gating linear/topk；未将它们称为新拟合模型。所有模型均位于独立新 cache，54个原缓存的 SHA256 与复制前记录一致，未与新 cache 共用 inode。新 cache 中有4个复制文件字节发生变化；54个原文件 SHA256 未变，26个选中模型的 identity/hash 元数据核对通过。

**数值范围必须保留。** 两份 KERNEL_ONLY 的 grouped-GEMM heldout 全部为 `all_dummy`（32+64=96行），不覆盖 active grouped-GEMM 准确性；对应 local rows 和单一 gathered width 的结果也不能扩展为任意 PREFILL 几何。两份 CUDA_EVENT 有64/128行 active gathered 预测，其余为 source-local 结果。这些有限 heldout 的较小误差不补齐40行 rejection、4行 unavailable 或 canonical position schedule 的覆盖。原 quality 判定被复用，本轮没有重新进行原始 sample-quality audit。

复核环境为 `/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python`，Python 3.10.6；cwd 为 `/data/ycfeng/Frontier/.worktrees/step5-preview`。实际命令：

```sh
PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031 PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 60s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/numerical_review01/audit_prefill_outputs01.py > /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/numerical_review01/audit_prefill_outputs01.log 2>&1
```

执行 exit0，审查 issues 为0。仅对已保存结果做 arithmetic/metadata 检查；没有运行 fit、evaluation、support query 或平台操作。读取完成状态时 DECODE 尚无完成 summary，本报告未纳入 DECODE，后续按完成通知增量审查。
