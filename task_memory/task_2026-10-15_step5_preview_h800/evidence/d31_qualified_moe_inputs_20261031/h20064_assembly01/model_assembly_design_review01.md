**ACCEPT（design）。未发现阻塞下一轮49-partition fit/eval 实现的设计问题。**

2026-10-31，独立 Codex 仅审查 `design_2026-10-31_item2b_qualified_moe_inputs.md` 最后一节 “H20064 DECODE assembly and generation-specific evaluation” 及 `h20064_decode_preparation01/manifest.json`。Manifest SHA256：`c9ef90dba7d3504052e50f9579eabe0cecccc960f3eb088703ff3da6bf7cf074`。

Manifest 内的来源选择与设计一致：

| Origin / generation | Widths | Partitions | Heldout rows | 原 quality-rejected |
| --- | --- | ---: | ---: | ---: |
| original / `item2b_h20064_decode_kernel_only_20261030_01` | 4, 8, 16, 32, 96, 128 | 42 | 1008 | 26 |
| width64 / `item2b_h20064_decode_width64_20261031_01` | 64 | 7 | 168 | 5 |
| 合计 | | 49 | 1176 | 31 |

49个 selected partition key 加 native binding 均唯一；每项 generation、summary、冻结 train/heldout inputs、heldout predictions 和 quality observations 引用均与其 source 一致。各项 heldout_cells 数量与 declared heldout_rows 一致，partition 内无重复；旧 width64 selected partition 为0。49个指定 baseline cache 文件名无冲突。以上仅核对 manifest 内的声明和关联，未打开引用的 CSV、模型或输入文件。

最小实现可直接采用同一 runner 的 partition→origin 映射：用既有完整 partition key（含 native binding，并校验 case/role/method）定位 manifest entry，再在该 origin 内取原 identity、selected-layer cache、冻结输入和 actual/quality。单源 receipt 使用同一结构的一个 origin。一次 round-trip 读取 combined training CSV、原 shared manager/full cache key、新目录内复制 cache，以及逐行保留 unpaired/unavailable/rejected 均符合已接受设计；无需新增 runner 或修改 core。

设计已经明确 fit 前完成 combined consumer 的49项 identity 对照、origin 扩展 review、1176个 selected heldout binding 检查和原预测无 refit 复现。继续执行这些既定检查即可；manifest 当前为 `PREPARED_NOT_EXPORTED`，本次 design ACCEPT 不替代它们的结果。两代各自的 actual/quality、输入几何和 support 归属必须保持；全部31行原 quality rejection 随1176行一并保留。

本 review 完成。未执行 CSV audit、fit、原预测复现、平台操作或 core 修改；export/consumer 仍由 Ohm 负责，origin 实现及后续 fit 由 Main 负责。
