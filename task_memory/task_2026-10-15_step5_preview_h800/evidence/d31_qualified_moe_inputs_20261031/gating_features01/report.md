# Item 2b: two width64 gating-linear feature gaps

2026-10-31。范围仅为 H20064 DECODE、gathered width 64、source physical rows 16、`standalone_legacy`，以及 FP8 layers `3-87` 的 live 15、BF16 layers `88-90` 的 live 11。

**结论：冻结 producer/native Python 调用链显示，`moe_gating_linear` 的输入 shape 与 GEMM 分派没有显式 live-count 依赖。它在进入 routing 前对全部 physical rows 执行 gate。现有时长对照支持把 physical-only 特征假设提交设计评审；不证明延迟等价，不改变现有精确 key、CV 排除或准入。** CUDA/C++ kernel 内部实现与实际 graph launch 未在本次重新核验，源码结论止于已核验的调用、参数与分派边界。

## 已观察到的源码事实

| 位置 | 已核验行为 |
| --- | --- |
| [moe_dataset_training.py:104](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/execution_time_predictor/moe_dataset_training.py:104) | 对所有 `spec.ep_agnostic` 的 source-local 算子统一选择 `(num_tokens, live_routing_token_count)`，并未对 gating-linear 单独选择工作量特征。`select_moe_operator_features` 使用该显式绑定；legacy 的单列默认值不控制本场景。 |
| [moe_operator_curves.py:146](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/execution_time_predictor/moe_operator_curves.py:146) | source-local 支持检查要求整个 feature tuple 已在 `_frontier_exact_lookup` 中。两个缺口因此仍是拒绝项，不会借 RF 插值自动变为支持。 |
| [staged moe_wrapper.py:948](/data/ycfeng/tmp/d31_h20064_width64_20261031_01/native01/stage/frontier/profiling/moe/moe_wrapper.py:948) | 每个 source 调用 `_materialize_gating_hidden_states(frame.physical_rows)`，选中 source 的原 tensor 随后直接进入 gating。live count 被记录为特征，没有用于裁剪 gating tensor。输入生成在同文件第290行使用 `torch.randn(num_tokens, hidden_dim)`。 |
| [staged moe_impl.py:276](/data/ycfeng/tmp/d31_h20064_width64_20261031_01/native01/stage/frontier/profiling/moe/moe_impl.py:276) | 两个 routed groups 均构造原生 `GateLinear`，weight/out dtype 为 FP32。FP8/BF16 是 expert 分组标签，不表示 gate 权重精度不同。 |
| [staged moe_impl.py:337](/data/ycfeng/tmp/d31_h20064_width64_20261031_01/native01/stage/frontier/profiling/moe/moe_impl.py:337) | `moe_gating_linear` timer 只包住 `self.gate(hidden_states)`；随后才在 `moe_gating_routing_topk` timer 内设置 `is_padding`、positions 并调用 native router。没有按 live count 跳过或缩小 gate 的分支。 |
| [native gate_linear.py:229](/data/ycfeng/tmp/d29_published_sources01/source/vllm/model_executor/layers/fused_moe/router/gate_linear.py:229) | GateLinear 分派依据硬件、weight/input dtype、形状与 physical `x.shape[0]`。其第390行 FP32 dispatcher 同样依据 physical M；没有 live count、padding mask 或 positions 输入。 |
| [native _custom_ops.py:2286](/data/ycfeng/tmp/d29_published_sources01/source/vllm/_custom_ops.py:2286) | `fp32_router_gemm` 以 `hidden_states.shape[0]` 分配输出，只向 `_C.fp32_router_gemm` 传 output、hidden states、router weight。 |
| [native model.py:1813](/data/ycfeng/tmp/d29_published_sources01/source/vllm/models/step5/nvidia/model.py:1813) | `Step5MoE.forward` 将完整 hidden tensor reshape，执行 shared expert 后直接调用 gate；padding 传给后续 experts。无进入本函数后的 live-count gate 裁剪。 |
| [native routing_simulator_router.py:403](/data/ycfeng/tmp/d29_published_sources01/source/vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py:403) | padding mask 在 logits 已产生后将 top-k IDs/weights 改为 -1/0，不改变此前 gate 的矩阵尺寸。 |

本次核验了5个 installed native 文件、6个 staged producer/core 文件、native listing 和2个 frozen inputs，共 **14项 pin 匹配**。所读 native 文件来自既有 installed export `/data/ycfeng/tmp/d29_published_sources01/source/`，SHA 与 stage 的 `native_installed_sources.json` 一致；其镜像为 `...@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee`。两份当前 core 文件也与 stage 逐字相同。精确路径、SHA、尺寸保存在 `diagnostic.json` 的 `evidence`；没有在线资料或重新导出镜像。

**推断边界：** 对同一已到达的 gate 调用，固定 physical M=16、hidden dimension、expert count、dtype/backend，源码支持相同矩阵工作量；live count 属于后续 routing 的输入。由此不能推出实测延迟完全独立于 live count、上下游调用、缓存或 graph context，也不能把其他 source-local 算子的特征一并删掉。

## 两个缺口保持原状

既有 `affected_support01/coverage_summary.json` 记录：支持 query 从166,656增至170,797，但完整 input/mode groups 从1,248降至1,012。仍缺1,739次 query：FP8 source-local分组1,146次，BF16分组593次。该计数来自已完成的 support，没有重跑。

| 缺失 key | 唯一训练观测 median | 原 CV | 本次保留的结论 |
| --- | ---: | ---: | --- |
| FP8 layers3–87，physical16/live15 | 0.0058075 ms | 5.889537% | `h200_64_decode_01619`、lane0；原 CV 拒绝不变。 |
| BF16 layers88–90，physical16/live11 | 0.0057440 ms | 7.385513% | `h200_64_decode_00909`、lane0；原 CV 拒绝不变。 |

两项均有20 samples、1 kernel。它们的 median 靠近其他观测，不构成绕过 CV 门槛的理由。新增 query 支持量也不能替代 complete-group 验收。

## 描述性 train / heldout 对照

仅读取404,625-byte `observations.csv` 和 stage 的 frozen train/heldout JSON，连接288条 gating-linear观测；保留 split、输入ID、lane、layer group、physical/live 和所有原始排除原因。34个 train IDs 与2个 heldout IDs 不相交。

这里的 **jointly-qualified** 指同一个 physical cell 的全部适用 source-local operators 都通过原 admission：FP8 为 gating-linear、routing-topk、input-quantize 三项，BF16 为前两项。比较还要求 train 和 heldout 双方共同合格。使用既有20-sample、CV≤5%及原质量结果；不重新估计 CV、不改变选择门槛。active (`live>0`) 与 local-empty 分开，layer/backend 分组不合并。

| 分组 | active train / heldout观测数 | train median [min,max]，µs | heldout median [min,max]，µs |
| --- | ---: | --- | --- |
| FP8 layers3–87 | 89 / 5 | 5.7440 [5.6645,5.8400] | 5.7755 [5.7280,5.8080] |
| BF16 layers88–90 | 102 / 6 | 5.7440 [5.6635,5.8720] | 5.75225 [5.6960,5.7920] |

以下把同分组、同physical rows的 train/heldout **实测 median** 两两比较；没有预测值，也没有拟合常数模型。差异定义为 `abs(train_ms-heldout_ms)/abs(heldout_ms)`；actual为零时应为undefined，本集合没有零值。

| 分组 / live关系 | 对照数 | 最大绝对差异，µs | 最大相对差异 |
| --- | ---: | ---: | ---: |
| FP8，跨live | 397 | 0.1435 | 2.470730% |
| FP8，同live | 48 | 0.1120 | 1.928375% |
| BF16，跨live | 564 | 0.1440 | 2.528090% |
| BF16，同live | 48 | 0.1760 | 3.089888% |

全部288条 gate观测的记录kernel count均为1。每个live count的计数、合格数量、duration/CV区间见 `diagnostic.json.groups`；最大差异对照保留两端完整身份。对照重复使用观测，不是397或564次独立实验；没有等价检验或预先定义的等价阈值，也不将这些百分比应用为E2E准入规则。

FP8 target live15有4条heldout：3条gate单项合格，其中1条因同cell input-quantize CV=6.655339%不共同合格；另1条gate CV=5.017297%被拒。因此只有 **2条jointly-qualified heldout**，保留时长5.808和5.728 µs。它们不能进入训练。BF16 target live11 **没有heldout观测**；BF16 heldout仅覆盖live14、15，不能验证live11缺口。

## all-dummy 与 runtime-context 限制

本集合有physical16/live0的local-empty source：FP8两条共同合格，BF16一条，均记录1个gate kernel和非零时长；这些source所属的其他DP lanes仍有live tokens。**不存在全局all-dummy输入**，也无heldout local-empty样本。本分析没有验证全dummy forward的进入条件、跳过行为、shape或graph路径；不能从source-empty样本推出全dummy语义。

全部样本是 `standalone_legacy`、KERNEL_ONLY，来自同一轮width64测量。producer在第327行的回放中先warmup，再逐次L2 eviction并执行gating；每个source的hidden tensor为合成随机输入。实际native model则在gate前执行shared expert，完整执行还可能有不同的缓存、并发和graph调度环境。Python调用链及相近的观测范围不能排除这些环境效应。native `_C` kernel body、实际kernel symbol/launch dimensions、graph replay scope未在本次检查；未从installed Python源臆测其细节。

## 在 source-feature 修改前需要的证据

1. **算子范围与runtime契约的独立设计评审。** 明确只讨论gating-linear；确认目标shape、dtype/backend、context下实际到达的native gate tensor和kernel launch与physical rows一致，包括local-empty及全局all-dummy的调用边界。所需证据优先来自已有冻结source/callable/trace记录；本次不启动测量。
2. **预先定义的等价判定与合格heldout覆盖。** 需要能区分可接受差异与不可接受差异的规则、足够独立的跨live/同live对照、对应runtime context，以及BF16 live11目前缺失的heldout证据。现有FP8两条合格heldout与单轮相关样本不能替代这些条件。所有原CV失败继续排除，不通过反复测量直到通过来解决。
3. **训练及支持语义的完整设计。** 若未来评审支持改变特征，需同时解释feature schema、exact support、model/cache identity、partition与empty-context边界如何一致变化；明确旧模型不能改标签冒充新证据，heldout不能补进训练，其他source-local算子不继承未经证明的规则。之后的任何实现/新验收另行遵循已批准设计；本次未修改。

**下一步仅可能是提交上述假设与证据缺口作设计评审。** 不宣布两个key恢复，不修改export/consumer、five fits或H64 origins。D31.10保持：本报告只有算子观测的诊断统计，不构造或使用whole-step lookup，也不把诊断统计发布为价格。

## 执行与核验

依赖顺序：当前失败摘要及冻结源码 → 仅在源码支持physical-only调用时进行compact统计 → 记录限制和评审所需证据。所有写入限定本目录；无repo/task-doc编辑、删除、SSH、GPU、model load、fit、support rerun、raw profiling CSV读取或新测量。

实际执行（CWD为 `/data/ycfeng/Frontier/.worktrees/step5-preview`，系统Python3.10.6；未改变conda）：

```sh
ulimit -Sv 31457280
timeout 60s /usr/bin/python3 -B /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/gating_feature_analysis01/analyze.py > /data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/gating_feature_analysis01/analysis.log 2>&1
```

命令exit0。预期与实际：14项source/input pin一致；两个current core与stage一致；2个原缺失key与1739 query/1248→1012摘要一致；288条gate观测与frozen input唯一关联；两个split不混入训练；所有原拒绝保留。**PASS仅指本次只读分析的证据一致性，不是数值准入或特征改动批准。** 脚本以独占创建方式保存结果，已有 `diagnostic.json` 时不会覆盖。

交付物：`analyze.py`、`analysis.log`、`diagnostic.json`、本报告、`check_progress.md`。
