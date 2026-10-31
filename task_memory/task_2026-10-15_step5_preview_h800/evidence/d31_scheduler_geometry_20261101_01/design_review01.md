# D31 H20064 terminal-result 与 scheduler geometry design review

Review date: 2026-11-01 (Asia/Hong_Kong).

Review 类型：独立 RESULT interpretation 与 DESIGN ONLY。源码检查沿用本 review 已完成的固定提交读取：`cabcff41ad79be34adff4e971288e26a717f5b36`，源码根目录为 `/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031`。没有审核实现。

设计快照：`/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-01_item2b_scheduler_geometry.md`，31 行，SHA256 `5d6ab474226a2a26a392f7c93dddb119e5a36daf011d90a317114feadeb95ba3`。

要求与计划：同一 task 的 `requirements.md:150` D31、`plan.md:224` active plan，尤其 D31.7、D31.9、D31.10 和 `plan.md:263` 的两种 P/D topology。收尾时重新读取了这两个相关段落和设计全文。

## Terminal-result disposition

**ACCEPTED — constructor-complete / scheduler-rejected prefix 的结果解释成立。实际 runtime 为 FAILED，exit 1；不是 runtime acceptance、position coverage 或 G/E 结果。**

终态包：`/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_init_recovery_20261101_01/runtime_complete01/h200_64/`。

本 review 前段已核对 `receipt01.json` 所列的 12 个 retained files：size/SHA256 均一致，12/12 PASS。读取范围只有这些保留的小文件，最大为 76,991-byte `cache_loads.jsonl`；未读取 estimator cache payload。此次收尾沿用已完成的检查，没有再次 hash 或重做 cache 分析。`receipt01.json` 的 `PASS_TERMINAL_CAPTURE_ONLY` 仅表示终态捕获，不表示模拟成功。

| 已观察事实 | 保留证据与含义 |
| --- | --- |
| `simulator_initialization_complete=true` | `state01.json`、`launcher_state01.json`、receipt 一致；traceback 已到原 observer 的 `simulator.run()`。constructor 确实返回过。 |
| Runtime FAILED，exit 1 | `launcher_state01.json` 的 `runtime_exit_code=1`；receipt 的 `tool_session=63789`、`actual_tool_exit_consumed=true`。没有用 stale RUNNING state 推测终态。 |
| 318 次完成的 cache-load calls | JSONL 共 318 条：CUDA_EVENT 32、KERNEL_ONLY 286；PREFILL 80、DECODE 238。最后一条为 `step5_ffn_merge_kernel_count`，hash `7fbe7b83`。 |
| 没有 runtime model fitting | `state01.json` 和 receipt 均记录 `model_fitting_executed=false`。318 是 call 数，不是 unique estimator-file 数。 |
| 84 次成功 operator calls，34 个 unique queries | State 与 retained query 文件相符；全部 CUDA_EVENT。34 个 unique queries 全部 PREFILL，涉及 layers 0–3 的 input_layernorm、input_cast、mlp_up_proj/down_proj/act、post_attention_layernorm，均为 `position_call={}`。 |
| 零 source forward / position coverage | `source_forwards.jsonl.gz` 解压内容为空；PREFILL/DECODE inputs 均为空；`observed_forward_groups=0`、`successful_position_calls=0`、`position_prices_executed=false`、完整 coverage=false。 |
| 保存了实际 ValueError | `exception.txt` 的 scheduler source materialization 调用在 `layer_workload.py:61`，异常来自 `moe_routing_policy.py:215`。 |

“318 calls 与 accepted normal call list 匹配”由 receipt 的 `cache_calls_match_normal=true` 和已接受的 normal review 承接。本 review 没有重新打开 normal package 作逐条比较，也不把该继承事实当成新的 normal/cache acceptance。

准确时间如下；均为 2026-11-01 HKT，对应 UTC 为 2026-10-31：

| 记录事件 | HKT | UTC |
| --- | --- | --- |
| Observer `started_at_utc` | 03:25:43.406034 | 19:25:43.406034Z |
| Observer `finished_at_utc` | 05:16:43.652620 | 21:16:43.652620Z |
| Launcher 完成并记录 runtime exit 1 | 05:16:45.283945 | 21:16:45.283945Z |
| Terminal receipt 捕获 | 05:18:59.013776 | 21:18:59.013776Z |

包中没有单独的 constructor-return 时间戳，也没有独立的精确 OS process-exit 时间戳。05:16:43 是 observer 的 finished marker，不能同时称为精确 constructor 返回或 launcher 退出时刻。

实际 traceback 的关键序列是原 observer `observe_runtime01.py:244` 的 `simulator.run()` → `frontier/simulator.py:428` / `:633` → PREFILL sync / EP wave → `frontier/scheduler/utils/ep_wave.py:113` → `frontier/scheduler/cluster_scheduler/base_cluster_scheduler.py:910` → `frontier/scheduler/utils/layer_workload.py:61` → `frontier/moe_routing_policy.py:215`。

异常文本为 `source-based physical_point routing requires PP1/TP8/DP2/MoE-TP1/EP16 without MTP`。保留的 `first_rejection=null` 与此异常不矛盾：scheduler 在 position/operator observation wrappers 之外抛错，因此该字段不是所有异常的记录。成功的 ordinary operator prefix 没有执行 position pricing；其 84/34 数值不能证明任何 routed source、DECODE demand 或 complete position schedule coverage。

## Design disposition

**ACCEPTED — 使用现有 geometry validator 是修复已到达 scheduler 错误的最小 A3/D correction。没有阻塞性设计 finding。该结论不承诺修复后所有 source/family queries 均可执行。**

设计只在 `frontier/scheduler/utils/layer_workload.py` 将 import/call 从 `validate_position_routing_scope` 换成 `validate_position_routing_geometry`。scheduler 此时只构造 source、padding mask 和 assignment counts，没有选择 operator model 或 measurement family；因此不应在这里用 absent coverage 的默认 `physical_point` 限制 DP4。

| 审查问题 | 静态依据与结论 | 精确源码位置（相对固定源码根目录） |
| --- | --- | --- |
| 是否命中实际原因 | 当前 scheduler scope call 没有传 selected coverage；absent coverage 被解释为 `physical_point`；scope 先验证 geometry，再拒绝 non-count-domain 的 DP4。与终态 traceback 一致。 | `frontier/scheduler/utils/layer_workload.py:61`；`frontier/moe_load_imbalance.py:55`；`frontier/moe_routing_policy.py:210`、`:215` |
| Unsupported geometry 是否仍守住 | 现有 geometry validator 检查 Step architecture、PD disaggregation 的 PREFILL/DECODE、PP1、TP8、DP2/DP4、MoE-TP1、对应 EP16/EP32 和 MTP off；替换没有放宽这些限制。 | `frontier/moe_routing_policy.py:194`；`frontier/execution_time_predictor/sklearn_moe_execution_time_predictor.py:629` |
| Legacy physical_point / dummy predictor 是否仍受限 | Coverage 初始化的 dummy-mode 或 manager=None 分支仍以 absent coverage 调用 scope，保留 DP2 限制。Measured 分支对每个启用的 compute family、每个 routed group 检查 native models 与一致 coverage，并传真实 `coverage.name` 调用 scope。DP4 仍要求 count-domain coverage。 | `frontier/execution_time_predictor/step5_moe_curves.py:43`、`:68` |
| Coverage guard 是否先于 scheduler 获得 predictor | Predictor constructor 在返回前执行 `_initialize_step5_moe_coverage()`；normal Simulator 完成 predictor constructors 后才创建 global scheduler 并交付 predictor。不是把 coverage validation 推迟到一个可能遗漏的 runtime call。 | `frontier/execution_time_predictor/sklearn_moe_execution_time_predictor.py:650`；`frontier/simulator.py:164`、`:211`；`frontier/scheduler/global_scheduler/base_global_scheduler.py:41` |
| Paired source / dispatch / family 检查是否遗漏 | Constructor 仍检查 paired source models 和 measured dispatch/backend/layout；compute-family selection 与 attention-family selection 分开。该设计不改 family selection。成功 prefix 全为 CUDA_EVENT 不能代表未执行的 DECODE compute family。 | `frontier/execution_time_predictor/step5_moe_curves.py:74`、`:87`；`frontier/execution_time_predictor/sklearn_execution_time_predictor.py:946` |
| Source/count/physical-live 守卫是否保留 | 现有 source construction 仍检查 request-owner Batch、forward descriptor、physical width 和 lane/group 关系；query 路径仍检查 DP physical shape、graph mode、gathered-width binding，并传 physical/live、ordered counts 和 all_dummy 特征。设计没有删除这些检查或更改计数。 | `frontier/moe_routing_policy.py:99`；`frontier/execution_time_predictor/step5_moe_curves.py:134` |

Source materialization 单独生成合法 DP4 descriptor 不表示 physical_point/dummy DP4 prediction 被授权；后者在正常 predictor constructor 的 scope guard 处仍会被拒绝。`DummyForwardBatch` 的 graph-padding 输入也不能与 predictor 的 dummy mode 混为一谈：前者需要按真实已初始化的 coverage 验证 padded/live/count 行为，后者保留 legacy scope。

从实际到达的错误看，没有额外 source/family 故障证据迫使此 correction 扩大范围。移除错误的 scheduler coverage 默认值后，后续 query 是否落在 compatible input、source model、family 或 feature domain 内仍未知。这些可能的下一次拒绝不属于本次已测得的原因，也不能由本设计 review 提前排除。

## Actionable findings

**Blocking findings：NONE。Non-blocking finding：1 个 P3 documentation precision 问题。**

**P3 — 设计第 11 行将 observer finished marker 写为 exit 1 的精确时刻。** 实际 exit 1 已被 consumed，但 21:16:43.652620Z 是 observer 的 `finished_at_utc`；launcher 在 21:16:45.283945Z 完成并记录 child exit 1。建议第 11 行改为：“Simulator construction 已完成；observer 记录 finished_at_utc 为 2026-10-31T21:16:43.652620Z，launcher 于 21:16:45.283945Z 完成并记录 runtime exit 1；包中没有单独的 constructor-return 时间戳。”该措辞修正不影响 diagnosis 或 design acceptance；本 reviewer 不修改 task records。

## Required verification 与本 review 的边界

主线设计的 regression 方向正确：扩展现有 shared P/D predictor regression，让 request-owner Batch 和 DummyForwardBatch 先经过实际 `materialize_layer_workload()`，覆盖 DP2/DP4，再验证 padded width、live rows、assignment conservation 和 downstream operator results。应保留 unchanged core 的 DP4 失败证据，并在 scoped correction 后证明该 scheduler path 可到达实际 prediction。现有 negative checks 应继续覆盖 physical_point/dummy predictor 的 DP4 拒绝及 unsupported geometry；仅有正向 count-domain source 检查不能替代这些边界。

本 review 定位了现有测试入口，但未运行测试、未审核新增 regression 或任何实现：`tests/unit/test_step5_moe_curves_runtime.py:173`、`tests/unit/test_moe_position_routing.py:139`、`tests/unit/test_moe_operator_curves.py:101` / `:112`。设计要求的新一轮 fidelity comparison 属于后续主线验证；本 review 没有重复已接受的 fidelity、model、normal 或 support 检查。

实际 position calls 为零，因此没有可验证的 source-priced operator success、complete input-demand inventory、routing admission、price publication 或新 G/E 结果。D31.10 的 operator-by-operator pricing 要求、E2E `balanced` 默认，以及 compatible inputs / complete actual position coverage 在 routing review 和 clean G/E 之前的顺序均保留。

H20032 原 observer 根据 parent 在 2026-11-01 05:25 HKT 的更新仍 RUNNING，340 cache-load calls；本 review 没有重新检查或操作该进程。Constructor timeout/recovery/optimization 探索已停止。

收尾 self-check 使用 `/data/ycfeng/codex-home/skills/check-progress/SKILL.md`，范围只覆盖本次独立 review：terminal interpretation 与 design review 已完成，报告已交付；parent 的 scheduler regression/docs 可并行继续，H20032 保持原运行。没有重开 accepted checks、增加实施范围或启动 runtime。上述 P3 文档澄清交由拥有 task records 的 parent 处理。

唯一写入文件是本报告；候选源码、task records、cache 和运行中的 observer 未被修改。
