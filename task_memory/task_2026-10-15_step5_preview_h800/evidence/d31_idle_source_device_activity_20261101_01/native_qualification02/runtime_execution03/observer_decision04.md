## 1. 规划完成情况

### Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Confirm the unchanged post-completion observer as the next diagnostic step; define actual-demand joins, preserved exclusions and the limits of coverage claims. |

Task ID: `D31.11-runtime-observer-decision04`.

**决定：CONFIRM，限于 prepared post-completion diagnostic step。** 每个 case 的当前 normal initializer 经主会话实际验收后，对应的 prepared `observe_runtime01.py` 执行一次是最小下一步；不需要修改 observer、重新拟合候选或重跑已完成检查。本决定不是 launch authorization，不自动串接 observer，不批准 routing switch、price publication 或 clean G/E。

**汇总：** PASS 2｜TODO 5

| 当前范围 | 状态 | 依据 |
| --- | --- | --- |
| A/B numerical eligibility | PASS | `plan.md:248`；A `admission_confirm02/summary.md:12–16,32–62`；B `admission_cache_confirm02/recommendation02.md:13–20`。 |
| Prepared observer prerequisite/coverage audit | PASS | 本文；原 hooks 保持不变，实际执行仍未发生。 |
| H32 current normal completion | TODO | `runtime_execution03/test_report_2026-11-01_cold_normal_init03.md:33–50` 仅证明 once-only startup。 |
| H64 current normal completion | TODO | 同上；本 audit 不读取 active state/cache 或轮询。 |
| 两个 case 的 actual position coverage | TODO | 当前没有 observer 结果；已完成旧 runtime 不能替代新输入执行。 |
| Analyzer routing decision | TODO | `plan.md:250,295–296`。 |
| Clean G/E | TODO | 同一依赖链；diagnostic request metrics 不关闭 E2E gate。 |

路径约定：`T` 为本任务目录；`E=T/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02`；`R=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01`；下述 core 路径相对 clean source `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify`，HEAD `604385e0447c5d8bbe177ca941439f8b5b8b9a93`，collective-sim `3dac53c544e546574cb6e8078cd14053d0916113`。

### 实际前提与足够证据

1. **先接受当前 case 的正常初始化。** 主会话要求该 case 的 `external_terminal03.json` actual exit 0，native state 为 COMPLETE / normal_initialization_complete，PREFILL、DECODE registered，冻结 command/options/entry SHA 未变，fit/load/model inventory 和 duration/count pairs 一致。seed=0 时 seeded-refit=0 是空条件，不证明 no-fit。旧 382/318 calls、187/163 files 不是本代目标。依据：`E/runtime_execution03/test_report_2026-11-01_cold_normal_init03.md:44–50`；`R/run_recovery_init01.py:115–166,171–180`。
2. **保留 prepared observer 和执行环境。** `R/observe_runtime01.py:40–55,238–239` 检查 source/submodule、COMPLETE、command/options、position_cyclic、同一 cache 与 non-dummy config。主会话的 terminal 验收补足脚本没有自行读取 external exit 的前提。沿用 Python 3.10.6、clean cwd、7200 s、single-thread BLAS/OMP、既有 shell 30 GiB RLIMIT_AS 和关闭 WANDB 的环境；不提高 cap，也不把 per-process cap 说成整棵 process tree 的 RSS 保证。Preparation 已确认九个函数 AST 一致（`E/runtime_preparation02/test_report_2026-11-01_runtime_preparation02.md:63–86`），不重做该检查。
3. **Observer 不允许新 fit。** estimator creation 被替换为抛错（`R/observe_runtime01.py:105–109,231–234`）；必须接受本代 constructor 的实际 cache-load inventory，不能只相信 `model_fitting_executed=false` 初值。与当前 normal 的成功 fit/load records 按 method、role、model name/hash、rows、features、target 对账，不与旧代数量对账。普通 prediction-cache 或现有 warm pair serialization 不等于重新拟合。
4. **完整、严格的执行才证明本次 exercised schedule 有支持。** 必须 actual exit 0、COMPLETE、Simulator constructor 完成、runtime_complete、完整请求身份/token 核对、observation_verified=true、recording_failures 为空、无 cache_miss 和 first_rejection，且两角色均有实际 source/position 调用。`R/observe_runtime01.py:166–181,199–229,243–291` 保留原 prediction 异常；`frontier/simulator.py:632–644,705–714` 不吞 sequential event 错误或未清空 scheduler。一个 case 可独立验收，不需要等待另一个 case 的结果才能讨论自己的下一步。

**Observed history，不是新结果：** 旧 H32 在 constructor paired-source guard 拒绝，零 position calls（`T/evidence/d31_init_recovery_20261101_01/runtime_complete01/h200_32/receipt01.json:6–24`）；修正后的旧 H64 只完成第一组中的 8 position calls，随后 idle source 拒绝（`T/evidence/d31_scheduler_geometry_20261101_01/runtime_complete01/receipt01.json:7–36`）。它们说明为什么必须消费当前新输入的真实执行，不能证明后来未执行的 query。

### Workload-derived counts 和 joins

**固定期望：** 每个 case 一次 replay 为 **128 requests，IDs 0–127，每条 6144 input / 1024 output**；总计 786,432 input、131,072 output、917,504 client-visible tokens。trace 是 `data/processed_traces/canonical_fixed_6144_1024_req128_qps1/trace.csv:1–129`（位于 `step5-d31-curves-16d83e7`）；observer `:248–261` 验证身份与每条 token 数。D26 的 P compute target 是每条 6128，D 补 16，不能把客户端 6144 当作每条 P source width（`requirements.md:268–281`）。这不是 16 warmups / 三次 native repetitions 的新证据。

**不固定的数量：** forward groups、unique source inputs、operator queries、cache files 和 fit/load calls 随实际调度、padding、dummy participation、选中宽度和去重变化。不要要求历史 3609/3486 groups、151578/292824 queries 或旧 cache counts。每个 reached group 的期望来自它自己的 source frames、实际 graph mode、EP16/32 participant set 和两类 routed layers（3–87 FP8、88–90 BF16），不是旧 support census 的分母。Native-source lanes 始终逐 EP participant 预测，不能按相同 counts 跳过（`frontier/scheduler/utils/expert_parallel.py:107–141`）；实际 layer 预测逐层执行（`frontier/execution_time_predictor/sklearn_moe_execution_time_predictor.py:1583–1593`）。

**全体 reached groups：** `source_forwards.jsonl.gz` 以 `(role, forward_group_id)` 保留每个 entered group，并用 `input_index` 指向对应 `prefill_inputs.json.gz` / `decode_inputs.json.gz`。从该 input 恢复每个 source lane 的 query/context intervals、physical rows、gating runtime context；graph modes 从 forward record 恢复。宽度必须等于所有 source physical rows 之和。注意 `position_call.source_live_rows` 是 **整个 source 的 live 总数**，不是选中 lane 的 live 数；后者必须取 `sum(input.source_frames[source_lane].query_lens)`。依据：`R/observe_runtime01.py:134–164`；`frontier/profiling/moe/inputs.py:15–38,48–58`。

每组的 ordered counts 可由既有 `position_cyclic_expert_counts(intervals, 8, 352)` 恢复（`frontier/moe_routing_policy.py:130–146`），再按既有 contiguous expert ownership 取 EP rank 的 22 个 H32 / 11 个 H64 counts（`frontier/moe_ep_workload.py:428–458`）；source owner 是 `ep_rank // 8`。用现有 source-local / gathered feature contracts 构建 query，而不是另造计数规则（`frontier/moe_load_imbalance.py:18–21,289`；`step5_moe_curves.py:154–165`）。

**29 个历史 keys：** authoritative inventory 为 `T/evidence/d31_scheduler_geometry_20261101_01/missing_key_causes01/missing_key_causes01.json`。保留 **H32 A5/B14，H64 A5/B5**，总 A10/B19。用 existing `get_moe_gating_base_model_name` 规范 gating 名称（`frontier/moe_gating_runtime.py:173`），按 case、role、method、base operator、`moe_layer_ids`、gathered width、该 source 的 physical/live rows、all_dummy 与实际 query 匹配；同时保留 selected native metadata、runtime context、precision、duration/count model hashes，不能只匹配名称或 width。A 是 PREFILL CE idle 1/0、width 6129/6131；B 包含 H32 PREFILL KO all-dummy width2 和两 case 的 DECODE KO 多个宽度/physical-live 组合。

对每个旧 key 只报告三种真实状态：**本次 reached 且成功 / 本次未 reached（既有 measured support 仍保留）/ 本次 reached 且拒绝**。所有 29 keys 必须有 disposition，但不能要求新调度必然执行所有历史 keys，也不能把未 reached 算作本次实际执行成功。

**查询记录是去重样本，不是每组逐调用 ledger。** `operator_queries.jsonl.gz` 只保存成功 query 的第一次出现；dedup key 不含 forward group、EP rank 或 model hash（`R/observe_runtime01.py:215–226`）。因此不能将 query 的首次 `position_call.forward_group_id` 内连接到 forwards 后，把后来没有新 query 行的 group 判成缺失。应由各 group 的 source frames 按既有 policy/feature contracts 重建语义需求，再对成功 query 集合、selected binding 和本代 model inventory 对账；重复 query 共享成功支持。某个 query 的首次记录还可能来自 position 之外，不能仅筛非空 position_call 而丢掉它。该审核可消费终态小记录，不需要新 observer/harness、fit、模拟或 measurement wave。

### 严格条件、保留排除和范围

- **Source/native/width：** constructor 仍要求同 family/group 的 paired source operators；每次 curve execution 要求 DP rows/graph mode 与 immutable source 一致，且该 gathered width 只有一个 measured native binding（`frontier/execution_time_predictor/step5_moe_curves.py:77–88,137–165`）。Predictor 检查 installed source/native context、duration/count identities、targets、positive duration 与 integral count（`frontier/execution_time_predictor/sklearn_moe_execution_time_predictor.py:175–241`）。不放松任何 guard。
- **Physical/live 和 count domain：** source-local 必须 exact measured physical/live key；gathered active query 允许已接受 ordered-count domain 内预测，不要求每个 active query 的 RF feature tuple 都 exact；empty query 则必须 exact measured launch kind/key。`all_dummy` 是整个 source live=0，不是一个 idle lane live=0（`frontier/execution_time_predictor/moe_operator_curves.py:141–176`；`step5_moe_curves.py:157–165`）。不要把 `cost.exact_lookup=false` 自动判成覆盖失败。
- **A pricing：** 仅 PREFILL/CUDA_EVENT/ep_agnostic/live=0 使用 paired own-scope device activity（kernels + copies）；live rows 和 KO 维持原 median，保留 source_pricing declaration。依据：`frontier/execution_time_predictor/step5_moe_pricing.py:17–46`；predictor `:187–205`。不得使用 diagnostic whole-step prices、KO donor 或 idle 1/0 价格替代未测 active 1/1。
- **H64 active heldout topk 仍 REJECT。** `h200_64_prefill_00004_heldout_original / 88-90 / source_local / lane3 / moe_gating_routing_topk` 的 CV 13.066789%、12 kernels 同时不满足两条质量规则；4.310931169% prediction error 不使其合格。它有 qualified-training model support，是 evaluation-quality exclusion，不是新的 runtime support blocker（`E/admission_confirm02/summary.md:50–62`）。两 A packages 的未测 active 1/1 继续 unsupported；只有实际需要该 key 时才阻断对应执行，不补造 hypothetical gate。B 已接受的 H64D 最大误差 9.090909% 保持公开，不重新选阈值（B recommendation `:16`）。
- **覆盖结论只限本 case、冻结 workload/config/source/input 的实际 exercised schedule。** `canonical_position_schedule_coverage` 的赋值仅检查完整 run、两角色非空、成功调用、无 rejection/recording failure/cache miss（`R/observe_runtime01.py:263–267`）；它不是独立的所有可达 schedules/宽度/per-request physical ownership census。一个 FAILED prefix 连后来 demands 都未枚举；recording failure 则让观察 UNVERIFIED。完整 strict run 加终态 joins 足以确认该次实际 coverage，不保证别的 workload、native run 的全部调度或未 reached 旧 keys 的实际 execution。若要求更大的 global claim，最小缺失证据是**明确额外目标 schedule 的实际 demands 及其 support**，不是重复 unchanged observer 或扩大已工作的 harness。
- **Diagnostic only：** observer request metrics、call counts、first-seen samples 与旧 whole-step timing diagnosis 不关闭 clean G/E、native/Frontier routing agreement 或 whole ticket10。正式 runner 当前仍显式 balanced（`tests/integration/step5_pd/frontier_workload.py:83–86`）；只有 coverage consumption 与 analyzer routing review 后才可讨论切换。D31.10 和 clean G/E 分离保持不变（`requirements.md:208–228`，`plan.md:295–308`）。

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本 decision04 接单至本文；**当前前沿：** 主会话消费当前 normal terminal 后接受对应 case，再单独决定一次 observer。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 只读 prepared observer、已完成 artifacts 和必要 core；未改 hook 或扩展 harness。 |
| D2 细节反复重试 | CLEAR | 未重复 initializer、support、fit 或 observer；一次小型标准库读取总结旧 inventory/prefix 后停止。 |
| D3 支线问题修补 | CLEAR | 全部工作用于指派的 prerequisites、joins、coverage scope 决定。 |
| D4 可并行任务停滞 | CLEAR | 两个 initializer 已并行；本 audit 与主会话 records/route 工作独立，无进一步 delegation。 |
| D5 超范围镀金 | CLEAR | 只新增本文；无 source/script/config/model/cache edit 或新 gate。 |
| D6 分析空转 | CLEAR | 形成 CONFIRM 和明确最小 terminal evidence，不继续调查假设需求。 |
| D7 路线违背 | CLEAR | 无 launch、fit、Simulator、GPU/network、large dataframe、active pickle read 或 live polling。 |

**文档检查：** S1–S6 在本 slice 内未发现明显缺陷。Preparation/rebuild 的 pending/false 字段按被冻结的历史 snapshot 读取；`progress.md:357,359–360` 与 `plan.md:248–250` 记录后来准入和 once-only launches，不改 snapshot。全任务 records/route 审核仍归主会话。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets 合理，无需改动。
**需停止的偏离行为：** 无。

**接下去的路线：**
当前没有发现 prepared observer 的新实现 blocker；真正未满足的是当前 normal completion acceptance，以及尚不存在的新 runtime/terminal coverage evidence。
1. 消费 H32 / H64 当前 once-only normal 的真实 terminal；各自按上述退出、状态、identity 和 pair 条件验收。失败/timeout 留存原 partial state，不自动 retry，不撤销 A/B numerical eligibility。
2. 对已接受的 case，由主会话另行决定对应 prepared observer 一次执行；保持现有脚本/配置/边界，不由本 audit 授权。完成标志是完整 strict workload 和有效 recording，而不是只看到 position calls 或 COMPLETE 的字段初值。
3. 消费终态 source frames、deduplicated query set、本代 cache-load inventory、request metrics 和 29-key dispositions；确认该次所有 reached demands，再交 analyzer routing review；clean G/E 在其后单独执行/验收。任何新实际 rejection 才成为新的具体 blocker；不得将未 reached、heldout quality exclusion 或未测 hypothetical 1/1 变成新增 gate。

本 audit 的 verification：读取已完成 reports/receipts、prepared entrypoints、frozen commands、固定 128-row trace 和上述 core；一次 `timeout 30s /usr/bin/python3 -B` 标准库 JSON/gzip 读取旧 missing-key inventory 与已关闭 H64 prefix，observed A10/B19、旧 prefix 44 retained rows（43 unique successes + 1 rejection）、1 entered group。没有执行 runtime/import Frontier/pandas/pickle；因此不声称当前 initializer 完成或新 coverage PASS。唯一写入是本文。

## 4. 最值得关注的 3 点

1. **Prepared post-completion diagnostic：CONFIRM；当前 normal completion 与 launch decision 仍是前提。** 不改 observer，不重做已完成 A/B 检查。
2. **完整 strict run 可证明本次 exercised coverage；去重 query 的 first group 不能当逐组 ledger。** 用 source frames 取局部 live，保留所有 reached groups 和 29-key dispositions。
3. **H64 active heldout rejection、A active 1/1 unsupported 和 clean G/E 分离不变。** 不因小 prediction error 撤销拒绝；不因 operator support 通过就宣称 routing/E2E/global coverage。
