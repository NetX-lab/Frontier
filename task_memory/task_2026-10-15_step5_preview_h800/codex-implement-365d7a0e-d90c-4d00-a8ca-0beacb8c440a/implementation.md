**Modification History**

| Date | Change |
| --- | --- |
| November 4, 2026 HKT / November 3, 2026 UTC | Completed observed post-option-4 accounting, operator/transport ownership, exclusive classification and bounded sensitivity analysis. |

The assigned diagnostic is implemented; final acceptance remains with Claude. The detailed project report is [test_report_2026-11-03_post_option4_budget.md](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/test_report_2026-11-03_post_option4_budget.md).

**1. Assignment, scope and settled decisions**

Working root: `/data/ycfeng/Frontier/.worktrees/step5-preview`, caller-identified branch `feat/step5-preview`, HEAD `afbe6d13`. Let `T=task_memory/task_2026-10-15_step5_preview_h800` and `E=T/evidence/d31_13_post_option4_budget`.

Writes were confined to new diagnostics/small outputs in E and the new report named above. Existing requirements, plan, progress, reports, reviews, source, profiles and frozen worktrees were preserved. The pre-existing lead runner `E/run_curve_ge10.sh`, the lead's optional run-ID amendment in `build_curve_ge08.py`, and unrelated position-routing, `.pi/`, `.cortexkit/` and attention-census work were preserved. No Git operations, commits, installation, GPU operations, remote writes or delegation were performed.

Both required reviews were read completely, including F001–F003, the round-1 section-5 scope, F004 and round-2 R4 bounds. Applicable AGENTS.md and the named task decisions and evidence were read. R3's settled metric/coverage checks were reused rather than repeated.

YC's principle remains controlling: equal-payload collective prices are uniform; hardware/cluster instability, entry/exit skew, slowest equal ranks, stalls and layer-0 arrival remain recorded residuals. Frontier stays balanced. Native position_cyclic routing differences remain benchmark-specific. New modeling, profile-value changes and re-collection require YC approval.

The lead's ge10 curve was inspected without launching, stopping or modifying it. It launched at `2026-11-03T18:01:54Z`; its exit receipt reads **0**, with filesystem mtime `2026-11-03T19:12:57.895842Z` and `run.log` reporting `wall_s 4267`. These times are November 4, 2026, 02:01:54 and 03:12:57.895842 HKT. Attribution ran only after successful completion.

F004's command-binding prerequisite was satisfied by the lead's recorded preflight: the command selects the frozen ge10 summary under `step5-d31-13-payload`, SHA256 `89eaf12eb443ac26ccf4f822e1d9886d2bd869bd677163864d071f0a76f7bf62`. The selected backend loads two non-DP and nine DP curves. The lead's lane/stage ledgers are 3,629,317,528/7,061,405 bytes; they were read in place, not copied into E.

**2. Changes and evidence artifacts**

All listed files are new executor artifacts. No pre-existing file was edited.

| New script under E | Relevant symbols | Purpose |
| --- | --- | --- |
| `audit_inputs.py` | `identity:28`, `selected_csv:36`, `main:48` | Hash and compact retained native/source/profile/collective inputs, preserve physical CSV/JSONL references and source provenance. |
| `budget_audit.py` | `partition:53`, `dispatch_detail:77`, `expert_combine_detail:98`, `main:112` | Import follow-up-2 mappings/readers, reproduce current backend prices, compare observed terms and close complete/nested budgets. |
| `ownership_audit.py` | `OWNERS`, `main:57` | Produce 27 exclusive signed allocations, three ownership items per row, evidence needed, approval disposition and R4 bounds. |
| `verify_audit.py` | `digest:18`, `main:26` | Verify input identities, source parity, price/block/classification closure, independent reconciliation, curve receipt, footprint and bounded size. |
| `render_report.py` | `main:23` | Reproduce the detailed project report from retained JSON. |

The exact additional evidence files under E are:

- `audit_inputs.json`, `audit_inputs.log`;
- `fixed_budget.json`, `fixed_budget.log`;
- `ownership_audit_fixed.json`, `ownership_audit_fixed.log`;
- `verification_fixed.json`, `verification_fixed.log`;
- `source_reference_check.json`;
- `frontier_steps_ge10.json`, `frontier_steps_ge10.log`;
- `nonmoe_reconciliation_ge10.json`, `nonmoe_reconciliation_ge10.log`;
- `observed_budget.json`, `observed_budget.log`;
- `ownership_audit.json`, `ownership_audit.log`;
- `verification.json`, `verification.log`.

Together with the five scripts, these are 24 new evidence files totaling **1,985,837 bytes**. The new project report is **60,035 bytes**. Outputs are below the approximately 50 MB limit.

`audit_inputs.json` records 72 hashed input/source identities, scans 1,620 historical raw collective records and retains 27 graph-b16 records. Native blocks, TP attribution, rail decomposition and attention comparison were reused unchanged. The existing follow-up-2 attribution and reconciliation scripts were executed unchanged; their logic was not copied. Native attribution was not rebuilt.

A necessary diagnostic refinement exposes the inherited TP class's embedding reduction and logits all-gather while preserving its original complete partition. Also, the grouped-MoE profile includes local quantization, so an empty dispatch-quantization mapping is not proof of global absence. These findings change the interpretation, not an interface, model, source or price.

**Observed-versus-repriced check**

Both requested sizes retain 88 MoE waves and the same padded-16 collective footprint. No-host-delay sample counts change from **46 to 51** at 9 requests and **30 to 37** at 13. Every noncollective atomic median is unchanged.

| Term | ge08 ms | Current fixed ms | Fixed signed change ms | Observed signed change at 9 / 13 ms | Observed minus fixed ms | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 272 TP reductions | 3.321446406 | 2.073292780 | −1.248153626 | −1.248153619 / −1.248153619 | +7.09e-9 / +7.09e-9 | PASS |
| 85 FP8 + 3 BF16 dispatches | 15.119676596 | 14.454358178 | −0.665318418 | −0.665318418 / −0.665318418 | +1.78e-14 / +1.78e-14 | PASS |
| 88 combines | 12.605823803 | 11.207679844 | −1.398143959 | −1.398143959 / −1.398143959 | −1.24e-14 / −1.24e-14 | PASS |
| Total collective change | — | — | **−3.311616003** | **−3.311615996 / −3.311615996** | **+7.09e-9 / +7.09e-9** | **PASS** |

The fixed changes also match the acceptance references −1.248154, −0.665318, −1.398144 and −3.311616 ms within less than 0.000001 ms per term.

TP ownership is attention92 + dense4 + shared88 + routed88. Each decrement is applied once. `frontier/metrics/metrics_store.py:99–100,4380–4416` rounds layer components to nine decimal places before aggregation. Rounding the current TP price to 0.007622400 ms for the 96 stage reductions explains the 7.09e-9 ms difference. Wave TP sums retain their unrounded values.

**Complete observed device-body budget**

Units are ms per body. Native values are unchanged window means; Frontier uses the existing attribution reader's medians. Positive gaps mean native is longer.

| Complete partition | Native t036 | Frontier 9 | Gap t036/9 | Native t048 | Frontier 13 | Gap t048/13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Non-MoE classes | 12.234636 | 9.391745 | +2.842891 | 12.254833 | 9.517248 | +2.737585 |
| Dispatch, including preceding idle | 19.816509 | 14.454358 | +5.362151 | 20.823888 | 14.454358 | +6.369530 |
| Expert phase plus combine | 25.274967 | 22.610885 | +2.664083 | 26.162864 | 22.610885 | +3.551979 |
| Native post-collective tail | 0.106127 | 0 | +0.106127 | 0.103647 | 0 | +0.103647 |
| Unmatched Frontier terms | 0 | 0.004692 | −0.004692 | 0 | 0.004692 | −0.004692 |
| **Total** | **57.432239** | **46.461679** | **+10.970560** | **59.345231** | **46.587183** | **+12.758048** |

Dispatch's exclusive nested split is transport +0.957058/+1.138379, rare events +1.845258/+1.814667, ordinary rail/peer wait +1.245083/+2.206385, layer-0 engine arrival +0.623847/+0.663238 and preceding idle +0.690907/+0.546861 ms.

The combined expert/combine block splits into combine transport +0.733936/+0.664905, critical-rail excess +1.233455/+1.688958 and unresolved work/boundary remainder +0.696692/+1.198116 ms. Native expert peer wait **2.485837/3.229432 ms is diagnostic only and is not added** atop Frontier's routed maximum.

The inherited TP subtotal is 1.869439/1.873735 ms, comprising matched reductions 1.839930/1.837900, embedding reduction 0.004912/0.005697 and logits all-gather 0.024597/0.030138. Thus the broader approximately −0.20 ms difference is not a matched transport-only correction. Matched reductions differ by −0.233363/−0.235393 ms.

All complete and nested partitions close within 0.01 ms. Maximum independent native record errors are 6.87e-6/5.79e-6 ms. Native retained-tail versus class-derived-tail differences are 9.78e-7/7.54e-7 ms. Unmatched Frontier terms are input_cast 0.00255225 + final_residual 0.00128 + two 0.000429873 ms gaps; independent unmatched errors are −1.01e-9/+2.70e-8 ms. Classification closure errors are −1.78e-15/+3.55e-15 ms. Layer-0 pause and TP exit skew are each counted once within non-MoE.

**Ownership and classification**

Aliases: `N=T/native_pd_20261020/image_source`, `C=T/step5_comm_20261020/image_source`, `P=/data/ycfeng/tmp/d29_published_sources01/source`, `ML=N/vllm/models/step5/nvidia/model.py`. Frontier paths below resolve under frozen `/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload` at `e7544abe`.

Native startup confirms TP8/DP4, BF16 model, FP8 quantization and FULL_AND_PIECEWISE with capture size16. Runtime bindings identify P. P's model matches the expected native hash. N's model differs only in the position-scoping import/wrapper; operator callers are unchanged, with P line offsets +4 through the main model and +9 for logits. Exact C++ attention launch and full inherited native environment are not retained.

Categories are (a) residual under YC's principle, (b) native benchmark difference, (c) confirmed payload/configuration price error, or unresolved. **No (c) candidate was established.** Approval code A means no eligible price under the settled principle/decision; changing it requires YC's decision. Y means approval is required before new modeling, profile editing or re-collection. Existing-data CPU analysis needs no new approval.

| Exclusive allocation | t036 / t048 ms | Category | Native caller | Profile boundary and Frontier owner | Approval |
| --- | --- | --- | --- | --- | --- |
| Attention callable | +0.414835 / +0.362371 | unresolved | ML:1409,1423; N/vllm/models/step5/nvidia/sparse_attention.py:17–21,66 | frontier/profiling/step5/vllm_wrapper.py:202–203,252,293–306,552–566 times clean complete callable, excludes TP, builds metadata before timing; owner stage:step5_layer_e2e | Y |
| Input norm | +0.047540 / +0.047390 | unresolved | ML:2025,2029,2036 | frontier/profiling/linear_op/linear_op_impl.py:981–989 includes norm/fused residual; owner stage:attn_norm_time | Y |
| Residual versus FFN merge | +0.032164 / +0.031936 | unresolved | ML:1976–1979,2001 | linear_op_impl.py:99–103,964–970 times add_fp32; owner post_combine:step5_ffn_merge; attention residual scope differs | Y |
| Shared expert plus post-attention norm | +0.125500 / +0.118781 | unresolved | ML:1817,2050,2057 | linear_op_impl.py:958–970,1004–1009 includes shared operators/norm, excludes CC; pre_dispatch shared/norm owners | Y |
| Router GEMM | +0.062829 / +0.062968 | unresolved | ML:1819 | frontier/profiling/moe/moe_wrapper.py:222–235 separates gating and routing; owner moe_gating_linear | Y |
| Representative position routing | +0.724218 / +0.724218 | b | ML:1821–1823; P/vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py:236–260,382–405 | frontier/profiling/moe/moe_impl.py:294–312,348–360 profiles balanced fused top-k; owner moe_gating_routing_topk | A |
| Remaining routing class | +0.198441 / +0.200450 | unresolved | Same routing caller | Same owner; traced versus representative profile remainder | Y |
| FP8 source dispatch quantization | +0.200748 / +0.200409 | unresolved | C/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py:37–45,155–157 | Collective timer excludes casts; moe_vllm_kernel.py:938–944 and fp8_block_experts.py:9–13,182–208 include local NoDPEP quantization; candidate owner routed_compute/moe_grouped_gemm | Y |
| Dense MLP | +0.015011 / +0.015514 | unresolved | ML:2011 | linear_op_impl.py:958–963,1004–1009 includes dense/norm; stage MLP operators own compute, TP separate | Y |
| Logits compute | +0.042883 / +0.043008 | unresolved | ML:2413–2416; C/vllm/v1/worker/gpu/model_runner.py:1641–1642,2164–2166 | Absent from merged compute tables; sampler boundary possible but sampler_e2e is zero with CPU modeling skipped | Y |
| Matched 272 TP reductions | −0.233363 / −0.235393 | unresolved | C/vllm/model_executor/layers/linear.py:1781; fused_moe/runner/moe_runner.py:483–515 | vllm_collective_benchmark.py:467–470,555–593 times TP8 graph collective; 272 CC owners | Y |
| Embedding reduction | +0.004912 / +0.005697 | unresolved | C/vllm/model_executor/layers/vocab_parallel_embedding.py:529–563 | Separate benchmark row; measured-path embedding owner unestablished; dummy owner inactive | Y |
| Logits all-gather | +0.024597 / +0.030138 | unresolved | C/vllm/model_executor/layers/logits_processor.py:128–135,187–195; ML:2415–2416 | Separate all_gather row; no matched body CC owner, output/sampler scope unresolved | Y |
| TP exit skew | +0.219841 / +0.223579 | a | linear.py:1781; moe_runner.py:515 | No skew profile/Frontier rank term; residual counted once | A |
| Layer-0 pause | +0.333717 / +0.354025 | a | ML:2041 after vocab_parallel_embedding.py:562–563 | Native idle interval; residual counted once | A |
| Conditional extra routing gaps | +0.416117 / +0.416117 | b | ML:1817–1823,2041,2050 | frontier/execution_time_predictor/kernel_gap.py:95–126,157–207; 11×88×existing graph proxy, already inside idle allocation | A |
| Remaining non-MoE idle/count/proxy | +0.212902 / +0.136378 | unresolved | Same operator boundaries | Stage/pre/post gaps; attention CUDA/DEVICE_EVENT gaps suppressed at kernel_gap.py:195–198; routed gaps remain inside expert block | Y |
| Dispatch transport | +0.957058 / +1.138379 | unresolved | naive_dp_ep.py:181–187 → C/vllm/distributed/device_communicators/all2all.py:85–97,144–152 | Benchmark:481–493,555–593 excludes preparation; phase:dispatch and DP all_gatherv CC own transport | Y |
| Dispatch rare events | +1.845258 / +1.814667 | a | all2all.py:148–152 | No admitted stall/skew term; residual inside dispatch | A |
| Dispatch ordinary rail/peer wait | +1.245083 / +2.206385 | a | all2all.py:148–152 | No rank/rail term; residual inside dispatch | A |
| Dispatch layer-0 engine arrival | +0.623847 / +0.663238 | a | all2all.py:148–152 | No arrival term; distinct from non-MoE pause | A |
| Dispatch preceding idle | +0.690907 / +0.546861 | a | naive_dp_ep.py:155–187 | Native interval before kernel, no matched standalone profile; inside dispatch block | A |
| Combine transport | +0.733936 / +0.664905 | unresolved | naive_dp_ep.py:210–245 → all2all.py:163–173,193–205 | Benchmark:494–496; shared _reduce_scatterv at cuda_communicator.py:512–620; phase:combine/DP CC owner | Y |
| Combine critical-rail excess | +1.233455 / +1.688958 | a | all2all.py:172,204–205 | No slowest-rail price; residual inside combined block | A |
| Expert/combine work/boundary remainder | +0.696692 / +1.198116 | unresolved | ML:1821–1823; C/vllm/model_executor/layers/fused_moe/modular_kernel.py:1200,1382,1424–1501 | Inclusive grouped profile; separate shuffling suppressed at moe_operator_times.py:599–604; routed maximum plus combine retains ownership | Y |
| Native tail | +0.106127 / +0.103647 | unresolved | logits_processor.py:128–135; model_runner.py:1642,2164–2166, nearest output callers | Tail not operator-attributed; output/sampler scope unresolved | Y |
| Already priced unmatched Frontier terms | −0.004692 / −0.004692 | unresolved | ML:2131,2142–2143 | linear_op_impl.py:1162–1196; stage input_cast/final_residual and their gaps are charged | Y |

| Category subtotal, not an additional budget | t036/9 ms | t048/13 ms |
| --- | ---: | ---: |
| a: recorded residuals | +6.192106 | +7.497712 |
| b: representative/conditional benchmark differences | +1.140335 | +1.140335 |
| c: established price errors | 0 | 0 |
| Unresolved signed allocation | +3.638119 | +4.120001 |

FP8 ownership remains unresolved because the profile's local quantization must be reconciled against source-local16 versus gathered/routed feature rows. Both16/64-row EP32 profile evidence is retained. Active balanced feature construction is `moe_routing_workload.py:715–741,810–814`; the position-only gathered branch at784–808 is inactive. Appending +0.20 ms would risk double counting.

Native prepare_varlen contributes **0.168865/0.169754 ms inside** the attention difference, not an additional amount. Supplementary retained Python caller paths are `P/vllm/v1/attention/backends/flash_attn.py:813–847,1599,1754–1771` and `P/vllm/vllm_flash_attn/flash_attn_interface.py:122–173,393–424`. Exact C++ launch and per-call cached metadata remain unresolved. The special sparse path requiring capability103 is not an H200 caller. At SWA16/context6144 the profile has Kineto span44.000977 µs, kernel sum43.840 µs, single-replay event38.463999 µs and actual amortized price36.330285 µs. Summed traced kernels cannot replace that event price without matching timing evidence.

The existing graph-gap proxy is0.429872644 µs from1,374,424 Qwen3-235B gaps on H200/torch2.8/cu128, whereas Step5 uses torch2.13/cu130. Proxy/count ownership is unresolved; attention's event composite intentionally suppresses separate gaps. The routing allocation is representative and its gap allocation conditional, not a simulated routing switch.

**Transport matching audit**

| Padded16 operation | Dtypes/columns | Input/output bytes per rank | Group and mode |
| --- | --- | ---: | --- |
| FP8 dispatch | FP8[4096], FP32 weights[8], int32 IDs[8], FP32 scales[32] | 68608 / 274432 | DP4 across eight rails, graph |
| BF16 dispatch | BF16[4096], FP32[8], int32[8] | 132096 / 528384 | DP4 across eight rails, graph |
| Combine | BF16[4096] | 524288 / 131072 | DP4 across eight rails, graph |
| Matched TP | BF16[4096] | 131072 / 131072 | TP8 within a node, graph |

Source geometry and benchmark receipts support these matches; exact native per-call tensor/stride/buffer receipts are incomplete. Live request counts alone do not prove physical padded rows. Native preallocated combine output and historical ordinary reduce-scatter share `_reduce_scatterv`; the API difference proves no extra timed copy.

Native uses position_cyclic. The benchmark uses predetermined ones tensors and performs no live routing. For this allgather/reduce-scatter algorithm, expert assignment distribution alone does not change full collective bytes. Routing therefore does not establish a payload-price error.

Kernel families match at the available level: NCCL RING_LL dispatch/combine and FlashInfer one-shot TP. Benchmark receipts record vLLM0.1.dev22912+g8224bb82f, torch2.13/cu130, NCCL23007, symmetric memory false and batch invariant false. Published/profile prepare/all2all/communicator source hashes match; native has no explicit corresponding override, but its full inherited environment was not recorded.

The estimators are different. Native transport is the shortest **individual kernel** per call, averaged across calls/rails/window. Benchmark graph mode times a replay containing five calls, divides by five, takes the shortest rank and then medians over repeats/pass/call-site pools (`vllm_collective_benchmark.py:214–279,555–593`). A minimum of five-call means is not a mean of single-call minima; event intervals can include gaps excluded by kernel duration. Dispatch end-alignment uncertainty is approximately ±0.35 ms across layers; combine uncertainty is approximately ±1.2 µs/call. No deterministic transport price error is established.

**Decision table under the R4 bounds**

**Hypothetical sensitivity analysis for YC's decision. No candidate price is approved, implemented, or admitted. It is not a simulated result or a calibration PASS.**

Measured full-workload ge10 baselines are separate from the two-window diagnostic:

| Measured baseline | Native TPOT mean ms | ge10 TPOT mean ms | Signed relative error | Mean within0.1 | All metrics |
| --- | ---: | ---: | ---: | --- | --- |
| E / DP2 | 53.302554 | 48.234706 | −0.095077010 | PASS | 12/14 |
| G / DP4 | 61.258205 | 51.224628 | −0.163791556 | FAIL | 2/14 |

| Hypothetical case | Eligible established c candidates | Signed assumed change ms | Mean under empty set ms | Relative error | Status |
| --- | --- | ---: | ---: | ---: | --- |
| E | None | +0.000000 | 48.234706 | −0.095077010 | Empty-set identity only; nonzero projection UNVERIFIED |
| G | None | +0.000000 | 51.224628 | −0.163791556 | Empty-set identity only; nonzero projection UNVERIFIED |

The empty-set identity assumes unchanged scheduling. No workload-frequency/critical-path weights have been established for the two windows; no DP4 gap is transferred to E/DP2. Nonzero projections require established ownership/timing, applicability and workload weights, or separately approved simulation after a price decision. E's TPOT mean already passes; its failures are TPOT p50−0.104804902 and E2E p50−0.102680632. A mean-only projection cannot establish E14/14. Any future confirmed TP decrease must retain its negative sign.

**3. Executed verification**

Commands ran from the working root, CPU only. Aliases are:

```bash
T=task_memory/task_2026-10-15_step5_preview_h800
E=$T/evidence/d31_13_post_option4_budget
F=/data/ycfeng/Frontier/.worktrees/step5-d31-13-payload
R=/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python
P=/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python
O=/data/ycfeng/tmp/d31_13_post_option4_budget/curve_ge10
M=$O/metrics/stepfun_ai_step_5_preview/online_serving/curve_ge10
```

Exact acceptance commands, with stdout/stderr retained in the named logs:

```bash
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/audit_inputs.py" --output "$E/audit_inputs.json" > "$E/audit_inputs.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 120s "$R" -B "$E/budget_audit.py" --output "$E/fixed_budget.json" > "$E/fixed_budget.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/ownership_audit.py" --budget "$E/fixed_budget.json" --output "$E/ownership_audit_fixed.json" > "$E/ownership_audit_fixed.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 3000s "$R" -B "$T/evidence/d31_13_nonmoe_device_time/frontier_step_attribution.py" "$M" --sizes 9 13 --output "$E/frontier_steps_ge10.json" > "$E/frontier_steps_ge10.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 600s "$R" -B "$T/evidence/d31_13_nonmoe_device_time/nonmoe_reconciliation.py" --native /data/ycfeng/tmp/d31_13_nonmoe/native/blocks_t036.json /data/ycfeng/tmp/d31_13_nonmoe/native/tp_ar_t036.json --frontier "$E/frontier_steps_ge10.json" 9:no_host_delay --native /data/ycfeng/tmp/d31_13_nonmoe/native/blocks_t048.json /data/ycfeng/tmp/d31_13_nonmoe/native/tp_ar_t048.json --frontier "$E/frontier_steps_ge10.json" 13:no_host_delay --output "$E/nonmoe_reconciliation_ge10.json" > "$E/nonmoe_reconciliation_ge10.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$F" timeout 120s "$R" -B "$E/budget_audit.py" --ge10-steps "$E/frontier_steps_ge10.json" --output "$E/observed_budget.json" > "$E/observed_budget.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/ownership_audit.py" --budget "$E/observed_budget.json" --output "$E/ownership_audit.json" > "$E/ownership_audit.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/verify_audit.py" --budget "$E/observed_budget.json" --ownership "$E/ownership_audit.json" --output "$E/verification.json" > "$E/verification.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 timeout 120s "$P" -B "$E/render_report.py" --budget "$E/observed_budget.json" --ownership "$E/ownership_audit.json" --output "$T/test_report_2026-11-03_post_option4_budget.md"
```

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Provenance scan | Compact hashed inputs and selected raw receipts |72 hashes,1620 raw records,27 selected | PASS |
| Fixed repricing | Reference changes within0.01 ms | Largest reference error below0.000001 ms | PASS |
| Existing attribution | Requested FULL/no-host-delay sizes |51 steps at9,37 at13;88 waves each | PASS |
| Existing reconciliation | Match independent class/body output | Agrees with observed budget | PASS |
| Observed repricing | Per-term/total error≤0.01 ms | Maximum7.09e-9 ms | PASS |
| Complete/nested budgets | Closure≤0.01 ms | All pass; independent native errors≤6.87e-6 ms | PASS |
| Classification | Exclusive complete rows, ownership items and no admitted prices |27 rows, closure≤3.55e-15 ms, empty c set | PASS |
| Final verifier | Hashes/parity, receipt/footprint, arithmetic, reconciliation and size | **123 checks PASS** | PASS |
| Report generation/sanity | Observed report, no pending status, bounded inventory |60,035 bytes; Modification History first; no PENDING/interim text | PASS |

All acceptance commands exited0. Initial exploratory probes encountered incorrect guessed paths/CSV limits, a wrong public comm-domain argument and unavailable plain `python`; these were corrected using the documented interpreters and `ATTN_TP`. They are not represented as successful acceptance checks. Existing non-monotone-curve warnings remain in the logs and did not prevent loading. No source/backend/profile was changed to resolve a harness error.

The earlier fixed-only verification is retained separately. Final verification hashes the observed attribution/reconciliation JSONs and records the lead completion receipt and ledger sizes. Large ledgers are not claimed to have been hashed by this audit.

Settled round-1 metric reproduction, eager coverage and payload checks, round-2 focused three-test PASS, and the lead's186-test log were inspected/reused, not rerun here. New formal E/G calibration runs, full unit/fidelity suites, native attribution rebuilds, new measurement and GPU checks were NOT_RUN because this diagnostic changes no runtime source or profile.

**4. Remaining work and evidence for Claude**

No prerequisite blocks completion of this diagnostic. Scientific unresolved findings remain deliberately unresolved:

- Quantization: reconcile source-local versus inclusive grouped/gathered input features, defer flags and kernel-count ownership before adding any preparation price.
- Attention: obtain exact C++ preparation launch and native per-call scheduler metadata, then match an untraced/profile timing basis. A visible traced kernel alone does not establish an additive price.
- Small/output items: establish fused norm/merge boundaries and embedding/logits/sampler device-versus-host ownership, with matched timings.
- Transport: establish actual serving bytes/dtypes/strides, graph/buffer/effective-environment receipts and a like estimator. Current native-minus-benchmark differences are not confirmed deterministic errors.
- Workload projection: establish critical-path/frequency weighting and DP2 applicability before a nonzero E/G projection.

Per-row evidence-needed fields are retained in `ownership_audit.json`. Existing-data CPU analysis can continue without new approval. Re-collection, profile editing or new modeling requires YC approval. Hardware/cluster residuals remain unmodeled under the settled principle even if later RCA explains them.

The two windows are nearby loads, not request-identical paired traces: native t036 covers108 engine-steps with9–10 live requests, t04892 with12–13. Native means and Frontier component medians have different statistical bases. Traced periods69.07/70.56 ms exceed untraced61.71/63.89; bodies57.43/59.35 are near untraced host-forward medians57.82/59.06 but have different boundaries. This supports, without proving, small body trace effects. Rare-event frequency, clipping, equal-end alignment and kernel-versus-event uncertainty remain visible.

The device-body gaps **10.970560/12.758048 ms are not forced to equal** workload-wide G TPOT deficit **10.033576687 ms**. Whole-workload timing includes host/input/output intervals, scheduling, dummy cadence and other loads. The fixed decrement3.311616 ms also differs from G's measured full-workload TPOT decrease2.986333 ms; no causal allocation of that difference is manufactured.

**5. Review handoff**

Claude should inspect the reused mapping, complete three-block budget plus tails, TP embedding/logits split, inclusive quantization finding, attention timing basis, conditional routing allocations, the no-peer-wait rule and the empty-c sensitivity table. The bounded observed budget, ownership and verifier commands can be rerun against retained JSON; another long curve/native/GPU run is not needed merely to review this diagnostic.

Claude still owns the F001 rewrite of the old option-4 report section6, task-record updates, review, acceptance and commits. Formal0.1 results remain **E12/14 and G2/14**. This implemented diagnostic does not claim that YC or Claude accepted the changes, approved a price or achieved calibration PASS.
