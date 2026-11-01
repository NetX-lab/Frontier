Modification History

| Date | Change |
| --- | --- |
| 2026-11-01 | Independently correct the timeout denominator and recommend one unchanged-cap, current-cache seeded recovery, subject to audit and provenance corrections. |

## 1. 规划完成情况

Task ID: `D31.11-timeout-recovery-decision04`. Analyzer: `custom/gpt-6.1-sol-sys-ptu`.

**决定：CONFIRM WITH CHANGES。** 选择 existing exact-name/SHA seeded **new-root normal recovery**，每路一次、仍为 **7200 s**；当前没有证据要求先修改 source。前提是主会话接受独立 current-cache audit，并修正新 entry 的 terminal/start provenance。**不确认复制原 entry 后直接启动，不保证完成，不允许 automatic observer / third try。** 本会话没有启动 recovery，也没有读取 pending cache audit。

**汇总：** PASS 3｜SKIPPED 1｜TODO 1

| 子任务 | 状态 | 简要依据 |
| --- | --- | --- |
| Timeout 阶段和成本解释 | PASS | 两路 actual124；完成调用和 gap 是两个成本项，不是 stall 或纯 CV/parse 测量。 |
| Production denominator / reuse / remaining inventory | PASS | 实际 partition key 对应18/14个 decode groups；692/328是 input-id × layer-group pairs。 |
| 选择最小 recovery 路线及执行边界 | PASS | 历史同路径 warm COMPLETE 和当前48/20个 missing model slots 支持一次 bounded recovery。 |
| Current cache integrity / seed eligibility | TODO | 独立 cache audit 的结果尚未消费；143个 published names 本身不证明可恢复。 |
| Launch / fit / Simulator / profiling / cloud | SKIPPED | 明确禁止；只写本 decision 和相邻 small JSON。 |

### Denominator：拒绝100 h / 43 h推论

以下 source 引用均相对 clean `/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify/`。当前运行 root 简称 **R**：`/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01`。

- `frontier/execution_time_predictor/moe_dataset_training.py:70–75` 的 group key 是 **moe_layer_ids + native_binding + moe_prediction_coverage + gathered_physical_rows**，不是 input_id。`prediction_family_trainers.py:141–147` 每个 facts group 进入一次 recursion。
- B qualified `models01/<case>/decode/KERNEL_ONLY/summary.json` 与当前输入 SHA 相同。其63/49个 **operator partitions** 按以上 production fields 去掉 operator 维度，分别得到 **18/14** 个 groups：两个 native groups（`3-87` DeepGemmExperts、`88-90` TritonExperts），分别9/7个 gathered widths。详见相邻 `recovery_decision04.json`。
- 对当前 `inputs02/decode/moe_kernel_only.csv.receipt.json` 的 `retained_physical_cells` 做独立 stdlib 集合计数：H32有346个 input_id，乘两个 layer groups得到692；H64有164个，乘两个得到328。**692/328准确含义是 retained `(input_id, moe_layer_ids)` pairs。** 同一训练 group 包含许多这些 inputs；它们不能当 recursion 次数。
- 旧 accepted warm logs 实际只有18/14个 `Loading MoE data for decode`（旧 H32 log lines401–2992、H64 lines419–1755），并 actual exit0 / COMPLETE。当前 logs 的11/12个 marks 表示10/11个 groups完成、下一个已进入，**不是只完成2–4%的训练 groups**。

### Typed contract、dedup 和预计剩余调用

`prediction_model_identity.py:125–160` 的 selected typed identity 故意排除 physical layer occurrence；不能按3–87这85层逐层拟合。另一方面，`prediction_family_trainers.py:162–188` 的 FFN signature 还包含 native context、frame scope、precision、row metadata、features 和 gating context；`step5.py:556–564` 把 selected native metadata 写入 measurement identity。因此18/14个不同 width/native groups不会因为 typed contract 相同就全部合并。

`prediction_family_trainers.py:1683–1693` 每个 MoE operator产生 duration/count两次调用。Shared expert三项、post-attention norm和Step FFN merge每个group再产生10次调用；这些 signature虽然随group再调用，实际 `_fit_single_model` 可以加载先前相同 cache key。当前143次 creation均为不同 `(model_name, model_hash)`，其余115/125次为本generation复用；不存在“258/268个全新模型”。

| Structural inventory | H32 | H64 |
| --- | ---: | ---: |
| Decode groups | 18 | 14 |
| Decode operator partitions / duration+count slots | 63 / 126 | 49 / 98 |
| Decode全部调用（含shared/norm/merge reuse） | 306 | 238 |
| 当前真实 PREFILL / DECODE调用 | 80 / 178 | 80 / 188 |
| 预计最终全部调用 / unique cache keys | **386 / 191** | **318 / 163** |
| 尚未完成调用 / 新MoE duration-count slots / 非MoE reuse slots | **128 / 48 / 80** | **50 / 20 / 30** |

H32剩余8个BF16/Triton groups：每组linear、topk、grouped_gemm各一对，共48个slots。H64剩余3个groups，包含1个带input_quantize的FP8 group：三项各3对，加quantize一对，共20个slots。具体 widths集合及每种model的剩余slots见JSON；**没有在本次权限下计算未来精确model hashes或证明其全部可加载。** 上表是由完整qualified inventory、已完成calls和source导出的预期，不是替代真实COMPLETE的硬编码验收。

旧 H32最终382而非386，因为旧PREFILL KO gate/topk各只调用一对，当前各两对；当前PREFILL多4 calls/keys。H64 PREFILL调用数不变。Cost report按秒级family log marks切phase，把当前4个PREFILL calls错分到DECODE；应按fit_calls中明确的cluster字段计数。这个边界问题不改变它的整体wall/gap totals。

### Timeout实际原因与 cost limits

Observed：cost `timeout04_cost.json` 给出两路 completed-call wall **3982.1 / 4038.1 s**，inter-call wall **3162.1 / 3055.0 s**；99%左右的large-gap wall含MoE read-completion log。当前最后记录均为下一个group的 `Loading MoE data for decode`，state无active_fit。结合source顺序，**kill发生在下一group准备阶段、很可能CSV读取中**；没有SIGTERM时stack，不能称为抓到的parse traceback。

`_fit_single_model` 本身包含df hash、cache lock/load、estimator creation、CV、score和publish（`prediction_family_trainers.py:1767–1826,1889–1942`）。因此3982/4038不是纯CV时间。独立匹配143条 `CACHE MISS`→`✓ Trained model ... with MAPE`，秒级log interval累计 **3910 / 3955 s**；这支持estimator-bearing部分很大，但该proxy仍包含estimator setup/score，不是isolated `GridSearchCV.fit` 或CPU time。

Repeated full CSV reads是**真实的准备成本问题**。深层实际路径包括：outer enumeration read（trainer:143）、每group silent preflight read（`layer_contract_resolution.py:393`）和每operator `_load_moe_df` read（loader:695–697）；只优化outer loop不能消除后两项。每路当前完成decode groups均有39个logged operator read ends；full decode预计有82/64次CSV reads（outer1 + per-group18/14 + per-operator63/49），不是几十万次。Gap也含typed validation、row filtering及support preparation，**3131/3020不是纯parse time**。

最小因果解释：cold cache的143次estimator creation，加重复decode preparation，累计超过7200；现有日志持续推进，没有证据支持独立stall/error。重复read是优化机会，**未证明它会阻断 current-seeded 7200 recovery**。

### Recovery economics：历史反证比错误线性外推更强

旧同路径warm H32实际 **6777.160 s / 46 missing fits / 336 seed-load calls / COMPLETE**；H64 **4446.208 s / 17 fits / 301 loads / COMPLETE**。来源：旧 `normal_complete01/<case>/result01.json`、`normal_state01.json`；此前 `runtime_preparation02/execution_decision03.md:52–56` 已明确这些不是新ETA。

当前预计缺48/20个模型slots，接近旧46/17；new current seeds省掉已完成约66–67分钟的creation-call wall，不会省掉read/validation。当前decode gzip较旧仅约 **+1.45% / +3.30%**（rows12278→12456 / 11431→11808）；group总数不变。**这支持一次同cap bounded warm attempt，比先改核心source更小、更有直接成功先例。** 它不支持扩大cap或承诺成功：H32旧warm只有约423 s余量，准入变化、48个剩余fit和host variance可能耗尽余量。H64余量较大，但也不是保证。

## 2. 偏离检测

**结论：** 未偏移，正常推进。
**检测窗口：** 本decision接单至本artifact｜**当前前沿：** current-cache audit接受 + recovery entry provenance修正 → 一次正常恢复 → actual position coverage → analyzer routing review → clean G/E。

| 模式 | 判定 | 依据 |
| --- | --- | --- |
| D1 工具打磨 | CLEAR | 仅检查决定所需metadata、source和旧actual receipts；未扩建harness。 |
| D2 细节反复重试 | CLEAR | 无workload retry；不同metadata probes纠正denominator、call inventory和cost含义。 |
| D3 支线问题修补 | CLEAR | 无source修改或无关修补。 |
| D4 可并行任务停滞 | CLEAR | 未poll/delegate；cache audit由独立owner继续，case completion独立接受。 |
| D5 超范围镀金 | CLEAR | 不为未证明的blocking问题先加core cache/flag。 |
| D6 分析空转 | CLEAR | 已选择一次bounded recovery；不继续找更多ETA或重跑分析。 |
| D7 路线违背 | CLEAR | 保留A/B已采用决定、source/options/hash和独立后续门槛。 |

**文档检查：** 当前plan.md:252及progress.md:366–367保留调查→analyzer决定的真实依赖，S1–S6未发现本slice的明显缺陷。Cost report的denominator/ETA尚未被parent接受，不把它当新的spec或blocking依赖。
**归因：** 无。

## 3. 纠正建议

**分支：** A：spec/tickets合理，无需改动。
**需停止的偏离行为：** 无。不得使用692/328和100h/43h作为launch/source-change依据；主会话在消费cost结论时引用本更正，不修改protected原证据。

**接下去的路线：**

1. **消费current cache audit，不重做/poll。** 只使用R当前每路143个已published、被audit证明完整、duration/count pairing与source/identity一致、exact name/size/SHA可复用的文件。不要seed旧187/163 cache、standalone candidates或临时pickle；不要relabel。若143中有拒绝项或pair不完整，重新提交具体seed/missing inventory给analyzer，而非宣称本决定仍覆盖原成本。
2. **准备new-root recovery，必须修正旧entry provenance。** 新root为 `/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04`；本probe时不存在，也没有创建它。以R的实际 `normal_init02/command.json`、options和当前external terminal/start evidence为origin。原entry `R/run_recovery_init01.py:18,39,51–55,101–102` 仍指向legacy ORIGINAL_ROOT和旧terminal/call count，**不能原样复制后仍引用旧PID/256/271**。新entry必须检查R当前actual124、当前Python PID/start identity以及完整process tree/group退出证据，再记录当前258/268 calls。绑定current audit/seed manifest、current entry/new entry SHA和新command provenance；原R全部文件保持不变。
3. **Command diff严格只有2个value。** 181 argv elements中仅index118 `--metrics_config_output_dir`和index120 `--metrics_config_cache_dir`改为newroot对应 `normal_init02/metrics`、`normal_init02/cache`。其他179 elements、original profiling path strings、predictor options、所有model hash算法/source604/submodule3dac不变；不改log_level或任何第三/第四个argv字段。`prediction_model_registry.py:58–126`没有metrics destinations，:149–165仍包含profiling paths和df content/index；原path不变是seed可命中的必要条件。按`json.dumps(argv, indent=2)+'\n'`，拟议新commands SHA为H32 `4ca89567d5627ebca397f2abfd67c3d02eacdbc462736d0664eee2c0fd668f35`、H64 `2b7688d1b3c3afa2e6b46c7e8ac8f84d92d69d6570b854e3dd2165b53b972079`；它们尚未写盘。Options SHA见JSON，unchanged。外层entry/newoutput/TMPDIR路径变化不等于额外改变predictor argv。
4. **主会话接受prepared差异后各启动一次。** 保留clean604 workdir、4 CV workers、single-thread BLAS/OMP、原WANDB关闭和每process 30 GiB `RLIMIT_AS`（不是整case RSS预留），shell `timeout 7200s`。两路独立、资源允许则并行；记录真实PID/start identity、UTC、process tree及actual returned exit。不要自动observer，不增加timeout，不改变fit入口/hyperparameters，不cleanup，不自动第三次。
5. **每case独立验收normal。** actual exit0 + COMPLETE + registered PREFILL/DECODE + frozen source/options/command identities + `seeded_keys_refit=0`，逐个seed name/SHA加载和final cache/fit_calls/duration-count pairs一致。JSON的386/318、191/163是inventory预期；差异必须解释，不以数量代替验收。Timeout/failed继续保留external terminal和partial cache，不触发新的尝试。Normal接受后由parent单独执行已确认observer；coverage/routing/G-E无自动关闭。

**若本次bounded recovery再次timeout：** 这才是更强的“warm preparation挡住7200”证据；停止第三try，按新trace提交 **source优化 vs 更大cap** 的具体决定。这里没有实施授权或完成承诺。

可提交的最小source提案是：在既有 `ProfilingDataFrameLoaders` 的MoE raw-input owner增加 **initialization-lifetime raw-frame reuse**，让outer grouping、`LayerContractResolution` preflight和per-op loader复用同一路径/相同parser policy的读取；不要在registry/hash算法加旁路。现有per-recursion `moe_df_cache`只覆盖legacy分支，position分支直接read，不能解决跨group重复；`_step5_attention_inputs`现有初始化生命周期及finally release可供沿用。保持default parser与Step `float_precision='round_trip'`两种真实可达policy分开，除非先证明输出逐值一致；“严格read once”不能偷偷统一parser改变hash。保持full validation、original file identity、frame列序/行序/原index、precision/source metadata、`df.to_json()`和所有现有hash不变；禁止reset_index、提前只保留合法行或跨初始化/global stale cache。释放raw frames并验证30 GiB下peak memory，不能用两个大型frames换未测的OOM风险。

对应regression probe应走真实 **多group、多operator recursion + silent preflight + per-op selection**，以small typed fixture/mock-fit统计`pd.read_csv`每个 `(original_path, parser_policy)`最多一次，并对比旧路径的selected frames/index、exact model hashes、duration/count identity与malformed-metadata rejection。单group或只验证outer read计数不够。该source改变须由parent提出明确scope、验证和source/source-freeze迁移方案并获相应批准；本次明确read-only权限不允许实现，也不需要现在扩大scope。

### Verification及限制

已执行四组 `timeout 60s /usr/bin/python3 -B - <<'PY' ... PY` stdlib metadata probes：读取最多约4.2 MB的单个qualified summary、约1.5 MB的receipt、fit_calls和约0.5 MB logs；无full raw CSV、pickle/manager import、fit或网络。独立集合计数、model/call计数、秒级log intervals、old gzip stat和181-element diff结果记录在相邻JSON。验证未使用CPU profiler或stack sample；cache audit未消费；未来exact hash清单和新recovery entry仍未验证。Diagnosis skill的workload reproduction/instrument/fix phases按明确禁止重跑及read-only scope跳过，使用实际retained失败/成功receipts作comparison，不声称做过bug修复。

最终bounded metadata验证 **PASS**：两路actual124/call分类、receipt pair denominator、qualified group inventory、预计调用与keys算术、181 argv中的diff2及新command/options SHA、旧actual18/14个group marks、hash selector不含metrics destinations；newroot仍不存在。环境：`/usr/bin/python3 -B`，stdlib only，`ulimit -Sv 31457280` + `timeout 60s`，workdir为当前step5-preview。精确命令如下（没有导入Frontier或读取raw CSV）：

```bash
ulimit -Sv 31457280; timeout 60s /usr/bin/python3 -B - <<'PY'
import ast,collections,hashlib,json,datetime,re
from pathlib import Path
B=Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04')
R=Path('/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01'); N=Path('/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04'); V=Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify')
j=json.loads((B/'recovery_decision04.json').read_text());assert not N.exists()
for c,d in j['cases'].items():
 rows=[json.loads(l) for l in (R/c/'normal_init02/fit_calls.jsonl').read_text().splitlines()];state=json.loads((R/c/'normal_init02/state01.json').read_text());term=json.loads((R/c/'external_terminal03.json').read_text())
 assert term['actual_exit_code']==d['actual_exit_code']==124 and 'active_fit' not in state
 assert len(rows)==d['current_completed_calls'];assert sum(r['estimator_creations_during_call'] for r in rows)==d['current_creation_calls'];assert sum(r['cluster']=='prefill' for r in rows)==d['current_prefill_calls'];assert sum(r['cluster']=='decode' for r in rows)==d['current_decode_calls']
 cells=json.loads((R/c/'inputs02/decode/moe_kernel_only.csv.receipt.json').read_text())['retained_physical_cells'];assert len({(x[1],x[2]) for x in cells})==d['receipt_unique_input_id_layer_group_pairs']
 summary=json.loads((Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/models01')/c/'decode/KERNEL_ONLY/summary.json').read_text());parts=summary['partitions'];fields=j['production_partition_fields'];groups={tuple(p[k] for k in fields) for p in parts}
 assert len(parts)==d['qualified_operator_partitions'] and len(groups)==d['decode_recursion_partitions'];assert 2*len(parts)+10*len(groups)==d['structural_expected_decode_calls'];assert d['current_prefill_calls']+d['structural_expected_decode_calls']==d['structural_expected_total_calls'];assert d['structural_expected_total_calls']-len(rows)==d['structural_remaining_call_slots'];assert 65+2*len(parts)==d['structural_expected_total_unique_keys']
 argv=json.loads((R/c/'normal_init02/command.json').read_text());new=list(argv)
 for f,v in [('--metrics_config_output_dir',str(N/c/'normal_init02/metrics')),('--metrics_config_cache_dir',str(N/c/'normal_init02/cache'))]:new[new.index(f)+1]=v
 assert len(argv)==181 and [i for i,(a,b) in enumerate(zip(argv,new)) if a!=b]==[118,120]
 assert hashlib.sha256((json.dumps(new,indent=2)+'\n').encode()).hexdigest()==d['proposed_output_only_command_sha256'];assert hashlib.sha256((R/c/'predictor_options02.json').read_bytes()).hexdigest()==d['options_sha256_unchanged']
 assert len(groups)==len([l for l in (Path('/data/ycfeng/tmp/d31_init_recovery_20261101_01')/c/'normal_init02.log').read_text().splitlines() if 'Loading MoE data for decode' in l])
 print(c,'PASS: actual124, calls, denominator, structural inventory, output-only diff2/SHA, prior actual group marks')
tree=ast.parse((V/'frontier/execution_time_predictor/prediction_model_registry.py').read_text());fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_get_hash_relevant_config');attrs={n.attr for n in ast.walk(fn) if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='config'};assert 'output_dir' not in attrs and 'cache_dir' not in attrs
print('PASS: metrics destinations absent from inspected hash selector; JSON valid; no new recovery root created')
print('artifact lines',len((B/'recovery_decision04.md').read_text().splitlines()),len((B/'recovery_decision04.json').read_text().splitlines()))
PY
```

## 4. 最值得关注的 3 点

1. **18/14才是decode训练groups。** 692/328是输入问题数乘两种layer groups；100h/43h和“only viable read-once”结论不成立。
2. **一次current143-seeded recovery合理，7200无保证。** 剩48/20个模型slots接近历史46/17；H32历史仅423s余量，禁止无证据扩大cap或第三try。
3. **先修正current terminal/start provenance并消费cache audit。** 不能复制仍指旧terminal的entry；严格2个output值变化，source/options/input/hash不变；normal后coverage/routing/G-E仍独立。
