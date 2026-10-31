独立 Codex code/spec review · 2026-10-31 · D31 Item 2b

**结论：接受当前代码与修订设计；Standards 0 项、Spec 0 项未解决缺陷。** 原 family-loop fixture 问题已修复并通过两项定向重跑。下述一项测试补强建议不阻断代码审查。最终集成仍需父端完成本候选的 clean fidelity；本报告不把历史 77/77 当成本候选的验证结果。

审查对象：`/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031`，固定比较 `git diff --no-ext-diff --no-color 5f9940a8..359e142a`。基线为 `5f9940a8e9c0c6a7f1df1cc6cd63fd236975f7de`，候选为 `359e142a919d0f785e340ccbd30e97a9bbc0be11`。共 10 个文件：五个 core、四个测试文件及修订设计，247 additions / 18 deletions。提交后的 core/tests 与已审查工作树内容一致；结论基于上述 commit diff。

| 审查轴 | 结论与依据 |
| --- | --- |
| Standards | 无未解决缺陷。复用 canonical resolver 与现有 `ClusterType`，只增加 optional keyword-only 参数并由 owner 转传。未增加 schema、训练去重 signature、cache key 或 registry 机制。大 predictor 仅增加两处参数；设计的 Module boundaries 说明与现有 module-size exception 一致，无需扩大重构。 |
| Spec | 无未解决缺陷。符合本地 `design_2026-10-31_item2b_role_inputs.md`、当前 plan 和 requirements D31.5/7/10：分开输入路径，保留源身份、CV admission、数值与 count domain；没有整步时间表或新价格发布。 |

两轴由本 reviewer 分别检查；当前工具未提供 sub-agent，不声称执行了并行独立 reviewer。以下行号均对应候选。

**调用完整性。** 对 `frontier/` 和 `tests/` 搜索所有 resolver/helper 调用，并沿实际 owner 检查：

| 调用位置 | 核对结果 |
| --- | --- |
| [measurement_input_paths.py:41](/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031/frontier/execution_time_predictor/measurement_input_paths.py:41)，另见 58、137 行 | 三个入口及内部 selected/common/public-extra 路径均转传 role。先选 overrides/alias，再替换 token；空值、DEVICE_EVENT derivation 和 tuple/dictionary 结构保持原样。仅被选中路径含 token 且没有 role 时拒绝。 |
| [shared_prediction_model_manager.py:77](/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031/frontier/execution_time_predictor/shared_prediction_model_manager.py:77)，另见 178、365、386、509、644、723 行 | precheck 使用字典 role key，适用于 `cluster_config.cluster_type=None`；family loop、两个 helper、GDN 和 public dictionary 完整转传各自 owner。 |
| [prediction_family_trainers.py:1484](/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031/frontier/execution_time_predictor/prediction_family_trainers.py:1484)，另见 1525、1577 行 | send_recv、all_reduce、CPU 三处全部传已有 `cluster_type`。这些调用解析整组输入，因此即使只有 MoE 路径含 token，也必须修改。 |
| [sklearn_execution_time_predictor.py:835](/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031/frontier/execution_time_predictor/sklearn_execution_time_predictor.py:835)，另见 858 行 | 初始化和 family helper 都传 `self._cluster_type`；该字段在 467 行赋值，早于 484 行初始化调用。 |
| [step5.py:350](/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031/frontier/execution_time_predictor/step5.py:350) | attention union 传来源循环的 `role`；当前 role 的显式路径与跨来源兼容性检查保持原样。 |
| [moe_curve_coverage.py:45](/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031/tests/integration/step5_pd/moe_curve_coverage.py:45) | tests-only entry 转传已有 role。无需改变正在运行的原 support consumer。 |

**Step MoE 下游归属足够，无需 signature/cache/registry 修改。** 现有 FFN 去重在 `prediction_family_trainers.py:177–185` 对 count-domain 模型纳入 role；`step5.py:545–564` 将 `prediction_cluster_type` 和完整 `native_source` 留在 measurement identity；训练 hash 在 `prediction_family_trainers.py:1771` 附近消费该 identity，registry 在 `prediction_model_registry.py:353–368` 将 native binding 纳入模型键。运行时 [step5_moe_curves.py:22](/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031/frontier/execution_time_predictor/step5_moe_curves.py:22) 先按 role/precision/layer 选择，在 144–159 行按 width 要求唯一 binding，并把完整 binding 传给每个源算子；`sklearn_moe_execution_time_predictor.py:108–130` 保留该 selector。已有 runtime 测试验证 role identity 及同 role 第二来源的 ambiguity rejection。路径绑定补的是读取 CSV 前缺失的一步。

**能力边界正确。** CPU/send_recv/all_reduce 的 legacy signature 仍未含输入路径/role，legacy registry 也没有对应的独立 role 所有权；这些输入在本次使用中必须保持共享。修订设计已明确该限制，未承诺通用独立 role 模型。手工构建不同 Python configs 原本可行，但 CLI builder 无 calibration override 时返回同一 config（`cluster_role_config.py:268–300`）；既有模型身份不能代替读取前的路径选择。两原始来源只在 `profile_generation` 上不同，不据此推断安装代码不同。

**验证证据与限制。** 本 reviewer 只读代码、设计和父端原始脚本/结果；未执行 pytest、fit、support、GPU 或 baseline rerun。

- [pytest01.log](/data/ycfeng/tmp/d31_input_binding_20261031_01/pytest01.log)：102 passed、2 failed，98.48 s。两项均为新 family-loop fixture 缺少现有日志分支要求的 `cc_backend_config`；候选测试 152 行已提供 `SimpleNamespace(get_name=lambda: "analytical")`，未为测试修改 core。[pytest02.log](/data/ycfeng/tmp/d31_input_binding_20261031_01/pytest02.log)：2 passed、48 deselected，1.62 s。合计 104 个不同检查通过，非一次完整运行的 104 passed。
- 新测试覆盖同一 config 的 P/D owner 与相反遍历顺序、实际 family loop、missing-role/override precedence、只有 MoE 含 token 时的 CPU/通信 loader 可达性、GDN 与 attention union。两个旧 mock 的 kwargs 更新与实际调用变化一致。
- [verify_original_rows01.py](/data/ycfeng/tmp/d31_input_binding_20261031_01/verify_original_rows01.py) 和 [original_rows_verification01.json](/data/ycfeng/tmp/d31_input_binding_20261031_01/original_rows_verification01.json)：每个 role 各选一条原始行，frame equality 与原 native receipt 保持；union 继续报 `Step selected scope mixes installed source receipts`。这证明选择及身份保留，不代表完整训练、support 或数值发布通过。
- 不含 token 的路径走原有分支，默认不变有静态代码与既有 focused regression 支持。父端正在对 `359e142a` 跑 fresh full matrix；最终数值与 cache inventory equality 尚待其结果。

**非阻塞的最小测试建议。** `test_shared_config_resolves_each_role_at_manager_and_predictor` 先把 manager 已展开的 public dictionary 传给 `_initialize_file_paths`，随后 `_get_input_files` 又独立解析配置；因此单独漏掉初始化处的 role 转发，当前新增断言仍可能全部通过。可在现有 P/D 参数化用例追加一次 `_initialize_file_paths({"moe_kernel_only_input_file": "{CLUSTER_TYPE}/explicit.csv"})`，直接断言 `_moe_input_file_kernel_only == f"{role}/explicit.csv"`。这保护实际存储字段及 raw override 路径，不需拟合、构造新 harness 或扩大测试矩阵；当前实现本身正确。

复查任务自检：设计与调用范围、committed diff、父端证据均已完成检查；未发现本审查的主线偏移。交付此报告后，由父端收取既有 fidelity 结果并按原计划集成；source/L2 admission、实际 position schedule、routing 和 G/E 继续保留各自验收条件。
