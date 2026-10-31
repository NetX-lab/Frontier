独立 Codex design review · 2026-10-31 · D31 Item 2b

**决定：修订设计后再实施。** `{CLUSTER_TYPE}` 放在现有 resolver 是合适的最小 interface；完整传递需要 **五个 core 文件**。D31 的 Step MoE `operator_curves` 不需要改训练 signature、cache 或 registry。此次审查不支持把它扩展成所有 legacy 模型均能按 role 使用不同来源的承诺。

审查范围：`task_memory/task_2026-10-15_step5_preview_h800/design_2026-10-31_item2b_role_inputs.md`、`requirements.md` 的 D31/后续决定、`plan.md` 当前主线、最新 progress，以及指定复现文件。以下代码位置相对于 `/data/ycfeng/Frontier/.worktrees/step5-preview`，为审查时行号。

1. **[P1] 四文件清单漏掉实际 trainer 调用，必须补齐。** 设计第23–25、37行需加入 `frontier/execution_time_predictor/prediction_family_trainers.py`。其 `_train_pipeline_parallel_models_for_cluster:1484`、`_train_tensor_parallel_models_for_cluster:1523`、`_train_cpu_overhead_models_for_cluster:1573` 都调用 `_get_input_files_for_config`，且三个调用者都已持有 `cluster_type`。该 helper 解析整组路径，所以即使 token 只用于 MoE，未传 role 的 CPU/通信调用也会触发拟议的 missing-role error。CPU 路径在 `skip_cpu_overhead_modeling=False` 时可达；通信训练在 VIDUR/无 backend 的对应配置下可达，send_recv 还需 PP>1。补 keyword 传递即可，不需要改 trainer 的训练行为。

2. **[P2，范围约束] 通用 CPU/send_recv/all_reduce role 输入不能只补 signature。** 同文件 `:1486/:1528/:1575` 的去重 signature 均不含输入路径或 role。同 topology/family、不同 role 文件会被视为已训练。即使增加路径/role，`prediction_model_registry.py:341–368` 对无 layer/native identity 的 legacy 模型仍按 family 内的模型名及 precision 存储；第二个模型会覆盖第一个，`:518–557` 的 cluster view 也没有该类模型的 role 归属选择。因此，**signature-only correction 不完整**。D31 当前需要分开的是 MoE 原始来源；保持 CPU/通信输入共享，不修改这些 signature/registry。若以后承诺任意 CPU/通信 role 文件，需同时设计训练去重、注册和取模型的归属，或明确拒绝不支持的用法；本次不扩展该能力。路径字符串能展开，不等于对应模型已支持独立来源。

最小完整调用清单如下。目录前缀均为 `frontier/execution_time_predictor/`，除另注明外。

| 文件 / 调用点 | 必须传递的值及处理 |
| --- | --- |
| `measurement_input_paths.py:41/53/129` | 三个现有函数加 optional keyword-only `cluster_type`；`:108/:114/:140/:156` 内部调用全部转传。先完成现有 precedence 选择，再展开 token；选中路径含 token 且 role 缺失才报错。 |
| `shared_prediction_model_manager.py:77 → :178/:182` | two-stream 预检查传 `_cluster_configs` 的字典 key。不要只读 `cluster_config.cluster_type`：monolithic 配置可为 `None`，实际 owner key 已是 `MONOLITHIC`。 |
| 同文件 `:501 → :362/:365` | 每个训练 family 传当前循环的 `cluster_type`。 |
| 同文件 `:381/:390` | `_get_input_files_for_config` 接收并转传 role，保留原 tuple 顺序。 |
| `prediction_family_trainers.py:1484/:1523/:1573` | send_recv、all_reduce、CPU 三处传各自已有的 `cluster_type`。这是第五个 core 文件。 |
| `shared_prediction_model_manager.py:704/:713` | public file dictionary 传方法参数 role；`frontier/simulator.py:177` 已传正确 role，无需修改。 |
| 同文件 `:635` | GDN 路径传 `_load_gdn_predictor_for_cluster` 已有的 role；保留其原有 network-placeholder 行为。 |
| `sklearn_execution_time_predictor.py:835/:857` | 初始化和现有 family-path helper 传 `self._cluster_type`，其在 `:467` 已初始化。后者当前主要由测试直接调用；无需增加逻辑或新入口。 |
| `step5.py:350` | attention union 为另一来源展开时传循环中的 `role`，不能传发起此次读取的外层 `cluster_type`。当前角色的显式路径维持原样。 |
| `tests/integration/step5_pd/moe_curve_coverage.py:45` | 传已有 `role`；不得替换正在运行的原 support process 的冻结入口。 |

既有机制及必要性：

- **确有手工 Python 配置能力，但不能代替本次 CLI 集成。** shared manager 接受分别构建的 P/D `ClusterConfig`；`test_step5_attention_input_union.py:35–64` 已这样使用。CLI 的 role builder `cluster_role_config.py:268–300` 只提供 calibration overrides，没有 role input fields；无 override 时返回同一 predictor config。`simulator.py:155–177` 先构建/训练 manager，再把 paths 交给 predictors，后者的 standalone overrides 无法提前分离 manager 的数据。未发现现有 CLI 机制能保持这些原始来源并完成同一任务。
- **Step MoE 已有完整的后续 role/source 归属。** `prediction_family_trainers.py:177–185` 对 count-domain FFN signature 加 role；`step5.py:545/:558–563` 保留 `prediction_cluster_type` 和完整 `native_source`；trainer `:1768–1783` 将该 identity 纳入现有 cache hash；registry `:353–368` 保留 native binding；`step5_moe_curves.py:22–40` 按 role 选择候选。已读的两条原始行均为 `operator_curves`。这些机制足以处理本例的 P/D 分离，不需要另一套 key 或 registry，但它们不能在读入 CSV 前选文件。
- **attention union 是已有的兼容输入合并机制，不能套用来绕过 MoE source 检查。** `step5.py:419–433` 仍要求各来源 identity 兼容。增加 token 不能使不兼容的 attention 来源自动可合并。配置构建阶段再做一套替换，也会绕开当前 canonical precedence，不能统一覆盖 monolithic 和显式 per-field overrides；不推荐。

实现后的有意义验证应限定为：

1. 扩展 `tests/unit/test_measurement_path_precedence.py`：同一个 config 对 P/D 展开为不同路径；覆盖所有现有 runtime role 字符串、无 token 的旧调用、选中 token 缺 role、canonical override/alias、空值、DEVICE_EVENT derivation 和 PP/kernel-gap 路径。其 `:40–43` 使用 `object.__new__` 的 predictor fixture 需显式初始化 `_cluster_type`，不要为这个测试不完整状态增加 production fallback。
2. 验证真实 owner 链，不能只测 resolver：two-stream 预检查、manager family/public paths、predictor 初始化、上述三类 trainer 的再次解析。使用不同 P/D 路径、同一 config、相反遍历顺序；以 loader/training stubs 截获消费路径，禁止真实 fit。三类 trainer 的关键回归是 **只有 MoE 路径含 token、CPU/通信路径仍共享**，证明完整转传不会阻断它们。
3. 对 `test_step5_attention_input_union.py` 的既有来源测试补 token 输入，验证另一角色的路径；GDN 验证传入 `from_directory(dataset_path=...)` 的值即可。复用 Step MoE selection/ambiguity 检查，断言两个相同 geometry、不同 role/source 的模型各归其主；不改变 source/domain 拒绝规则。
4. 复用保留的两条原始行检查独立通过、合并仍拒绝，不重读大型来源或重复原始 fit/support。代码修改后按已定计划做一次 clean 77-case default fidelity/cache comparison；此项是未来实现验收，本次没有执行，也不把旧结果当新改动已通过。

证据及限制：`binding_result01.json` 记录两条源行 CV 为1.7556445%和3.0354728%，各返回一行，union 被拒绝。此处独立的只读 Python3.10.6 AST 检查确认当前 `step5_operator_training_rows` 与 `combined_error.txt` 所指 `step5-d31-curves-16d83e7` checkout 完全一致；JSON 比较确认两份 `native_source` **仅 `profile_generation` 不同**，不能据错误文字推断安装代码不同。gzip CSV 只读检查确认两条行均为 width4、layers3–87、KERNEL_ONLY/operator_curves。该检查首次碰到标准库 CSV 的131072字符字段上限，设置读取器 field-size limit 后完成；未改来源。完整模型初始化、拟议实现和 fidelity 均未执行，以上判断不代表完整 workload coverage 已通过。

主线自检：只读调查与这份报告均推进当前设计审查，D1–D7 无偏离；设计漏列调用层需先修订。下一步由 parent 更新五文件清单及明确的 D31 scope，再作实施决定。原 H20064 support 和 Erdos 结果审查继续独立推进；numerical/source/L2 admission、actual position-priced schedule coverage、routing review 和新 G/E 仍不由此变更关闭。未修改仓库，未执行 git、fit、support、GPU 或新 source campaign。
