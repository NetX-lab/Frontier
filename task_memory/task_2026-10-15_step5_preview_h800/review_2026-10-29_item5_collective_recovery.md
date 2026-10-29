# D31 Item 5 collective recovery design review

## Modification History

| Date | Change |
| --- | --- |
| 2026-10-29 | Archive Banach's Proceed review and concrete launch-scope acceptance. |

**Verdict: Proceed.** 接受 recovery 的限定设计；未发现必须重新设计或重新做 native qualification 的 blocker。以下三项是实现时必须保留的既有职责，属于设计中 “preserve / verify” 的具体验收解释。此 verdict 仅接受 launcher scope，不证明尚未构造的新 stage 已通过验证，也不接纳任何价格。

审查日期：2026-10-29。Reviewer：Codex。源码 HEAD：`6aa944cbef7fa9ad19c10cb34b9b1772814f311e`。目标为 [design_2026-10-29_item5_collective.md:162](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/design_2026-10-29_item5_collective.md:162) 的最后 Recovery 节（读取时至206行），同时核对其前面的实验、证据和 admission 约束。

**D31.4 与 fallback 判断。** D31.4 只允许为已测 E2E 误差所需的解释重新打开 native qualification；这次已明确的测量对象是 collective API/buffer 和 burst length，不需要额外运行两个 native MoE layers。[requirements.md:153](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/requirements.md:153) 支持缩小 launcher 范围。

失败原因有具体调用链：旧 [worker.py:257](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_comm/worker.py:257) 在 collective 成功后无条件调用 `native_probe`；[step5_dispatch_probe.py:54](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/step5_dispatch_probe.py:54) 在 `position_cyclic` 下要求 manifest、input file 和 IDs，并拒绝 legacy token vector。已保存的 [probe_parser_repro.json](/data/ycfeng/tmp/d31_item5_collective_20261029/probe_parser_repro.json) 记录 parser exit=2 和相同错误。复现文件自身标 `FAIL`，因为它原来期待 exit=0；这不影响它作为失败原因证据。原作业在2026-10-29 11:46:54 UTC Failed、四节点 collective rc=0 / probe rc=1 的状态见 [progress.md:237](/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/progress.md:237)。Pi 原始错误的一致性采用用户确认，本审查未重新获取平台日志。

新 launcher 在执行前明确只计划 collective，保留旧失败 stage，不尝试失败后改路由、造 positions 或替换 backend；真实 collective 错误仍传播。因此不构成隐藏 fallback。`native_probe` 中供现有 topology/source 检查使用的元数据可以保留，不意味着执行 probe，也不需要改共享 schema（[worker.py:21](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_comm/worker.py:21)、[worker.py:107](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_comm/worker.py:107)）。

**新 launcher 必须保留的三项职责。**

1. **Identity：保留 installed-image source 检查。** `worker.verify_sources` 只校验准备好的 repo、benchmark 与 model config；`runtime_manifest` 记录版本、设备和环境，不能替代 installed vLLM source 检查。旧四份 benchmark config 均没有 `profile_manifest`；CLI 的完整 native binding、全 rank startup policy 和 `native_identity.json` 均是 manifest 条件路径，不能因调用 standalone CLI 就假定这些证据自动存在（[vllm_collective_benchmark.py:767](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/vllm_collective_benchmark.py:767)、[同文件:838](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/vllm_collective_benchmark.py:838)）。直接保留旧 sequence 的 `inspect_image.py` / 四节点 `image_source_node_*.json`，连同 pinned image、实际 source/config、node/GPU/runtime、routing/NCCL 环境证据即可；无需补 manifest 或恢复 layer probe。生成机制见 [prepare_sequence.py:51](/data/ycfeng/tmp/d31_item5_collective_20261029/prepare_sequence.py:51)。这些观察失败时保留 `UNVERIFIED` 并通知；健康测量继续，受影响证据不得被当作 identity PASS。

2. **Termination 与输出：保留 `worker.main` 和 sequence 的外层行为。** `prepare_output` 本身不检查个人 cloud 路径；该限制在 [worker.py:311](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_comm/worker.py:311)。新 launcher 应保留路径及 run_id 校验、每 invocation 独立的 `runtime` coordination、exclusive output、逐节点 `worker.log`、原始平台日志 FD 和 worker-local cache。若一个 Python 进程连续运行四次，平台 FD 应在首次重定向前保留，并供 `worker.PLATFORM_LOG_FD` 使用，避免后续 advisory 只写进上一 invocation 的日志。H200 driver 选择在导入 GPU runtime 前完成，复用 [run_on_worker.sh:5](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_comm/run_on_worker.sh:5) 的既有逻辑；无需改共享 wrapper。

   [worker.run_phase:220](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_comm/worker.py:220) 会传播本节点及任一 peer 的非零退出，但 `subprocess.run(command)` 没有 timeout；传入 deadline 只约束等待 lifecycle records。保留旧 [prepare_sequence.py:78](/data/ycfeng/tmp/d31_item5_collective_20261029/prepare_sequence.py:78) 的外层 `timeout 1800`，以及 sequence 首个真实执行失败即退出的行为。不要把 `run_phase` 或整个 CLI 放进 advisory 捕获。沿用原 [submit_sequence.py:20](/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective01/submit_sequence.py:20) 的单次提交与 `workers.poll()` 生命周期；由 Pi 收 exact-job terminal/container 证据。完成时应有四 invocation × 四节点共16份 collective exit 记录；缺失不能推断为 rc=0。

3. **Evidence：保留 collective 产物，不生成 native-layer qualification verdict。** 逐 invocation 保存 prepared job、per-node source/runtime/log/exit、collector `plan.json`、原始 `measurements.jsonl`、`kernels.jsonl` 和已有汇总。继续保存已有 transport diagnostics，作为 advisory；不新建 qualification campaign。CLI 在 [vllm_collective_benchmark.py:807](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/vllm_collective_benchmark.py:807) 写完 timed rows 后才运行 kernel pass；[同文件:632](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/vllm_collective_benchmark.py:632) 保留 per-rank timing/queue、buffer receipt 和实际 execution policy；[同文件:684](/data/ycfeng/Frontier/.worktrees/step5-preview/frontier/profiling/collectives/vllm_collective_benchmark.py:684) 保留独立 kernel timeline 及其错误。不得把外层 advisory 的承诺解释为可以吞掉 CLI 的非零返回。

   旧 [validate_result.py:86](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_comm/validate_result.py:86) 强制读取 native dispatch report；旧 [worker.py:273](/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_comm/worker.py:273) 的最终 verdict 也包含 qualification 字段。新 launcher 不应照搬它们或伪造 probe PASS。仅报告 collective execution 和各证据的实际状态；价格 admission 由后续分析独立判断。

核对旧准备文件得到的**新 stage 预期值**如下；这里不是新运行观测。measurement rows 是每 invocation 的汇总记录数，不乘四节点；每行已有 per-rank repeats。

| Invocation | calls_per_repeat | cases / kernel rows | measurement rows（3 passes） | node exits |
| --- | ---: | ---: | ---: | ---: |
| control5 | 5 | 10 | 30 | 4 |
| before5 | 5 | 12 | 36 | 4 |
| single1 | 1 | 12 | 36 | 4 |
| after5 | 5 | 12 | 36 | 4 |

旧配置来源：[d31_item5_collective01/control5/job.json](/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/task_memory/step5_comm/d31_item5_collective01/control5/job.json) 及同目录 `before5`、`single1`、`after5` 的 `job.json` / 所引用 benchmark。总计138 measurement rows、46 kernel rows、16 node exits。保留原 grid、每 pass 30 repeats、同一新32-H200 allocation 和独立 control 标签；旧 control 不进入新 5→1→5 比较。

**最低范围下一步。** 按已选 task-local launcher 方案构造新 stage；不改 parser、routing、共享 worker/schema 或任何价格。复用已完成 parser reproduction，验证四个实际 `--list-cases`、顺序及上述行数。已有 recording-subprocess 验证应覆盖：只调用 collective、任一节点 collective 非零会阻止下一 invocation、advisory 故障被记录且不阻止健康测量；核对外层 timeout 和输出隔离，再做计划中的 dry-run。这里不要求新增通用 harness 或重复已完成 native attribution。Pi 的原 job RCA/归档依赖保持不变。

**验证限制与范围自检。** 本审查只读取本地源码、现有配置和已保留复现/进度记录；未执行 launcher、GPU、CUDA、平台操作或 dry-run，没有验证新的 runtime identity、退出时限或 row CV。所有新运行验证仍待实现后完成。D31.5 的 within-run CV≤5%、queue/scope/identity 判定和 D31.10 禁止 whole-step lookup 定价保持原样；没有重开 Item4/剩余Item2b。按 `check-progress` 对本次审查窗口自检，未发现 D1–D7 范围偏离；采用最终 Recovery 节作为当前设计，较早的“unchanged worker wrapper”描述已被它替代。唯一写入是本报告。
