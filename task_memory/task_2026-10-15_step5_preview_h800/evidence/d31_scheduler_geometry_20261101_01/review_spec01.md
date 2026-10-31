Spec verdict: PASS — 0 actionable findings. 本结论仅覆盖 frozen uncommitted diff；不替代执行验证。

Base: `40c7d6a5e454066cccc2e9d42a6b146276529241`；commits since base: none。三个指定文件的当前 diff 与 `evidence/d31_scheduler_geometry_20261101_01/review_diff01.patch` 完全一致，snapshot SHA 均匹配 `commands01.json`。以下位置相对 `/data/ycfeng/Frontier/.worktrees/step5-preview`；design 指 `task_memory/task_2026-10-15_step5_preview_h800/design_2026-11-01_item2b_scheduler_geometry.md`。

(a) Missing/partial requirements: NONE。Design:23 要求 “build request-owner Batch and DummyForwardBatch sources and call `materialize_layer_workload()` before prediction, with both DP2 and DP4”。`tests/unit/test_step5_moe_curves_runtime.py:100` / `:156` 覆盖两种 DP、两种 role；`:179` 使用真实 sources，`:188`–`:195` 经过 `bind_forward_start` → `prepare_ep_wave_inputs` → materializer；`:196`–`:203` 检查 physical/live/padding、intervals 与 assignment conservation；`:220` / `:222` 调用两个实际 predictor 接口并核对 per-operator results；`:305` 覆盖 all-dummy 与 empty EP rank。

(b) Unrequested behavior/scope creep: NONE。Design:29：“Core write scope: `frontier/scheduler/utils/layer_workload.py`.” Production diff 仅替换 import 与 validator call（`:11` / `:61`），没有新 coverage selector、feature、schema、cache identity 或 pricing formula；D31.9 的 E2E `balanced` 默认及 D31.10 的逐算子定价未改变。

(c) Implemented requirements that look wrong: NONE。Design:17：“The physical-point and dummy paths keep their DP2 restriction there.” `frontier/execution_time_predictor/step5_moe_curves.py:43` / `:68` 保留真实 role/family scope validation；`tests/unit/test_moe_position_routing.py:127` 新增 dummy constructor DP4 拒绝并保留 DP2 source/cache 检查。`frontier/moe_routing_policy.py:194` / `:210` 的 geometry/physical_point 限制及 `:99` 的 request-owner、forward descriptor、width 检查仍在；materializer 继续要求完整 explicit sources。

Remediation: 无需代码修改。Commit 前由主线完成已安排的 green regressions 和 clean 77-case fidelity（requirements.md:190：“existing regression checks”；design:23：“unchanged default numeric results must remain identical”）。本 reviewer 未运行测试、fits 或 initializers。Source fields 仅为 CPU observations；对应 plan.md:471–472 的 “constructed inputs, not GPU measurements or canonical coverage”，不能用于 profiling admission、routing switch 或 G/E acceptance。
