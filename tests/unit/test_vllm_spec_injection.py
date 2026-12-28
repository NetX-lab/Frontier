"""Isolation tests for per-run VllmSimulatorSpec and path injection (Ticket 05).

Every simulator-wired consumer reads its injected ``VllmSimulatorSpec`` rather than
ambient ``frontier.config.global_vars`` version state, so sequential A -> B -> A
runs and cross-config construction in a single process do not leak versions or
profiling paths.

Remaining process-wide singletons intentionally outside Ticket 05 scope:
- ``DECODE_CUDA_GRAPH_MODE``
- ``KV_CONNECTOR``
- ``IS_MOE``
- ``QUANTIZATION_MANAGER``
- ``SYS_ARCH``
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.attention.memory import AttentionKVTransferComponent, AttentionKVTransferPayload
from frontier.cc_backend.base_cc_backend import BaseCCBackend
from frontier.cc_backend.cc_backend_config import AnalyticalCCBackendConfig
from frontier.cc_backend.cc_backend_factory import CCBackendFactory
from frontier.config import global_vars
from frontier.config.config import SimulationConfig
from frontier.config.graph_policy import engine_capture_sizes
from frontier.config.kv_cache_transfer_config import MeasuredKVCacheTransferConfig
from frontier.config.metrics_config import MetricsConfig
from frontier.config.replica_config import ReplicaConfig
from frontier.config.replica_scheduler_config import VllmV1SchedulerConfig
from frontier.config.request_generator_config import (
    FixedRequestLengthGeneratorConfig,
    SyntheticRequestGeneratorConfig,
)
from frontier.config.cluster_config import ClusterConfig
from frontier.config.cluster_scheduler_config import VllmLoadBalancingClusterSchedulerConfig
from frontier.config.execution_time_predictor_config import (
    RandomForrestExecutionTimePredictorConfig,
)
from frontier.config.utils import dataclass_to_dict
from frontier.config.vllm_versions import get_vllm_simulator_spec
from frontier.entities.batch import Batch
from frontier.entities.request import Request
from frontier.events.kv_cache_transfer_start_event import KVCacheTransferStartEvent
from frontier.execution_time_predictor.dsv4_measurement import validate_dsv4_host_time
from frontier.execution_time_predictor.measurement_input_paths import (
    resolve_common_input_path,
    resolve_measurement_input_paths,
    resolve_training_file_paths,
    substitute_input_path,
)
from frontier.execution_time_predictor.required_compute_inputs import (
    MissingComputeInputsError,
    required_compute_inputs,
    validate_manager_compute_inputs,
    validate_predictor_compute_inputs,
)
from frontier.kv_cache_transfer.measured_kv_cache_transfer_predictor import (
    MeasuredKVCacheTransferPredictor,
)
from frontier.scheduler.utils.forward_start_agreement import bind_forward_start
from frontier.simulator import Simulator
from frontier.types import CCBackendType, ClusterType, MeasurementType


@pytest.fixture(autouse=True)
def _reset_globals_between_tests():
    global_vars.reset_global_vars()
    yield
    global_vars.reset_global_vars()


def _make_moe_dp_dummy_config(vllm_version: str, tmp_path) -> SimulationConfig:
    cache_dir = str(tmp_path / f"cache_{vllm_version}")
    return SimulationConfig(
        vllm_version=vllm_version,
        simulation_mode="offline",
        sys_arch="co-location",
        enable_parallel_clusters=False,
        cluster_config=ClusterConfig(
            replica_config=ReplicaConfig(
                model_name="Qwen3-30B-A3B-tiny",
                attn_dp=2,
                moe_expert_parallel_size=2,
                num_pipeline_stages=1,
            ),
            cluster_scheduler_config=VllmLoadBalancingClusterSchedulerConfig(),
            replica_scheduler_config=VllmV1SchedulerConfig(),
            cc_backend_config=AnalyticalCCBackendConfig(cache_dir=cache_dir),
            execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(
                enable_dummy_mode=True,
            ),
        ),
        request_generator_config=SyntheticRequestGeneratorConfig(
            num_requests=2,
            length_generator_config=FixedRequestLengthGeneratorConfig(
                prefill_tokens=8,
                decode_tokens=4,
            ),
        ),
        metrics_config=MetricsConfig(
            write_metrics=False,
            store_plots=False,
            enable_chrome_trace=False,
            output_dir=str(tmp_path / f"metrics_{vllm_version}"),
            cache_dir=cache_dir,
        ),
    )


def test_simulation_config_to_dict_and_spec_propagation():
    default_cfg = SimulationConfig()
    direct_dict = default_cfg.to_dict()
    cls_dict = dataclass_to_dict(default_cfg)
    assert len(direct_dict) == 38
    assert len(cls_dict) == 38
    assert set(direct_dict.keys()) == set(cls_dict.keys())
    assert "_vllm_spec" not in direct_dict

    cfg = SimulationConfig(vllm_version="v0.28.0")
    for obj in (
        cfg,
        cfg.cluster_config,
        cfg.cluster_config.replica_config,
        cfg.cluster_config.cc_backend_config,
        cfg.cluster_config.execution_time_predictor_config,
        cfg.cluster_config.replica_scheduler_config,
        cfg.cluster_config.cluster_scheduler_config,
        cfg.kv_cache_transfer_config,
    ):
        assert getattr(obj, "_vllm_spec").label == "v0.28.0"

    pdd_cfg = SimulationConfig(
        vllm_version="v0.28.0",
        sys_arch="pd-disaggregation",
        enable_parallel_clusters=False,
        cluster_config=ClusterConfig(
            prefill_cluster_num_replicas=1,
            decode_cluster_num_replicas=1,
        ),
    )
    clusters = pdd_cfg.get_clusters()
    assert set(clusters) == {ClusterType.PREFILL, ClusterType.DECODE}
    for cluster in clusters.values():
        assert getattr(cluster, "_vllm_spec").label == "v0.28.0"
        assert getattr(cluster.cc_backend_config, "_vllm_spec").label == "v0.28.0"
        assert getattr(cluster.execution_time_predictor_config, "_vllm_spec").label == "v0.28.0"
        assert getattr(cluster.replica_scheduler_config, "_vllm_spec").label == "v0.28.0"


def test_cc_backend_config_and_base_cc_backend_ignore_global_leak():
    cfg_old = SimulationConfig(vllm_version="v0.10.2")
    cfg_step5 = SimulationConfig(vllm_version="step-5-preview")
    # Mutate globals to v0.28.0 after both configs exist.
    SimulationConfig(vllm_version="v0.28.0")
    assert global_vars.get_vllm_version() == "v0.28.0"

    old_cc_cfg = cfg_old.cluster_config.cc_backend_config
    step5_cc_cfg = cfg_step5.cluster_config.cc_backend_config

    assert old_cc_cfg.collective_scaling_factor(ClusterType.DECODE, "DP", "allgather") == pytest.approx(1.0)
    assert step5_cc_cfg.collective_scaling_factor(ClusterType.DECODE, "DP", "allgather") == pytest.approx(1.05)

    backend_old = CCBackendFactory.create(
        old_cc_cfg.get_type(),
        old_cc_cfg,
        ClusterType.DECODE,
        "h100",
        "h100_pairwise_nvlink",
        8,
    )
    backend_step5 = CCBackendFactory.create(
        step5_cc_cfg.get_type(),
        step5_cc_cfg,
        ClusterType.DECODE,
        "h100",
        "h100_pairwise_nvlink",
        8,
    )

    assert "v0.10.2" in backend_old._resolve_path("{profiling_data_dir}/{NETWORK_DEVICE}.csv")
    assert "step-5-preview" in backend_step5._resolve_path("{profiling_data_dir}/{NETWORK_DEVICE}.csv")
    assert backend_old._scaled("allgather", "DP", 10.0) == pytest.approx(10.0)
    assert backend_step5._scaled("allgather", "DP", 10.0) == pytest.approx(10.5)

    # Uninjected standalone backend falls back to global_vars.
    global_vars.set_vllm_version("step-5-preview")
    standalone_cfg = AnalyticalCCBackendConfig()
    assert standalone_cfg.collective_scaling_factor(ClusterType.DECODE, "DP", "allgather") == pytest.approx(1.05)


def test_graph_policy_and_replica_scheduler_ignore_global_leak(tmp_path):
    cfg_a = _make_moe_dp_dummy_config("v0.10.2", tmp_path)
    cfg_b = _make_moe_dp_dummy_config("v0.28.0", tmp_path)
    assert global_vars.get_vllm_version() == "v0.28.0"

    sizes_a = engine_capture_sizes(
        cfg_a.cluster_config.replica_config,
        cfg_a.cluster_config.replica_scheduler_config,
        0,
    )
    sizes_b = engine_capture_sizes(
        cfg_b.cluster_config.replica_config,
        cfg_b.cluster_config.replica_scheduler_config,
        0,
    )
    assert sizes_a is None
    assert len(sizes_b) > 0 and list(sizes_b[:4]) == [1, 2, 4, 8]

    sim_a = Simulator(cfg_a)
    cs_a = sim_a.scheduler.get_cluster_scheduler(ClusterType.MONOLITHIC)
    rs_a = cs_a.get_replica_scheduler(cs_a._serving_replica_id, 0)
    assert rs_a._cudagraph_capture_sizes is None


def test_measurement_input_paths_and_kv_predictor_ignore_global_leak(monkeypatch):
    cfg_a = SimulationConfig(vllm_version="v0.10.2")
    SimulationConfig(vllm_version="v0.28.0")
    assert global_vars.get_vllm_version() == "v0.28.0"

    spec_a = cfg_a._get_vllm_spec()
    pred_cfg_a = cfg_a.cluster_config.execution_time_predictor_config
    replica_a = cfg_a.cluster_config.replica_config

    direct_path = substitute_input_path(
        "data/profiling/vllm/{VLLM_VERSION}/compute/{DEVICE}/{MODEL}/linear_op.csv",
        device="h100",
        model="demo",
        vllm_spec=spec_a,
    )
    assert "v0.10.2" in direct_path and "v0.28.0" not in direct_path

    common_path = resolve_common_input_path(
        pred_cfg_a,
        "all_reduce",
        device=replica_a.device,
        model=replica_a.model_config.get_name(),
        network_device=replica_a.network_device,
    )
    assert "v0.10.2" in common_path and "v0.28.0" not in common_path

    paths_a = resolve_measurement_input_paths(
        pred_cfg_a,
        MeasurementType.CUDA_EVENT,
        device=replica_a.device,
        model=replica_a.model_config.get_name(),
        network_device=replica_a.network_device,
    )
    assert "v0.10.2" in paths_a.compute and "v0.28.0" not in paths_a.compute
    assert "v0.10.2" in paths_a.attention and "v0.28.0" not in paths_a.attention

    all_paths_a = resolve_training_file_paths(
        pred_cfg_a,
        device=replica_a.device,
        model=replica_a.model_config.get_name(),
        network_device=replica_a.network_device,
    )
    assert "v0.10.2" in all_paths_a["compute_input_file"]

    kv_cfg_a = MeasuredKVCacheTransferConfig()
    kv_cfg_a._vllm_spec = spec_a
    kv_predictor = MeasuredKVCacheTransferPredictor(kv_cfg_a, vllm_spec=spec_a)
    seen_paths: list[str] = []

    def _fake_from_file(cls, path: str):
        seen_paths.append(str(path))
        return SimpleNamespace()

    monkeypatch.setattr(
        "frontier.kv_cache_transfer.nixl_read_cost.NixlReadCost.from_file",
        classmethod(_fake_from_file),
    )
    kv_predictor._get_table(replica_a)
    assert len(seen_paths) == 1
    assert "v0.10.2" in seen_paths[0] and "v0.28.0" not in seen_paths[0]

    # Validate conflicting explicit arguments fail fast.
    with pytest.raises(ValueError, match="Conflicting"):
        substitute_input_path("x/{VLLM_VERSION}", device="h100", model="m", vllm_version="v0.28.0", vllm_spec=spec_a)

    # Verify validate_dsv4_host_time honors injected vllm_spec.
    dsv4_replica = ReplicaConfig(model_name="deepseek-ai/DeepSeek-V4-Flash")
    seen_families: list[str] = []
    monkeypatch.setattr(
        "frontier.execution_time_predictor.dsv4_measurement.resolve_measurement_input_paths",
        lambda config, family, **kw: seen_families.append(kw["vllm_spec"].label) or SimpleNamespace(cpu_overhead=""),
    )
    validate_dsv4_host_time(pred_cfg_a, dsv4_replica, vllm_spec=spec_a)
    assert seen_families == ["v0.10.2", "v0.10.2"]


def test_required_compute_inputs_and_manager_ignore_global_leak(tmp_path):
    cfg_a = SimulationConfig(
        vllm_version="v0.10.2",
        cluster_config=ClusterConfig(
            execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(
                enable_dummy_mode=False,
                linear_op_input_file=str(tmp_path / "{VLLM_VERSION}" / "missing_linear.csv"),
                atten_input_file=str(tmp_path / "{VLLM_VERSION}" / "missing_atten.csv"),
            ),
        ),
    )
    SimulationConfig(vllm_version="v0.28.0")
    assert global_vars.get_vllm_version() == "v0.28.0"

    pred_cfg_a = cfg_a.cluster_config.execution_time_predictor_config
    replica_a = cfg_a.cluster_config.replica_config
    entries = required_compute_inputs(
        ClusterType.MONOLITHIC,
        replica_a,
        pred_cfg_a,
        (MeasurementType.CUDA_EVENT,),
        (MeasurementType.CUDA_EVENT,),
    )
    assert entries
    assert all("v0.10.2" in e.path and "v0.28.0" not in e.path for e in entries)
    assert all("--vllm_version v0.10.2" in e.profiler_command() for e in entries)

    fake_manager = SimpleNamespace(
        _vllm_spec=cfg_a._get_vllm_spec(),
        _cluster_configs={ClusterType.MONOLITHIC: cfg_a.cluster_config},
        get_training_measurement_types_for_cluster=lambda role, replica: (
            (MeasurementType.CUDA_EVENT,),
            (MeasurementType.CUDA_EVENT,),
        ),
    )
    with pytest.raises(MissingComputeInputsError) as exc_info:
        validate_manager_compute_inputs(fake_manager)
    msg = str(exc_info.value)
    assert "for vLLM v0.10.2:" in msg
    assert "--vllm_version v0.10.2" in msg
    assert "v0.28.0" not in msg

    with pytest.raises(MissingComputeInputsError) as pred_exc:
        validate_predictor_compute_inputs(
            ClusterType.MONOLITHIC,
            replica_a,
            pred_cfg_a,
            MeasurementType.CUDA_EVENT,
            True,
            False,
            vllm_spec=cfg_a._get_vllm_spec(),
        )
    assert "for vLLM v0.10.2:" in str(pred_exc.value)
    assert "v0.28.0" not in str(pred_exc.value)


def test_vllm_dp_load_balancer_cluster_scheduler_and_busy_loop_ignore_global_leak(tmp_path):
    cfg_a = _make_moe_dp_dummy_config("v0.10.2", tmp_path)
    cfg_step5 = _make_moe_dp_dummy_config("step-5-preview", tmp_path)
    assert global_vars.get_vllm_version() == "step-5-preview"

    # Build A while global_vars points to step-5-preview.
    sim_a = Simulator(cfg_a)
    cs_a = sim_a.scheduler.get_cluster_scheduler(ClusterType.MONOLITHIC)
    rs_a = cs_a.get_replica_scheduler(cs_a._serving_replica_id, 0)
    assert cs_a._load_balancer.placement_variant == "weighted_waiting"
    assert (rs_a._dp_sync_interval, rs_a._dp_sync_first_step) == (32, False)

    # Now mutate global_vars back to v0.10.2 and build step-5-preview.
    global_vars.set_vllm_version("v0.10.2")
    sim_step5 = Simulator(cfg_step5)
    cs_step5 = sim_step5.scheduler.get_cluster_scheduler(ClusterType.MONOLITHIC)
    rs_step5 = cs_step5.get_replica_scheduler(cs_step5._serving_replica_id, 0)
    assert cs_step5._load_balancer.placement_variant == "inflight_floor"
    assert (rs_step5._dp_sync_interval, rs_step5._dp_sync_first_step) == (16, True)


def _run_fake_nixl_transfer_event(target_spec, global_label: str):
    global_vars.set_vllm_version(global_label)
    replica_config = ReplicaConfig(model_name="meta-llama/Llama-2-7b-hf")
    capacity = SimpleNamespace(family_id="step5_attention", is_grouped=True, block_size=16)

    read_calls = []

    source_rs = SimpleNamespace(
        _is_prefix_caching_enabled=lambda: False,
        _spec_decode_enabled=False,
        _kv_cache_capacity=capacity,
        get_kv_transfer_source_prompt_common_blocks=lambda req: 1,
        claim_kv_transfer_start=lambda req: None,
    )
    target_rs = SimpleNamespace(
        _vllm_spec=target_spec,
        has_pending_kv_transfer_starts=lambda: False,
        register_nixl_read=lambda info: read_calls.append(info),
    )

    class _FakePredictor:
        def get_structural_nixl_transfer_info_for_request(self, **kwargs):
            payload = AttentionKVTransferPayload(
                family_id="step5_attention",
                components=(AttentionKVTransferComponent("k", (0,), 1, 1024, 1),),
                tensor_parallel_size=1,
                target_reserved_blocks=1,
                physical_block_size_bytes=1024,
            )
            return payload, 2.5

    source_cs = SimpleNamespace(
        _config=SimpleNamespace(replica_config=replica_config),
        _kv_cache_transfer_predictor=_FakePredictor(),
        get_replica_scheduler=lambda rid, lid: source_rs,
    )
    target_cs = SimpleNamespace(
        _config=SimpleNamespace(replica_config=replica_config),
        validate_kv_transfer_target_scope=lambda *args, **kwargs: None,
        select_kv_transfer_target=lambda t, req: (0, 0),
        get_replica_scheduler=lambda rid, lid: target_rs,
    )
    scheduler = SimpleNamespace(
        get_cluster_scheduler=lambda ct: source_cs if ct == ClusterType.PREFILL else target_cs,
    )
    metrics_store = SimpleNamespace(on_kv_cache_transfer_start=lambda *args, **kwargs: None)

    req = Request(arrived_at=0.0, num_prefill_tokens=8, num_decode_tokens=4)
    batch = Batch(replica_id=0, requests=[req], num_tokens=[8], is_moe=False)
    event = KVCacheTransferStartEvent(
        time=1.0,
        source_replica_id=0,
        source_replica_local_id=0,
        target_cluster_type=ClusterType.DECODE,
        batch=batch,
        kv_cache_size_bytes=None,
        transfer_time_ms=None,
        source_batch_stage_id=0,
        kv_connector="nixl",
    )
    def _fake_reserve(trs):
        event._target_reserved_common_blocks = 1
        return True

    event.try_reserve_target = _fake_reserve
    events = event.handle_event(scheduler, metrics_store)
    return events, read_calls


def test_kv_cache_transfer_start_event_nixl_read_completion_ignores_global_leak():
    from dataclasses import replace

    # v0.28.0 target uses engine_step completion even when global_vars is v0.10.2
    # (which lacks nixl_read_completion and would otherwise raise ValueError).
    events_new, read_calls_new = _run_fake_nixl_transfer_event(
        get_vllm_simulator_spec("v0.28.0"), "v0.10.2"
    )
    assert len(read_calls_new) == 1
    assert [type(ev).__name__ for ev in events_new] == ["ReplicaScheduleEvent"]

    # v0.10.2 target raises its own ValueError even when global_vars is v0.28.0.
    with pytest.raises(ValueError, match="vLLM v0.10.2 has no nixl_read_completion behavior"):
        _run_fake_nixl_transfer_event(get_vllm_simulator_spec("v0.10.2"), "v0.28.0")

    # A spec with non-engine_step nixl_read_completion stays on wire completion even when global_vars is v0.28.0.
    base_spec = get_vllm_simulator_spec("v0.28.0")
    wire_spec = replace(
        base_spec,
        variants={**base_spec.variants, "nixl_read_completion": "wire"},
    )
    events_wire, read_calls_wire = _run_fake_nixl_transfer_event(wire_spec, "v0.28.0")
    assert read_calls_wire == []
    assert [type(ev).__name__ for ev in events_wire] == ["KVCacheTransferEndEvent"]

    # Uninjected standalone target falls back to global_vars.
    events_fallback, read_calls_fallback = _run_fake_nixl_transfer_event(None, "v0.28.0")
    assert len(read_calls_fallback) == 1
    assert [type(ev).__name__ for ev in events_fallback] == ["ReplicaScheduleEvent"]


def test_forward_start_agreement_ignores_global_leak(monkeypatch):
    monkeypatch.setattr(global_vars, "get_decode_cuda_graph_mode", lambda: "full_decode_only")
    global_vars.set_vllm_version("v0.28.0")

    req = Request(arrived_at=0.0, num_prefill_tokens=4, num_decode_tokens=2)
    batch = Batch(replica_id=0, requests=[req], num_tokens=[4], is_moe=False)
    spec_old = get_vllm_simulator_spec("v0.10.2")

    with pytest.raises(ValueError, match="v0.10.2"):
        bind_forward_start([batch], group_id=1, request_capacity=4, capture_sizes=(), vllm_spec=spec_old)

    with pytest.raises(ValueError, match="Conflicting"):
        bind_forward_start(
            [batch],
            group_id=1,
            request_capacity=4,
            capture_sizes=(4,),
            vllm_version="v0.28.0",
            vllm_spec=spec_old,
        )


def test_pr81_control_sites_honor_injected_vllm_spec_over_global_vars(monkeypatch):
    from frontier.config.graph_policy import resolve_replica_graph_mode
    from frontier.config.replica_scheduler_config import resolve_replica_scheduler_config
    from frontier.config.speculative_decoding_config import SpeculativeDecodingConfig
    from frontier.config.vllm_versions import resolve_model_runner
    from frontier.execution_time_predictor.forward_measurement_families import forward_families
    from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
        VLLMv1EngineReplicaScheduler,
    )
    from tests.unit.test_nixl_read_completion import _batch, _lane, _read

    global_vars.set_vllm_version("v0.28.0")
    monkeypatch.setattr(global_vars, "SYS_ARCH", "co-location")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")

    spec_old = get_vllm_simulator_spec("v0.10.2")
    spec_step = get_vllm_simulator_spec("step-5-preview")
    replica = ReplicaConfig(model_name="meta-llama/Llama-2-7b-hf", device="h200")
    scheduler_cfg = VllmV1SchedulerConfig(batch_size_cap=8, max_tokens_in_batch=32)

    # resolve_model_runner & forward_families honor injected v0.10.2 spec despite v0.28.0 global.
    assert resolve_model_runner(spec_old, replica).row_rule == "request_phase"
    assert forward_families(
        ClusterType.MONOLITHIC, replica, scheduler_cfg, MeasurementType.CUDA_EVENT, False,
        vllm_spec=spec_old,
    ) is None

    # resolve_replica_graph_mode accepts unhashable VllmSimulatorSpec directly.
    spec_replica = ReplicaConfig(
        model_name="meta-llama/Llama-2-7b-hf",
        device="h200",
        attention_backend="FLASH_ATTN",
        speculative_decoding_config=SpeculativeDecodingConfig(
            enabled=True, method="eagle", num_speculative_tokens=2,
        ),
    )
    assert resolve_replica_graph_mode(
        get_vllm_simulator_spec("v0.28.0"), spec_replica, 128, "full_and_piecewise"
    ) == "full_and_piecewise"
    with pytest.raises(ValueError, match="step-5-preview"):
        resolve_replica_graph_mode(spec_step, spec_replica, 128, "full_and_piecewise")

    # resolve_replica_scheduler_config preserves all 5 private M2 attrs across deepcopy/replace/override.
    sentinel_policy, sentinel_snap, sentinel_rep, sentinel_dig = object(), object(), object(), "dig-1"
    mono_cfg = ClusterConfig(
        replica_config=replica,
        replica_scheduler_config=scheduler_cfg,
    )
    pd_cfg = ClusterConfig(
        prefill_cluster_num_replicas=1,
        decode_cluster_num_replicas=1,
        replica_config=replica,
        replica_scheduler_config=scheduler_cfg,
        decode_replica_scheduler_config_batch_size_cap=16,
    )
    for role, cfg in ((ClusterType.MONOLITHIC, mono_cfg), (ClusterType.DECODE, pd_cfg)):
        cfg._vllm_spec = spec_step
        cfg._admission_policy = sentinel_policy
        cfg._admission_snapshot = sentinel_snap
        cfg._uniformity_report = sentinel_rep
        cfg._uniformity_digest = sentinel_dig
        resolved = resolve_replica_scheduler_config(cfg, role)
        assert getattr(resolved, "_vllm_spec", None) is spec_step
        assert getattr(resolved, "_admission_policy", None) is sentinel_policy
        assert getattr(resolved, "_admission_snapshot", None) is sentinel_snap
        assert getattr(resolved, "_uniformity_report", None) is sentinel_rep
        assert getattr(resolved, "_uniformity_digest", None) == sentinel_dig

    # NixlReadCompletion._nixl_submission_variant honors injected step-5-preview over v0.28.0 global.
    monkeypatch.setattr(global_vars, "KV_CONNECTOR", "nixl")
    lane = _lane(depth=2)
    lane._vllm_spec = spec_step
    assert lane._nixl_submission_variant() == "async_post_forward"
    batch = _batch(1)
    lane.register_nixl_read(_read(1, 2.0))
    lane._issue_connector_outputs([batch], 0.1, zero_output=False)
    lane.on_connector_forward(batch, 0.1, 0.005)
    # async_post_forward submits at poll (0.105), so 2ms wire ends at 0.107 (not 0.102).
    assert lane.next_nixl_read_end == pytest.approx(0.107)

    # VllmDPBusyLoop dummy query_len honors injected v0.10.2 spec over v0.28.0 global.
    dp_lane = object.__new__(VLLMv1EngineReplicaScheduler)
    dp_lane._vllm_spec = spec_old
    dp_lane._replica_id = 0
    dp_lane._cluster_type = ClusterType.DECODE
    dp_lane._num_stages = 1
    dp_lane._in_flight_batch_ids = []
    dp_lane._batch_creation_counter = 0
    dp_lane._spec_decode_enabled = True
    dp_lane._spec_decode_config = SimpleNamespace(num_speculative_tokens=3)
    dp_lane._build_decode_cuda_graph_metadata = lambda b: None
    dp_lane._assign_lane_identity = lambda *a: None
    dp_lane._clear_followup_polls = lambda: None
    dp_lane._record_forward_issue = lambda *a: None
    dp_lane._running_requests = []
    dp_lane._request_queue = []
    dp_lane._waiting_requests = []
    dp_lane._preempted_requests = []
    dp_lane._nixl_reads_requested = []
    dp_lane._nixl_reads_posted = []
    dp_lane._nixl_reads_reported = []
    dp_lane._connector_outputs = []
    dp_lane._engine_batch_queue = []
    [dummy] = dp_lane._issue_dummy_pass(0.0)
    assert dummy.num_tokens == [1]


def test_sequential_a_b_a_simulator_isolation_in_single_process(tmp_path):
    cfg_a1 = _make_moe_dp_dummy_config("v0.10.2", tmp_path / "a1")
    cfg_a2_precreated = _make_moe_dp_dummy_config("v0.10.2", tmp_path / "a2")
    cfg_b = _make_moe_dp_dummy_config("step-5-preview", tmp_path / "b")

    # Run A1 cleanly.
    sim_a1 = Simulator(cfg_a1)
    sim_a1.run()

    # Construct & run B (mutates global_vars to step-5-preview).
    assert global_vars.get_vllm_version() == "step-5-preview"
    sim_b = Simulator(cfg_b)
    cs_b = sim_b.scheduler.get_cluster_scheduler(ClusterType.MONOLITHIC)
    rs_b = cs_b.get_replica_scheduler(cs_b._serving_replica_id, 0)
    assert cs_b._load_balancer.placement_variant == "inflight_floor"
    assert (rs_b._dp_sync_interval, rs_b._dp_sync_first_step) == (16, True)
    sim_b.run()

    # Run A2 (created before B) while global_vars still points to step-5-preview.
    assert global_vars.get_vllm_version() == "step-5-preview"
    sim_a2 = Simulator(cfg_a2_precreated)
    cs_a2 = sim_a2.scheduler.get_cluster_scheduler(ClusterType.MONOLITHIC)
    rs_a2 = cs_a2.get_replica_scheduler(cs_a2._serving_replica_id, 0)
    assert cs_a2._load_balancer.placement_variant == "weighted_waiting"
    assert (rs_a2._dp_sync_interval, rs_a2._dp_sync_first_step) == (32, False)
    assert rs_a2._cudagraph_capture_sizes is None
    assert cfg_a2_precreated.cluster_config.cc_backend_config.collective_scaling_factor(
        ClusterType.DECODE, "DP", "allgather"
    ) == pytest.approx(1.0)
    sim_a2.run()


def test_reused_cluster_config_a_b_a_clears_stale_runner_and_graph_mode(tmp_path):
    """P2-1: reusing one ClusterConfig across v0.28.0 -> v0.10.2 -> v0.28.0 never keeps stale runner/graph mode."""
    from frontier.entities import Batch, Request
    from frontier.execution_time_predictor.forward_measurement_families import forward_families
    from frontier.scheduler.replica_scheduler.vllm_v1_iteration_policy import IterationSchedulingPolicy
    from frontier.types import MeasurementType

    replica = ReplicaConfig(model_name="meta-llama/Llama-2-7b-hf", device="h200")
    scheduler_cfg = VllmV1SchedulerConfig(batch_size_cap=8, max_tokens_in_batch=32)
    shared_cluster = ClusterConfig(
        replica_config=replica,
        replica_scheduler_config=scheduler_cfg,
    )

    def make_sim(version: str, tag: str, **extra) -> SimulationConfig:
        return SimulationConfig(
            vllm_version=version,
            cluster_config=shared_cluster,
            metrics_config=MetricsConfig(output_dir=str(tmp_path / tag), write_metrics=False),
            **extra,
        )

    sim_28 = make_sim("v0.28.0", "r1")
    assert replica.model_runner.row_rule != "request_phase"
    assert replica.resolved_decode_cuda_graph_mode == "full_and_piecewise"
    assert forward_families(
        ClusterType.MONOLITHIC, replica, scheduler_cfg, MeasurementType.CUDA_EVENT, False,
        vllm_spec=sim_28._get_vllm_spec(),
    ) is not None

    # Reusing shared_cluster on v0.10.2 must clear stale v0.28.0 runner/graph mode so scheduler & predictor agree.
    sim_10 = make_sim("v0.10.2", "r2", decode_cuda_graph_mode="full_decode_only")
    assert replica.model_runner.row_rule == "request_phase"
    assert replica.resolved_decode_cuda_graph_mode == "full_decode_only"
    assert forward_families(
        ClusterType.MONOLITHIC, replica, scheduler_cfg, MeasurementType.CUDA_EVENT, False,
        vllm_spec=sim_10._get_vllm_spec(),
    ) is None
    lane = SimpleNamespace(
        _replica_config=replica,
        _config=scheduler_cfg,
        _vllm_spec=sim_10._get_vllm_spec(),
        _cluster_type=ClusterType.MONOLITHIC,
        _cudagraph_capture_sizes=[8],
        _max_num_running_reqs=8,
        _resolve_decode_cuda_graph_capture_size=lambda tokens: (tokens <= 8, 8 if tokens <= 8 else None),
    )
    req = Request(0, 4, 4, num_processed_tokens=4)
    req._is_prefill_complete = True
    batch = Batch(0, [req], [1], is_moe=False)
    meta = IterationSchedulingPolicy._build_decode_cuda_graph_metadata(lane, batch)
    assert meta is not None and batch.forward_dispatch is None

    # Reusing the ORIGINAL sim_28 object while global_vars still points to v0.10.2 must re-resolve
    # model_runner and resolved_decode_cuda_graph_mode cleanly (not leave them None / fall back to globals).
    assert global_vars.get_vllm_version() == "v0.10.2"
    clusters_28 = sim_28.get_clusters()
    restored_replica = clusters_28[ClusterType.MONOLITHIC].replica_config
    assert restored_replica.model_runner.row_rule != "request_phase"
    assert restored_replica.resolved_decode_cuda_graph_mode == "full_and_piecewise"
    families_28 = forward_families(
        ClusterType.MONOLITHIC, restored_replica, scheduler_cfg, MeasurementType.CUDA_EVENT, False,
        vllm_spec=sim_28._get_vllm_spec(),
    )
    assert families_28 is not None
    assert set(families_28.compute) == {MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY}
    assert set(families_28.attention) == {MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY}
    lane_28 = SimpleNamespace(
        _replica_config=restored_replica,
        _config=scheduler_cfg,
        _vllm_spec=sim_28._get_vllm_spec(),
        _cluster_type=ClusterType.MONOLITHIC,
        _cudagraph_capture_sizes=[8],
        _max_num_running_reqs=8,
    )
    req2 = Request(0, 4, 4, num_processed_tokens=4)
    req2._is_prefill_complete = True
    batch2 = Batch(0, [req2], [1], is_moe=False)
    meta_28 = IterationSchedulingPolicy._build_decode_cuda_graph_metadata(lane_28, batch2)
    assert meta_28 is not None and meta_28.runtime_mode == "FULL"
    assert batch2.forward_dispatch is not None and batch2.forward_dispatch.mode == "full_and_piecewise"
