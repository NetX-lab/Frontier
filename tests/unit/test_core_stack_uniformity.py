"""Unit tests for per-role SKU uniformity, provider/runtime rules, and Q-C build-variant pairing."""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from frontier.cc_backend import (
    MeasuredCCBackend,
    MeasuredCCBackendConfig,
    VidurCCBackend,
    VidurCCBackendConfig,
)
from frontier.config import (
    ClusterConfig,
    MetricsConfig,
    QuantizationManager,
    RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig,
    SimulationConfig,
    VllmV1SchedulerConfig,
    global_vars,
)
from frontier.execution_time_predictor.shared_prediction_model_manager import (
    ExecutionTimePredictionModelManager,
)
from frontier.provenance import (
    AdmissionPolicy,
    AdmittedInput,
    RoleBoundInput,
    RoleSkuSpec,
    UniformityError,
    admit_path,
    infer_input_domain,
    normalize_sku_token,
    validate_role_input_binding,
    validate_run_uniformity,
)
from frontier.types import ClusterType
from tests.helpers.provenance_fixtures import publish_test_generation


@pytest.fixture(autouse=True)
def _reset_simulation_globals():
    """Reset process-wide config and quantization singletons around every test."""

    def _reset() -> None:
        global_vars.reset_global_vars()
        QuantizationManager._instance = None
        QuantizationManager._initialized = False
        global_vars.QUANTIZATION_MANAGER = None

    _reset()
    try:
        yield
    finally:
        _reset()


def _linear_csv_text(scale: float) -> str:
    rows = []
    cols = [
        "profiling_precision",
        "model_arch",
        "model_architecture_profile",
        "quant_signature",
        "measurement_type",
        "num_tensor_parallel_workers",
        "num_tokens",
        "n_embd",
        "n_head",
        "n_kv_head",
        "n_expanded_embd",
        "use_gated_mlp",
        "use_qk_norm",
        "vocab_size",
        "time_stats.input_layernorm.median",
        "time_stats.post_attention_layernorm.median",
        "time_stats.attn_pre_proj.median",
        "time_stats.attn_post_proj.median",
        "time_stats.attn_rope.median",
        "time_stats.mlp_up_proj.median",
        "time_stats.mlp_down_proj.median",
        "time_stats.mlp_act.median",
        "time_stats.add.median",
    ]
    rows.append(",".join(cols))
    for num_tokens in (1, 2, 4, 8):
        val = round(scale * num_tokens, 6)
        rows.append(
            ",".join([
                "BF16",
                "generic",
                "generic",
                "none",
                "CUDA_EVENT",
                "1",
                str(num_tokens),
                "4096",
                "32",
                "32",
                "11008",
                "True",
                "False",
                "32768",
                *[str(val)] * 9,
            ])
        )
    return "\n".join(rows) + "\n"


def _attention_csv_text(scale: float) -> str:
    rows = []
    cols = [
        "profiling_precision",
        "model_arch",
        "model_architecture_profile",
        "quant_signature",
        "measurement_type",
        "n_embd",
        "n_q_head",
        "n_kv_head",
        "block_size",
        "num_tensor_parallel_workers",
        "batch_size",
        "prefill_chunk_size",
        "kv_cache_size",
        "total_tokens",
        "is_prefill",
        "is_mixed_batch",
        "is_true_mixed_batch",
        "attention_backend",
        "time_stats.attn_prefill.median",
        "time_stats.attn_decode.median",
        "time_stats.attn_kv_cache_save.median",
    ]
    rows.append(",".join(cols))
    configs = (
        (16, True, 0, 1),
        (32, True, 0, 1),
        (16, True, 64, 1),
        (8, True, 16, 2),
        (0, False, 16, 1),
        (0, False, 32, 1),
        (0, False, 64, 2),
    )
    for prefill_chunk, is_prefill, kv_cache, batch_size in configs:
        t_prefill = (
            round(scale * (0.5 + 0.05 * prefill_chunk + 0.001 * prefill_chunk * (prefill_chunk + kv_cache) + 0.02 * kv_cache + 0.1 * batch_size), 6)
            if is_prefill
            else 0.0
        )
        t_decode = (
            round(scale * (0.2 + 0.01 * kv_cache + 0.05 * batch_size), 6)
            if not is_prefill
            else 0.0
        )
        rows.append(
            ",".join([
                "BF16",
                "generic",
                "generic",
                "none",
                "CUDA_EVENT",
                "4096",
                "32",
                "32",
                "16",
                "1",
                str(batch_size),
                str(prefill_chunk),
                str(kv_cache),
                str(max(prefill_chunk, kv_cache, 1)),
                str(is_prefill),
                "False",
                "False",
                "FLASHINFER",
                str(t_prefill),
                str(t_decode),
                str(round(0.1 * scale, 6)),
            ])
        )
    return "\n".join(rows) + "\n"


def _summary_csv_text() -> str:
    cols = [
        "scenario",
        "call",
        "op",
        "group",
        "group_size",
        "max_input_bytes",
        "max_output_bytes",
        "last_entry_median_us",
        "median_us",
        "cuda_graph",
        "tokens_per_dp_rank",
        "launch_median_us",
    ]
    rows = [
        ",".join(cols),
        "eager_uniform_t8_r1,embedding_all_reduce,all_reduce,tp,8,100,100,10.0,10.0,False,8/8,1.0",
        "eager_uniform_t8_r1,embedding_all_reduce,all_reduce,tp,8,400,400,40.0,40.0,False,8/8,1.0",
    ]
    return "\n".join(rows) + "\n"


def _vidur_collectives_csv_text(op: str) -> str:
    return (
        "num_tokens,size,num_devices,time_stats." + op + ".median\n"
        "1,1024,8,0.01\n"
        "2,2048,8,0.02\n"
        "4,4096,8,0.04\n"
        "8,8192,8,0.08\n"
    )


def _stage_file(
    root: Path,
    *,
    producer_family: str,
    filename: str,
    content: str | bytes,
    vllm_version_label: str = "v0.10.2",
    device_sku: str = "h200",
    device_names: tuple[str, ...] | None = None,
    execution_mode: str | None = None,
    executed_provider: str | None = None,
    instrumentation_kind: str | None = None,
    standalone_stamp: str | None = None,
    extra_metadata: dict | None = None,
) -> tuple[Path, AdmittedInput]:
    payload = content.encode("utf-8") if isinstance(content, str) else content
    manifest, _ = publish_test_generation(
        root,
        producer_family,
        {filename: payload},
        vllm_version_label=vllm_version_label,
        device_sku=device_sku,
        device_names=device_names,
        execution_mode=execution_mode,
        executed_provider=executed_provider,
        instrumentation_kind=instrumentation_kind,
        standalone_stamp=standalone_stamp,
        mirror_flat=True,
        extra_metadata=extra_metadata,
    )
    allow_dev = manifest.provenance.verification_status == "development_only"
    policy = AdmissionPolicy(
        expected_vllm_version=vllm_version_label,
        allow_development_only=allow_dev,
    )
    admitted = admit_path(root / filename, policy=policy, producer_family=producer_family)
    return root / filename, admitted


def _stage_role_bundle(
    root: Path,
    *,
    device_sku: str,
    network_sku: str,
    linear_scale: float = 1.0,
    vllm_version_label: str = "v0.10.2",
) -> dict[str, Path]:
    lin_path, _ = _stage_file(
        root / "linear",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(linear_scale),
        vllm_version_label=vllm_version_label,
        device_sku=device_sku,
    )
    attn_path, _ = _stage_file(
        root / "attn",
        producer_family="attention",
        filename="attention.csv",
        content=_attention_csv_text(linear_scale),
        vllm_version_label=vllm_version_label,
        device_sku=device_sku,
    )
    net_path, _ = _stage_file(
        root / "net",
        producer_family="collectives",
        filename="summary.csv",
        content=_summary_csv_text(),
        vllm_version_label=vllm_version_label,
        device_sku=normalize_sku_token(network_sku) or device_sku,
    )
    return {"linear_op": lin_path, "attention": attn_path, "summary": net_path}


def _pdd_cluster_configs(
    *,
    root: Path,
    prefill_device: str,
    prefill_network: str,
    prefill_bundle: dict[str, Path],
    decode_device: str,
    decode_network: str,
    decode_bundle: dict[str, Path],
) -> ClusterConfig:
    """Create a PDD ClusterConfig using role-templated input paths."""
    for role_dir, bundle in ((root / "prefill", prefill_bundle), (root / "decode", decode_bundle)):
        role_dir.mkdir(parents=True, exist_ok=True)
        for src in bundle.values():
            src_root = src.parent
            role_sub = role_dir / src_root.name
            if not role_sub.exists():
                shutil.copytree(src_root, role_sub)

    replica = ReplicaConfig(
        model_name="meta-llama/Llama-2-7b-hf",
        device=prefill_device,
        network_device=prefill_network,
        attn_tensor_parallel_size=1,
        moe_tensor_parallel_size=1,
        num_pipeline_stages=1,
    )
    pred_cfg = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=False,
        linear_op_input_file=str(root / "{CLUSTER_TYPE}" / "linear" / "linear_op.csv"),
        atten_input_file=str(root / "{CLUSTER_TYPE}" / "attn" / "attention.csv"),
        skip_cpu_overhead_modeling=True,
        num_estimators=[2],
        max_depth=[2],
        min_samples_split=[2],
        k_fold_cv_splits=2,
        num_training_job_threads=1,
    )
    cc_cfg = MeasuredCCBackendConfig(
        summary_csv_path=str(root / "{CLUSTER_TYPE}" / "net" / "summary.csv"),
    )
    sched_cfg = VllmV1SchedulerConfig(num_blocks=64, block_size=16)

    return ClusterConfig(
        cluster_type=None,
        num_replicas=None,
        replica_config=replica,
        replica_scheduler_config=sched_cfg,
        execution_time_predictor_config=pred_cfg,
        cc_backend_config=cc_cfg,
        prefill_cluster_num_replicas=1,
        decode_cluster_num_replicas=1,
        prefill_replica_config_device=prefill_device,
        prefill_replica_config_network_device=prefill_network,
        decode_replica_config_device=decode_device,
        decode_replica_config_network_device=decode_network,
    )


def test_sku_token_normalization_and_domain_inference(tmp_path: Path) -> None:
    assert normalize_sku_token("h200_dgx") == "h200"
    assert normalize_sku_token("h200_sxm") == "h200"
    assert normalize_sku_token("nvidia_h200") == "h200"
    assert normalize_sku_token("h800_dgx") == "h800"
    assert normalize_sku_token("nvidia_h800") == "h800"
    assert normalize_sku_token("a100_pairwise_nvlink") == "a100"
    assert normalize_sku_token("a100_dgx") == "a100"
    assert normalize_sku_token("a800_dgx") == "a800"
    assert normalize_sku_token("h100_dgx") == "h100"
    assert normalize_sku_token("mi355x") == "mi355x"
    assert normalize_sku_token("rtx_pro_6000") == "rtx_pro_6000"
    assert normalize_sku_token("b200") == "b200"
    assert normalize_sku_token("cpu") == "cpu"

    _, comp_adm = _stage_file(
        tmp_path / "comp",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(1.0),
        device_sku="h200",
    )
    _, net_adm = _stage_file(
        tmp_path / "net",
        producer_family="collectives",
        filename="summary.csv",
        content=_summary_csv_text(),
        device_sku="h200",
    )
    assert infer_input_domain(comp_adm) == "compute"
    assert infer_input_domain(net_adm) == "network"


def test_heterogeneous_prefill_h200_decode_h800_passes_preflight(tmp_path: Path) -> None:
    p_bundle = _stage_role_bundle(tmp_path / "p_h200", device_sku="h200", network_sku="h200_dgx", linear_scale=1.0)
    d_bundle = _stage_role_bundle(tmp_path / "d_h800", device_sku="h800", network_sku="h800_dgx", linear_scale=2.0)
    main_cluster = _pdd_cluster_configs(
        root=tmp_path / "pdd_het",
        prefill_device="h200",
        prefill_network="h200_dgx",
        prefill_bundle=p_bundle,
        decode_device="h800",
        decode_network="h800_dgx",
        decode_bundle=d_bundle,
    )
    sim_cfg = SimulationConfig(
        vllm_version="v0.10.2",
        sys_arch="pd-disaggregation",
        enable_parallel_clusters=False,
        cluster_config=main_cluster,
    )
    snapshot = sim_cfg.pin_admission_snapshot()
    assert snapshot is sim_cfg._admission_snapshot
    report = sim_cfg._uniformity_report
    assert report is not None
    assert report.vllm_version_label == "v0.10.2"
    assert {b.cluster_type for b in report.bindings} == {"prefill", "decode"}


def test_same_sku_roles_distinct_inputs_stay_isolated_in_report_and_manager(tmp_path: Path) -> None:
    p_bundle = _stage_role_bundle(tmp_path / "p_h200", device_sku="h200", network_sku="h200_dgx", linear_scale=1.0)
    d_bundle = _stage_role_bundle(tmp_path / "d_h200", device_sku="h200", network_sku="h200_dgx", linear_scale=7.0)
    main_cluster = _pdd_cluster_configs(
        root=tmp_path / "pdd_same",
        prefill_device="h200",
        prefill_network="h200_dgx",
        prefill_bundle=p_bundle,
        decode_device="h200",
        decode_network="h200_dgx",
        decode_bundle=d_bundle,
    )
    sim_cfg = SimulationConfig(
        vllm_version="v0.10.2",
        sys_arch="pd-disaggregation",
        enable_parallel_clusters=False,
        cluster_config=main_cluster,
    )
    sim_cfg.pin_admission_snapshot()
    report = sim_cfg._uniformity_report
    assert report is not None
    p_paths = {b.admitted.resolved_path for b in report.bindings if b.cluster_type == "prefill"}
    d_paths = {b.admitted.resolved_path for b in report.bindings if b.cluster_type == "decode"}
    assert p_paths != d_paths

    clusters = sim_cfg.get_clusters()
    metrics_cfg = MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "out"))
    manager = ExecutionTimePredictionModelManager(clusters, metrics_cfg)
    p_models = manager.get_models_for_cluster(ClusterType.PREFILL)["eager"]
    d_models = manager.get_models_for_cluster(ClusterType.DECODE)["eager"]

    assert p_models["mlp_up_proj"] is not d_models["mlp_up_proj"]
    assert p_models["mlp_up_proj"]._frontier_model_hash != d_models["mlp_up_proj"]._frontier_model_hash
    probe = pd.DataFrame({"num_tokens": [4]})
    assert p_models["mlp_up_proj"].predict(probe)[0] == pytest.approx(4.0, rel=0.25)
    assert d_models["mlp_up_proj"].predict(probe)[0] == pytest.approx(28.0, rel=0.25)


def test_swapped_sku_compute_and_network_fail_closed(tmp_path: Path) -> None:
    p_h800_bundle = _stage_role_bundle(tmp_path / "wrong_h800", device_sku="h800", network_sku="h800_dgx")
    d_h800_bundle = _stage_role_bundle(tmp_path / "d_h800", device_sku="h800", network_sku="h800_dgx")

    # Case 1: PREFILL configured as h200 given H800 compute & network.
    bad_comp_cluster = _pdd_cluster_configs(
        root=tmp_path / "pdd_bad_comp",
        prefill_device="h200",
        prefill_network="h200_dgx",
        prefill_bundle=p_h800_bundle,
        decode_device="h800",
        decode_network="h800_dgx",
        decode_bundle=d_h800_bundle,
    )
    bad_cfg = SimulationConfig(
        vllm_version="v0.10.2",
        sys_arch="pd-disaggregation",
        enable_parallel_clusters=False,
        cluster_config=bad_comp_cluster,
    )
    with pytest.raises(UniformityError, match="SKU mismatch"):
        bad_cfg.pin_admission_snapshot()

    # Case 2: DECODE configured as h800 with h800 compute, given h200 summary.csv network input.
    p_h200_bundle = _stage_role_bundle(tmp_path / "p_h200", device_sku="h200", network_sku="h200_dgx")
    swapped_net_decode = {**d_h800_bundle, "summary": p_h200_bundle["summary"]}
    bad_net_cluster = _pdd_cluster_configs(
        root=tmp_path / "pdd_bad_net",
        prefill_device="h200",
        prefill_network="h200_dgx",
        prefill_bundle=p_h200_bundle,
        decode_device="h800",
        decode_network="h800_dgx",
        decode_bundle=swapped_net_decode,
    )
    bad_net_cfg = SimulationConfig(
        vllm_version="v0.10.2",
        sys_arch="pd-disaggregation",
        enable_parallel_clusters=False,
        cluster_config=bad_net_cluster,
    )
    with pytest.raises(UniformityError, match="network SKU mismatch"):
        bad_net_cfg.pin_admission_snapshot()

    # Case 3: Direct MeasuredCCBackend network SKU mismatch fails closed.
    with pytest.raises(UniformityError, match="network SKU mismatch"):
        MeasuredCCBackend(
            MeasuredCCBackendConfig(summary_csv_path=str(p_h200_bundle["summary"])),
            ClusterType.DECODE,
            "h800",
            "h800_dgx",
            8,
            admission_policy=AdmissionPolicy.strict(expected_vllm_version="v0.10.2"),
        )

    # Case 4: Direct VidurCCBackend network SKU mismatch fails closed.
    ar_path, _ = _stage_file(
        tmp_path / "vidur_ar_h200",
        producer_family="collectives",
        filename="all_reduce.csv",
        content=_vidur_collectives_csv_text("all_reduce"),
        device_sku="h200",
    )
    sr_path, _ = _stage_file(
        tmp_path / "vidur_sr_h200",
        producer_family="collectives",
        filename="send_recv.csv",
        content=_vidur_collectives_csv_text("send_recv"),
        device_sku="h200",
    )
    with pytest.raises(UniformityError, match="network SKU mismatch"):
        VidurCCBackend(
            VidurCCBackendConfig(
                all_reduce_input_file=str(ar_path),
                send_recv_input_file=str(sr_path),
                cache_dir=str(tmp_path / "vidur_cache"),
                k_fold_cv_splits=2,
                num_training_job_threads=1,
            ),
            ClusterType.DECODE,
            "h800",
            "h800_dgx",
            8,
            admission_policy=AdmissionPolicy.strict(expected_vllm_version="v0.10.2"),
        )


def test_multi_sku_device_names_and_cpu_offline_rules(tmp_path: Path) -> None:
    _, multi_adm = _stage_file(
        tmp_path / "multi",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(1.0),
        device_sku="h200",
        device_names=("NVIDIA H200 + NVIDIA H800",),
    )
    with pytest.raises(UniformityError, match="Multi-SKU"):
        validate_role_input_binding(
            multi_adm,
            cluster_type=ClusterType.PREFILL,
            domain="compute",
            expected_sku="h200",
        )
    with pytest.raises(UniformityError, match="Multi-SKU"):
        validate_role_input_binding(
            replace(multi_adm, device_sku="h200", device_names=("NVIDIA H200", "NVIDIA H800")),
            cluster_type=ClusterType.PREFILL,
            domain="compute",
            expected_sku="h200",
        )

    _, cpu_adm = _stage_file(
        tmp_path / "cpu",
        producer_family="cpu_overhead",
        filename="cpu_overheads.csv",
        content="model_name,num_tokens\nx,1\n",
        device_sku="cpu",
        device_names=("CPU",),
    )
    bound = validate_role_input_binding(
        cpu_adm,
        cluster_type=ClusterType.DECODE,
        domain="compute",
        expected_sku="h800",
    )
    assert bound.expected_sku == "h800"

    conflicting_cpu = replace(cpu_adm, device_sku="h200", device_names=("NVIDIA H200",))
    with pytest.raises(UniformityError, match="SKU mismatch"):
        validate_role_input_binding(
            conflicting_cpu,
            cluster_type=ClusterType.DECODE,
            domain="compute",
            expected_sku="h800",
        )


def test_unknown_historical_preserves_prior_provider_across_intervening_table(tmp_path: Path) -> None:
    _, p1_a = _stage_file(
        tmp_path / "p1_a",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(1.0),
        device_sku="h200",
        executed_provider="vllm_v0_10_fp8_linear",
    )
    hist_intervening = AdmittedInput(
        requested_path=tmp_path / "hist.csv",
        resolved_path=tmp_path / "hist.csv",
        route="historical_allowlist",
        sha256="a" * 64,
        byte_size=10,
        vllm_version_label="v0.10.2",
        producer_family=None,
        generation_id=None,
        manifest_sha256=None,
        provenance_sha256=None,
        verification_status="historical_allowlist",
        device_sku="h200",
        device_names=(),
        runtime_fingerprint=None,
        allowlist_relpath="v0.10.2/h200/linear_op.csv",
        allowlist_sha256="b" * 64,
        op_family="linear_op",
        executed_provider="unknown_historical",
    )
    _, p1_b = _stage_file(
        tmp_path / "p1_b",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(2.0),
        device_sku="h200",
        executed_provider="vllm_v0_10_fp8_linear",
    )
    _, p2_diff = _stage_file(
        tmp_path / "p2",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(3.0),
        device_sku="h200",
        executed_provider="vllm_cutlass_fp8",
    )

    spec = RoleSkuSpec(ClusterType.MONOLITHIC, compute_sku="h200", network_sku="h200")
    ok_report = validate_run_uniformity(
        [
            RoleBoundInput(ClusterType.MONOLITHIC, "compute", p1_a, "h200"),
            RoleBoundInput(ClusterType.MONOLITHIC, "compute", hist_intervening, "h200"),
            RoleBoundInput(ClusterType.MONOLITHIC, "compute", p1_b, "h200"),
        ],
        role_specs=[spec],
        expected_vllm_version="v0.10.2",
    )
    assert ok_report.role_provider_bindings[("monolithic", "linear_op")] == "vllm_v0_10_fp8_linear"

    with pytest.raises(UniformityError, match="Conflicting executed_provider"):
        validate_run_uniformity(
            [
                RoleBoundInput(ClusterType.MONOLITHIC, "compute", p1_a, "h200"),
                RoleBoundInput(ClusterType.MONOLITHIC, "compute", hist_intervening, "h200"),
                RoleBoundInput(ClusterType.MONOLITHIC, "compute", p2_diff, "h200"),
            ],
            role_specs=[spec],
            expected_vllm_version="v0.10.2",
        )


def test_flashinfer_alias_normalization_and_version_conflict(tmp_path: Path) -> None:
    _, a1 = _stage_file(
        tmp_path / "fi1",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(1.0),
        device_sku="h200",
    )
    _, a2 = _stage_file(
        tmp_path / "fi2",
        producer_family="attention",
        filename="attention.csv",
        content=_attention_csv_text(1.0),
        device_sku="h200",
        executed_provider="standalone_flashinfer",
        standalone_stamp="standalone_flashinfer",
    )
    a2_alias = replace(a2, executed_provider="standalone_flashinfer_python")
    a1_fi = replace(a1, runtime_versions=(("flashinfer", "0.2.5"),))
    a2_fi = replace(a2_alias, runtime_versions=(("flashinfer-python", "0.2.5"),))
    report = validate_run_uniformity(
        [
            RoleBoundInput(ClusterType.MONOLITHIC, "compute", a1_fi, "h200"),
            RoleBoundInput(ClusterType.MONOLITHIC, "compute", a2_fi, "h200"),
        ],
        expected_vllm_version="v0.10.2",
    )
    assert report.role_provider_bindings[("monolithic", "attention")] == "standalone_flashinfer"

    a2_conflict = replace(a2, runtime_versions=(("flashinfer_python", "0.2.6"),))
    with pytest.raises(UniformityError, match="flashinfer-python"):
        validate_run_uniformity(
            [
                RoleBoundInput(ClusterType.MONOLITHIC, "compute", a1_fi, "h200"),
                RoleBoundInput(ClusterType.MONOLITHIC, "compute", a2_conflict, "h200"),
            ],
            expected_vllm_version="v0.10.2",
        )


def test_standalone_native_same_op_mix_forbidden_cross_op_allowed(tmp_path: Path) -> None:
    _, native_lin = _stage_file(
        tmp_path / "nat_lin",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(1.0),
        vllm_version_label="v0.10.2",
        device_sku="h200",
        execution_mode="native",
        executed_provider="vllm_v0_10_fp8_linear",
    )
    _, standalone_attn = _stage_file(
        tmp_path / "std_attn",
        producer_family="attention",
        filename="attention.csv",
        content=_attention_csv_text(1.0),
        vllm_version_label="v0.10.2",
        device_sku="h200",
        execution_mode="standalone",
        executed_provider="standalone_flashinfer",
        standalone_stamp="standalone_flashinfer",
    )
    # Cross-op standalone attention + native linear_op in v0.10.2 passes.
    validate_run_uniformity(
        [
            RoleBoundInput(ClusterType.MONOLITHIC, "compute", native_lin, "h200"),
            RoleBoundInput(ClusterType.MONOLITHIC, "compute", standalone_attn, "h200"),
        ],
        expected_vllm_version="v0.10.2",
    )

    # Same-op mix (within role or across same-SKU roles) fails closed.
    native_attn = replace(
        standalone_attn,
        execution_mode="native",
        executed_provider="vllm_flashinfer_native",
        standalone_stamp=None,
    )
    with pytest.raises(UniformityError, match="Mixed standalone and native"):
        validate_run_uniformity(
            [
                RoleBoundInput(ClusterType.PREFILL, "compute", standalone_attn, "h200"),
                RoleBoundInput(ClusterType.DECODE, "compute", native_attn, "h200"),
            ],
            expected_vllm_version="v0.10.2",
        )


def test_unapproved_build_patch_dirty_revision_and_instrumentation_rejected(tmp_path: Path) -> None:
    _, base_adm = _stage_file(
        tmp_path / "base",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(1.0),
        device_sku="h200",
    )

    for bad_variant in ("custom_patch", "step5_experimental"):
        with pytest.raises(UniformityError, match="build_variant"):
            validate_role_input_binding(
                replace(base_adm, build_variant=bad_variant),
                cluster_type=ClusterType.MONOLITHIC,
                domain="compute",
                expected_sku="h200",
            )

    for dirty_rev in ("deadbeef-dirty", "abc+dirty", "abc+patch", "abc+local", "unapproved-1", "hotfix"):
        with pytest.raises(UniformityError, match="source_revision"):
            validate_role_input_binding(
                replace(base_adm, source_revision=dirty_rev),
                cluster_type=ClusterType.MONOLITHIC,
                domain="compute",
                expected_sku="h200",
            )

    with pytest.raises(UniformityError, match="declared_instrumentation_kind"):
        validate_role_input_binding(
            replace(base_adm, declared_instrumentation_kind="memory_probe"),
            cluster_type=ClusterType.MONOLITHIC,
            domain="compute",
            expected_sku="h200",
        )


def test_qc_step5_pairing_matrix(tmp_path: Path) -> None:
    _, step5_lin = _stage_file(
        tmp_path / "s5_lin",
        producer_family="linear_op",
        filename="linear_op.csv",
        content=_linear_csv_text(1.0),
        vllm_version_label="step-5-preview",
        device_sku="h200",
    )
    _, step5_moe = _stage_file(
        tmp_path / "s5_moe",
        producer_family="moe",
        filename="moe.csv",
        content=_linear_csv_text(1.0),
        vllm_version_label="step-5-preview",
        device_sku="h200",
    )
    _, step5_net = _stage_file(
        tmp_path / "s5_net",
        producer_family="collectives",
        filename="summary.csv",
        content=_summary_csv_text(),
        vllm_version_label="step-5-preview",
        device_sku="h200",
    )

    # 1. step-5-preview: base compute + D29 step5_position_cyclic collectives PASSES.
    validate_run_uniformity(
        [
            RoleBoundInput(ClusterType.PREFILL, "compute", replace(step5_lin, build_variant="base"), "h200"),
            RoleBoundInput(ClusterType.PREFILL, "network", replace(step5_net, build_variant="step5_position_cyclic"), "h200"),
        ],
        expected_vllm_version="step-5-preview",
    )

    # 2. Reversed: step5_position_cyclic compute + base collectives FAILS CLOSED.
    with pytest.raises(UniformityError, match="step5_position_cyclic"):
        validate_run_uniformity(
            [
                RoleBoundInput(ClusterType.PREFILL, "compute", replace(step5_lin, build_variant="step5_position_cyclic"), "h200"),
                RoleBoundInput(ClusterType.PREFILL, "network", replace(step5_net, build_variant="base"), "h200"),
            ],
            expected_vllm_version="step-5-preview",
        )

    # 3. D29 compute mix: base linear_op + step5_position_cyclic moe compute FAILS CLOSED.
    with pytest.raises(UniformityError, match="step5_position_cyclic"):
        validate_run_uniformity(
            [
                RoleBoundInput(ClusterType.PREFILL, "compute", replace(step5_lin, build_variant="base"), "h200"),
                RoleBoundInput(ClusterType.PREFILL, "compute", replace(step5_moe, build_variant="step5_position_cyclic"), "h200"),
                RoleBoundInput(ClusterType.PREFILL, "network", replace(step5_net, build_variant="step5_position_cyclic"), "h200"),
            ],
            expected_vllm_version="step-5-preview",
        )

    # 4. Incompatible Step build_variant FAILS CLOSED.
    with pytest.raises(UniformityError, match="Unapproved build_variant"):
        validate_run_uniformity(
            [
                RoleBoundInput(ClusterType.PREFILL, "network", replace(step5_net, build_variant="step5_unapproved_patch"), "h200"),
            ],
            expected_vllm_version="step-5-preview",
        )

    # 5. Non-step5 versions forbid step5_position_cyclic everywhere.
    for old_ver in ("v0.10.2", "v0.28.0"):
        _, old_net = _stage_file(
            tmp_path / f"net_{old_ver}",
            producer_family="collectives",
            filename="summary.csv",
            content=_summary_csv_text(),
            vllm_version_label=old_ver,
            device_sku="h200",
        )
        with pytest.raises(UniformityError, match="restricted to step-5-preview"):
            validate_run_uniformity(
                [
                    RoleBoundInput(ClusterType.MONOLITHIC, "network", replace(old_net, build_variant="step5_position_cyclic"), "h200"),
                ],
                expected_vllm_version=old_ver,
            )
