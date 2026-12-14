"""Unit tests for four-layer cache-key invalidation under fixed CSV bytes."""

from __future__ import annotations

import json
import pickle
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.cc_backend import VidurCCBackend, VidurCCBackendConfig
from frontier.config import (
    ClusterConfig,
    MetricsConfig,
    QuantizationManager,
    RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig,
    VllmV1SchedulerConfig,
    global_vars,
)
from frontier.execution_time_predictor import cache_io
from frontier.execution_time_predictor.cache_io import (
    atomic_pickle_dump,
    dataset_fingerprint,
    provenance_dataset_fingerprint,
)
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.shared_prediction_model_manager import (
    ExecutionTimePredictionModelManager,
)
from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
)
from frontier.provenance import (
    AdmissionPolicy,
    HISTORICAL_ALLOWLIST_FILENAME,
    admit_path,
    build_run_admission_snapshot,
    file_sha256,
)
from frontier.training.attention_trainer import AttentionTrainer
from frontier.training.base_trainer import BaseTrainer
from frontier.types import ClusterType, MeasurementType
from tests.helpers.provenance_fixtures import (
    publish_test_generation,
    write_external_qualified_receipt,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = REPO_ROOT / "data" / "profiling" / "vllm" / HISTORICAL_ALLOWLIST_FILENAME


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


def _linear_csv_bytes() -> bytes:
    return (
        "profiling_precision,model_arch,model_architecture_profile,quant_signature,measurement_type,"
        "num_tensor_parallel_workers,num_tokens,n_embd,n_head,n_kv_head,n_expanded_embd,"
        "use_gated_mlp,use_qk_norm,vocab_size,"
        "time_stats.input_layernorm.median,time_stats.post_attention_layernorm.median,"
        "time_stats.attn_pre_proj.median,time_stats.attn_post_proj.median,"
        "time_stats.attn_rope.median,time_stats.mlp_up_proj.median,"
        "time_stats.mlp_down_proj.median,time_stats.mlp_act.median,time_stats.add.median\n"
        "BF16,generic,generic,none,CUDA_EVENT,1,1,4096,32,32,11008,True,False,32768,1,1,1,1,1,1,1,1,1\n"
        "BF16,generic,generic,none,CUDA_EVENT,1,2,4096,32,32,11008,True,False,32768,2,2,2,2,2,2,2,2,2\n"
        "BF16,generic,generic,none,CUDA_EVENT,1,4,4096,32,32,11008,True,False,32768,4,4,4,4,4,4,4,4,4\n"
        "BF16,generic,generic,none,CUDA_EVENT,1,8,4096,32,32,11008,True,False,32768,8,8,8,8,8,8,8,8,8\n"
    ).encode("utf-8")


def _attention_csv_bytes() -> bytes:
    return (
        "profiling_precision,model_arch,model_architecture_profile,quant_signature,measurement_type,"
        "n_embd,n_q_head,n_kv_head,block_size,num_tensor_parallel_workers,batch_size,"
        "prefill_chunk_size,kv_cache_size,total_tokens,is_prefill,is_mixed_batch,is_true_mixed_batch,"
        "attention_backend,time_stats.attn_prefill.median,time_stats.attn_decode.median,"
        "time_stats.attn_kv_cache_save.median\n"
        "BF16,generic,generic,none,CUDA_EVENT,4096,32,32,16,1,1,16,0,16,True,False,False,FLASHINFER,1.556,0.0,0.1\n"
        "BF16,generic,generic,none,CUDA_EVENT,4096,32,32,16,1,1,32,0,32,True,False,False,FLASHINFER,3.124,0.0,0.1\n"
        "BF16,generic,generic,none,CUDA_EVENT,4096,32,32,16,1,1,16,64,64,True,False,False,FLASHINFER,3.860,0.0,0.1\n"
        "BF16,generic,generic,none,CUDA_EVENT,4096,32,32,16,1,2,8,16,16,True,False,False,FLASHINFER,1.412,0.0,0.1\n"
        "BF16,generic,generic,none,CUDA_EVENT,4096,32,32,16,1,1,0,16,16,False,False,False,FLASHINFER,0.0,0.41,0.1\n"
        "BF16,generic,generic,none,CUDA_EVENT,4096,32,32,16,1,1,0,32,32,False,False,False,FLASHINFER,0.0,0.57,0.1\n"
        "BF16,generic,generic,none,CUDA_EVENT,4096,32,32,16,1,2,0,64,64,False,False,False,FLASHINFER,0.0,0.94,0.1\n"
    ).encode("utf-8")


def _collectives_csv_bytes(op: str) -> bytes:
    return (
        f"profiling_precision,measurement_type,num_tokens,size,num_devices,time_stats.{op}.median\n"
        "BF16,CUDA_EVENT,1,1024,8,0.01\n"
        "BF16,CUDA_EVENT,2,2048,8,0.02\n"
        "BF16,CUDA_EVENT,4,4096,8,0.04\n"
        "BF16,CUDA_EVENT,8,8192,8,0.08\n"
    ).encode("utf-8")


class _ConcreteSklearnPredictor(SklearnExecutionTimePredictor):
    def _get_estimator(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(random_state=0)

    def _get_grid_search_params(self):
        return {"n_estimators": [2], "max_depth": [2], "min_samples_split": [2]}


def _copy_route2_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    rel = "v0.28.0/network/h800_dgx/nixl_summary.csv"
    repo_copy = tmp_path / "repo"
    allowlist_dest = repo_copy / "data" / "profiling" / "vllm" / HISTORICAL_ALLOWLIST_FILENAME
    allowlist_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ALLOWLIST_PATH, allowlist_dest)
    target = repo_copy / "data" / "profiling" / "vllm" / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "profiling" / "vllm" / rel, target)
    return repo_copy, allowlist_dest, target


def test_layer1_dataset_fingerprint_and_snapshot_policy_sidecar_invalidation(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    csv_bytes = _linear_csv_bytes()
    publish_test_generation(
        root,
        "linear_op",
        {"linear_op.csv": csv_bytes},
        generation_id="gen_a",
        vllm_version_label="v0.10.2",
        device_sku="h200",
        executed_provider="vllm_v0_10_fp8_linear",
        mirror_flat=True,
    )
    flat_csv = root / "linear_op.csv"
    policy_strict = AdmissionPolicy.strict(expected_vllm_version="v0.10.2")
    policy_extrap = AdmissionPolicy(
        expected_vllm_version="v0.10.2",
        allow_extrapolated=True,
    )

    # include_provenance=False retains raw SHA-256 even across policy changes.
    raw_sha = file_sha256(flat_csv)
    assert dataset_fingerprint(flat_csv, policy=policy_strict, producer_family="linear_op") == raw_sha
    assert dataset_fingerprint(flat_csv, policy=policy_extrap, producer_family="linear_op") == raw_sha

    # Policy-only change alters policy_digest, snapshot_digest, and provenance_dataset_fingerprint.
    snap_a = build_run_admission_snapshot([(flat_csv, "linear_op")], policy=policy_strict, vllm_version_label="v0.10.2")
    snap_policy = build_run_admission_snapshot([(flat_csv, "linear_op")], policy=policy_extrap, vllm_version_label="v0.10.2")
    assert policy_strict.policy_digest() != policy_extrap.policy_digest()
    assert snap_a.snapshot_digest != snap_policy.snapshot_digest

    fp_a = provenance_dataset_fingerprint(flat_csv, policy=policy_strict, snapshot=snap_a, producer_family="linear_op")
    fp_policy = dataset_fingerprint(
        flat_csv,
        policy=policy_extrap,
        snapshot=snap_policy,
        producer_family="linear_op",
        include_provenance=True,
    )
    assert fp_a != fp_policy

    # Re-publish IDENTICAL CSV bytes with different provenance / generation_id -> fingerprint changes.
    root_b = tmp_path / "staged_b"
    publish_test_generation(
        root_b,
        "linear_op",
        {"linear_op.csv": csv_bytes},
        generation_id="gen_b",
        vllm_version_label="v0.10.2",
        device_sku="h200",
        executed_provider="vllm_cutlass_fp8",
        mirror_flat=True,
    )
    snap_b = build_run_admission_snapshot([(root_b / "linear_op.csv", "linear_op")], policy=policy_strict, vllm_version_label="v0.10.2")
    fp_b = provenance_dataset_fingerprint(root_b / "linear_op.csv", policy=policy_strict, snapshot=snap_b, producer_family="linear_op")
    assert fp_b != fp_a

    # Route 2 sibling <stem>_provenance.json sidecar edit with FIXED CSV bytes changes AdmittedInput & snapshot_digest.
    repo_copy, allowlist_copy, summary_copy = _copy_route2_fixture(tmp_path)
    r2_policy = AdmissionPolicy.strict(
        expected_vllm_version="v0.28.0",
        repo_root=repo_copy,
        allowlist_path=allowlist_copy,
    )
    sidecar = summary_copy.with_name("nixl_summary_provenance.json")
    sidecar.write_text('{"build_variant": "base", "table": "nixl_summary.csv"}\n', encoding="utf-8")
    adm_r2_1 = admit_path(summary_copy, policy=r2_policy)
    assert adm_r2_1.executed_provider == "unknown_historical"
    assert adm_r2_1.build_variant == "base"
    assert adm_r2_1.sidecar_path == sidecar
    fp_r2_1 = provenance_dataset_fingerprint(summary_copy, policy=r2_policy)

    sidecar.write_text('{"build_variant": "base", "table": "nixl_summary.csv", "note": "updated"}\n', encoding="utf-8")
    adm_r2_2 = admit_path(summary_copy, policy=r2_policy)
    fp_r2_2 = provenance_dataset_fingerprint(summary_copy, policy=r2_policy)
    assert adm_r2_2.sha256 == adm_r2_1.sha256
    assert adm_r2_2.sidecar_sha256 != adm_r2_1.sidecar_sha256
    assert fp_r2_2 != fp_r2_1

    # External qualified receipt (.admission.json) edit with fixed JSON payload changes sidecar_sha256.
    ext_json = tmp_path / "proposer_profile.json"
    ext_json.write_text('{"entries": []}\n', encoding="utf-8")
    receipt_path = write_external_qualified_receipt(
        ext_json,
        artifact_kind="proposer_profile",
        vllm_version_label="v0.28.0",
        device_sku="h800",
    )
    adm_ext_1 = admit_path(ext_json, expected_artifact_kind="proposer_profile")
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    payload["executed_provider"] = "external_verified_v2"
    receipt_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    adm_ext_2 = admit_path(ext_json, expected_artifact_kind="proposer_profile")
    assert adm_ext_2.sha256 == adm_ext_1.sha256
    assert adm_ext_2.sidecar_sha256 != adm_ext_1.sidecar_sha256


def test_layer2_registry_model_hash_invalidates_both_branches_and_preserves_legacy() -> None:
    frame = pd.DataFrame({
        "work": [1.0, 2.0, 4.0, 8.0],
        "time": [2.0, 4.0, 5.0, 12.0],
        "profiling_precision": "FP16",
        "measurement_type": "cuda_event",
    })
    config = RandomForrestExecutionTimePredictorConfig()
    args = ("moe_grouped_gemm", frame, config, "FP16", MeasurementType.CUDA_EVENT)

    assert PredictionModelRegistry._get_model_hash(*args) == "727af38d"
    assert (
        PredictionModelRegistry._get_model_hash(*args, provenance_cache_identity="prov-a")
        != "727af38d"
    )
    assert (
        PredictionModelRegistry._get_model_hash(*args, provenance_cache_identity="prov-a")
        != PredictionModelRegistry._get_model_hash(*args, provenance_cache_identity="prov-b")
    )

    fit = (["work"], "time", {"one": {"work": 1.0}}, 0)
    legacy_per_unit = PredictionModelRegistry._get_model_hash(*args, per_unit_time_fit=fit)
    prov_a_per_unit = PredictionModelRegistry._get_model_hash(
        *args, per_unit_time_fit=fit, provenance_cache_identity="prov-a"
    )
    prov_b_per_unit = PredictionModelRegistry._get_model_hash(
        *args, per_unit_time_fit=fit, provenance_cache_identity="prov-b"
    )
    assert prov_a_per_unit != legacy_per_unit
    assert prov_a_per_unit != prov_b_per_unit


def test_layer3_sklearn_base_trainer_vidur_hashes_and_atomic_fault_injection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. BaseTrainer preserves legacy "040e67d0" without explicit policy/snapshot,
    #    and invalidates both branches when provenance context changes with fixed CSV bytes.
    bare = AttentionTrainer(
        "operator.csv",
        str(tmp_path / "bare"),
        "llama2_7b_dense_example",
        "h800",
        k_fold_cv_splits=5,
        num_training_job_threads=1,
        num_estimators=[3, 5],
        max_depth=[1, 2],
        min_samples_split=[2],
    )
    frame = pd.DataFrame({
        "work": [1.0, 2.0, 4.0, 8.0],
        "time": [2.0, 4.0, 5.0, 12.0],
        "profiling_precision": "FP16",
        "measurement_type": "cuda_event",
    })
    bare.execution_time_predictor_config = RandomForrestExecutionTimePredictorConfig()
    bare._set_dataset_metadata(frame)
    assert bare._get_model_hash("moe_grouped_gemm", frame) == "040e67d0"

    prov_root = tmp_path / "trainer_staged"
    lin_bytes = _linear_csv_bytes()
    publish_test_generation(
        prov_root,
        "attention",
        {"attention.csv": lin_bytes},
        vllm_version_label="v0.10.2",
        device_sku="h800",
        mirror_flat=True,
    )
    csv_path = prov_root / "attention.csv"
    pol1 = AdmissionPolicy.strict(expected_vllm_version="v0.10.2")
    pol2 = AdmissionPolicy(expected_vllm_version="v0.10.2", allow_extrapolated=True)
    snap1 = build_run_admission_snapshot([(csv_path, "attention")], policy=pol1, vllm_version_label="v0.10.2")
    snap2 = build_run_admission_snapshot([(csv_path, "attention")], policy=pol2, vllm_version_label="v0.10.2")

    t1 = AttentionTrainer(
        str(csv_path), str(tmp_path / "t1"), "llama2_7b_dense_example", "h800",
        admission_policy=pol1, admission_snapshot=snap1,
    )
    t2 = AttentionTrainer(
        str(csv_path), str(tmp_path / "t2"), "llama2_7b_dense_example", "h800",
        admission_policy=pol2, admission_snapshot=snap2,
    )
    t1._set_dataset_metadata(frame)
    t2._set_dataset_metadata(frame)
    fit = (["work"], "time", {"one": {"work": 1.0}}, 0)
    assert t1._get_model_hash("moe_grouped_gemm", frame) != t2._get_model_hash("moe_grouped_gemm", frame)
    assert t1._get_model_hash("moe_grouped_gemm", frame, per_unit_time_fit=fit) != t2._get_model_hash(
        "moe_grouped_gemm", frame, per_unit_time_fit=fit
    )

    # Fault injection on BaseTrainer._store_model_in_cache -> atomic_pickle_dump leaves NO corrupt .pkl.
    def failing_pickle_dump(_value, stream, protocol=None):
        stream.write(b"partial-corrupt")
        stream.flush()
        raise RuntimeError("simulated crash during pickle dump")

    monkeypatch.setattr(cache_io.pickle, "dump", failing_pickle_dump)
    with pytest.raises(RuntimeError, match="simulated crash"):
        t1._store_model_in_cache("broken_op", "abc12345", {"k": "v"})
    assert not (tmp_path / "t1" / "broken_op_abc12345.pkl").exists()
    assert list((tmp_path / "t1").glob("*.tmp")) == []
    monkeypatch.undo()

    # Verify atomic_pickle_dump directly also cleans up on crash and preserves existing file.
    target_pkl = tmp_path / "t1" / "existing.pkl"
    atomic_pickle_dump({"ok": 1}, target_pkl)
    monkeypatch.setattr(cache_io.pickle, "dump", failing_pickle_dump)
    with pytest.raises(RuntimeError, match="simulated crash"):
        atomic_pickle_dump({"ok": 2}, target_pkl)
    monkeypatch.undo()
    assert pickle.loads(target_pkl.read_bytes()) == {"ok": 1}

    # 2. SklearnExecutionTimePredictor model + prediction cache hashes invalidate on fixed CSV bytes.
    lin_root = tmp_path / "sk_lin"
    attn_root = tmp_path / "sk_attn"
    publish_test_generation(
        lin_root, "linear_op", {"linear_op.csv": lin_bytes},
        vllm_version_label="v0.10.2", device_sku="h200", mirror_flat=True,
    )
    publish_test_generation(
        attn_root, "attention", {"attention.csv": _attention_csv_bytes()},
        vllm_version_label="v0.10.2", device_sku="h200", mirror_flat=True,
    )
    replica = ReplicaConfig(
        model_name="meta-llama/Llama-2-7b-hf",
        device="h200",
        network_device="h200_dgx",
        attn_tensor_parallel_size=1,
        moe_tensor_parallel_size=1,
        num_pipeline_stages=1,
    )
    pred_cfg_1 = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=False,
        linear_op_input_file=str(lin_root / "linear_op.csv"),
        atten_input_file=str(attn_root / "attention.csv"),
        skip_cpu_overhead_modeling=True,
        num_estimators=[2],
        max_depth=[2],
        min_samples_split=[2],
        k_fold_cv_splits=2,
        num_training_job_threads=1,
    )
    pred_cfg_2 = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=False,
        linear_op_input_file=str(lin_root / "linear_op.csv"),
        atten_input_file=str(attn_root / "attention.csv"),
        skip_cpu_overhead_modeling=True,
        num_estimators=[2],
        max_depth=[2],
        min_samples_split=[2],
        k_fold_cv_splits=2,
        num_training_job_threads=1,
    )
    sched_cfg = VllmV1SchedulerConfig(num_blocks=32, block_size=16)
    metrics_cfg = MetricsConfig(cache_dir=str(tmp_path / "sk_cache"), output_dir=str(tmp_path / "sk_out"))

    snap_sk1 = build_run_admission_snapshot(
        [(lin_root / "linear_op.csv", "linear_op"), (attn_root / "attention.csv", "attention")],
        policy=pol1,
        vllm_version_label="v0.10.2",
    )
    snap_sk2 = build_run_admission_snapshot(
        [(lin_root / "linear_op.csv", "linear_op"), (attn_root / "attention.csv", "attention")],
        policy=pol2,
        vllm_version_label="v0.10.2",
    )
    pred_cfg_1._admission_policy = pol1
    pred_cfg_1._admission_snapshot = snap_sk1
    pred_cfg_2._admission_policy = pol2
    pred_cfg_2._admission_snapshot = snap_sk2
    sk1 = _ConcreteSklearnPredictor(
        pred_cfg_1, replica, sched_cfg, metrics_cfg,
        cluster_type=ClusterType.MONOLITHIC,
    )
    sk2 = _ConcreteSklearnPredictor(
        pred_cfg_2, replica, sched_cfg, metrics_cfg,
        cluster_type=ClusterType.MONOLITHIC,
    )
    dummy_df = pd.DataFrame({"num_tokens": [1, 2], "time_stats.mlp_up_proj.median": [1.0, 2.0]})
    dummy_model = SimpleNamespace(_frontier_model_hash="fixedmodelhash")
    assert sk1._get_model_hash("mlp_up_proj", dummy_df) != sk2._get_model_hash("mlp_up_proj", dummy_df)
    assert sk1._get_prediction_cache_hash("mlp_up_proj", dummy_model) != sk2._get_prediction_cache_hash(
        "mlp_up_proj", dummy_model
    )

    # 3. VidurCCBackend model + prediction cache hashes invalidate on fixed CSV bytes & write atomically.
    v_ar_root = tmp_path / "vidur_ar"
    v_sr_root = tmp_path / "vidur_sr"
    publish_test_generation(
        v_ar_root, "collectives", {"all_reduce.csv": _collectives_csv_bytes("all_reduce")},
        vllm_version_label="v0.10.2", device_sku="h200", mirror_flat=True,
    )
    publish_test_generation(
        v_sr_root, "collectives", {"send_recv.csv": _collectives_csv_bytes("send_recv")},
        vllm_version_label="v0.10.2", device_sku="h200", mirror_flat=True,
    )
    v_cfg = VidurCCBackendConfig(
        all_reduce_input_file=str(v_ar_root / "all_reduce.csv"),
        send_recv_input_file=str(v_sr_root / "send_recv.csv"),
        cache_dir=str(tmp_path / "vidur_cache"),
        k_fold_cv_splits=2,
        num_training_job_threads=1,
    )
    v_snap1 = build_run_admission_snapshot(
        [(v_ar_root / "all_reduce.csv", "collectives"), (v_sr_root / "send_recv.csv", "collectives")],
        policy=pol1,
        vllm_version_label="v0.10.2",
    )
    v_snap2 = build_run_admission_snapshot(
        [(v_ar_root / "all_reduce.csv", "collectives"), (v_sr_root / "send_recv.csv", "collectives")],
        policy=pol2,
        vllm_version_label="v0.10.2",
    )
    v1 = VidurCCBackend(
        v_cfg, ClusterType.MONOLITHIC, "h200", "h200_dgx", 8,
        admission_policy=pol1, admission_snapshot=v_snap1,
    )
    v2 = VidurCCBackend(
        v_cfg, ClusterType.MONOLITHIC, "h200", "h200_dgx", 8,
        admission_policy=pol2, admission_snapshot=v_snap2,
    )
    assert v1._get_model_hash("all_reduce") != v2._get_model_hash("all_reduce")
    assert v1._get_prediction_cache_hash("all_reduce", dummy_model) != v2._get_prediction_cache_hash(
        "all_reduce", dummy_model
    )

    monkeypatch.setattr(cache_io.pickle, "dump", failing_pickle_dump)
    v1._store_model_in_cache("all_reduce", "vidurcrash1", dummy_model)
    v1._store_prediction_cache("all_reduce", "vidurcrash2", {(1,): 0.1})
    assert not (tmp_path / "vidur_cache" / "all_reduce_vidurcrash1.pkl").exists()
    assert not (tmp_path / "vidur_cache" / "all_reduce_vidurcrash2_predictions.pkl").exists()
    assert list((tmp_path / "vidur_cache").glob("*.tmp")) == []


def test_layer4_same_sku_distinct_staged_identical_bytes_do_not_collide(tmp_path: Path) -> None:
    lin_bytes = _linear_csv_bytes()
    attn_bytes = _attention_csv_bytes()

    p_lin = tmp_path / "p_lin"
    p_attn = tmp_path / "p_attn"
    d_lin = tmp_path / "d_lin"
    d_attn = tmp_path / "d_attn"
    for dir_p, fam, fname, payload, provider in (
        (p_lin, "linear_op", "linear_op.csv", lin_bytes, "vllm_v0_10_fp8_linear"),
        (p_attn, "attention", "attention.csv", attn_bytes, "standalone_flashinfer"),
        (d_lin, "linear_op", "linear_op.csv", lin_bytes, "vllm_v0_10_fp8_linear"),
        (d_attn, "attention", "attention.csv", attn_bytes, "standalone_flashinfer"),
    ):
        publish_test_generation(
            dir_p,
            fam,
            {fname: payload},
            vllm_version_label="v0.10.2",
            device_sku="h200",
            executed_provider=provider,
            mirror_flat=True,
        )

    pol = AdmissionPolicy.strict(expected_vllm_version="v0.10.2")
    snapshot = build_run_admission_snapshot(
        [
            (p_lin / "linear_op.csv", "linear_op"),
            (p_attn / "attention.csv", "attention"),
            (d_lin / "linear_op.csv", "linear_op"),
            (d_attn / "attention.csv", "attention"),
        ],
        policy=pol,
        vllm_version_label="v0.10.2",
    )

    def _cluster(role: ClusterType, lin_p: Path, attn_p: Path) -> ClusterConfig:
        replica = ReplicaConfig(
            model_name="meta-llama/Llama-2-7b-hf",
            device="h200",
            network_device="h200_dgx",
            attn_tensor_parallel_size=1,
            moe_tensor_parallel_size=1,
            num_pipeline_stages=1,
        )
        pred_cfg = RandomForrestExecutionTimePredictorConfig(
            enable_dummy_mode=False,
            linear_op_input_file=str(lin_p),
            atten_input_file=str(attn_p),
            skip_cpu_overhead_modeling=True,
            num_estimators=[2],
            max_depth=[2],
            min_samples_split=[2],
            k_fold_cv_splits=2,
            num_training_job_threads=1,
        )
        sched = VllmV1SchedulerConfig(num_blocks=32, block_size=16)
        return ClusterConfig(
            cluster_type=role,
            num_replicas=1,
            replica_config=replica,
            replica_scheduler_config=sched,
            execution_time_predictor_config=pred_cfg,
        )

    clusters = {
        ClusterType.PREFILL: _cluster(ClusterType.PREFILL, p_lin / "linear_op.csv", p_attn / "attention.csv"),
        ClusterType.DECODE: _cluster(ClusterType.DECODE, d_lin / "linear_op.csv", d_attn / "attention.csv"),
    }
    manager = ExecutionTimePredictionModelManager(
        clusters,
        MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "out")),
        admission_policy=pol,
        admission_snapshot=snapshot,
    )
    p_eager = manager.get_models_for_cluster(ClusterType.PREFILL)["eager"]
    d_eager = manager.get_models_for_cluster(ClusterType.DECODE)["eager"]

    assert p_eager["mlp_up_proj"] is not d_eager["mlp_up_proj"]
    assert p_eager["mlp_up_proj"]._frontier_model_hash != d_eager["mlp_up_proj"]._frontier_model_hash
    assert p_eager["attn_pre_proj"]._frontier_model_hash != d_eager["attn_pre_proj"]._frontier_model_hash
    assert p_eager["attn_prefill"]._frontier_model_hash != d_eager["attn_prefill"]._frontier_model_hash
    assert p_eager["attn_decode"]._frontier_model_hash != d_eager["attn_decode"]._frontier_model_hash
