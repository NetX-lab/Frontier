from pathlib import Path

from frontier.config.release_guards import (
    AICONFIGURATOR_BACKEND_RELEASE_ERROR,
    PD_AF_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
    PD_AF_PREFIX_CACHING_RELEASE_ERROR,
    PD_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
)
from ui.studio.server.guards import validate_config
from ui.studio.server.presets import build_cli_args, load_presets
from ui.studio.server.schema import get_studio_schema


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_schema_reflects_flat_dataclass_and_validates_ui_hints():
    schema = get_studio_schema()
    assert schema["total_fields"] > 600
    assert len(schema["groups"]) == 5

    all_field_names = set(schema["fields"].keys())
    for group in schema["groups"]:
        assert len(group["fields"]) > 0
        for fname in group["fields"]:
            assert fname in all_field_names, f"ui_hints field '{fname}' missing in flat_dataclass"


def test_roofline_reports_unavailable_device_peaks_for_active_roles():
    result = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "execution_time_predictor_config_type": "roofline",
            "cluster_config_prefill_replica_config_device": "h800",
            "cluster_config_decode_replica_config_device": "h200",
        },
        REPO_ROOT,
    )
    assert [f["exists"] for f in result["profiling_files"]] == [True, False]
    assert any(
        w["code"] == "MISSING_ROOFLINE_RATES" and "h800" in w["message"]
        for w in result["warnings"]
    )


def test_release_guards_negative_suite_100_percent_interception():
    # 1. PDD parallel clusters blocked
    res = validate_config(
        {"sys_arch": "pd-disaggregation", "enable_parallel_clusters": True},
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any(PD_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR in e["message"] for e in res["errors"])
    assert res["locks"]["enable_parallel_clusters"]["value"] is False

    # 2. PD-AF parallel clusters blocked
    res = validate_config(
        {"sys_arch": "pd-af-disaggregation", "enable_parallel_clusters": True},
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any(PD_AF_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR in e["message"] for e in res["errors"])

    # 3. PD-AF prefix caching blocked
    res = validate_config(
        {
            "sys_arch": "pd-af-disaggregation",
            "enable_parallel_clusters": False,
            "vllm_v1_scheduler_config_enable_prefix_caching": True,
        },
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any(PD_AF_PREFIX_CACHING_RELEASE_ERROR in e["message"] for e in res["errors"])
    assert res["locks"]["vllm_v1_scheduler_config_enable_prefix_caching"]["value"] is False

    # 4. aiconfigurator cc backend blocked
    res = validate_config(
        {"sys_arch": "co-location", "cc_backend_config_type": "aiconfigurator"},
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any(AICONFIGURATOR_BACKEND_RELEASE_ERROR in e["message"] for e in res["errors"])

    # 5. Co-location shared-domain MoE invariant ATTN_TP == MOE_TP * MOE_EP
    res = validate_config(
        {
            "sys_arch": "co-location",
            "replica_config_total_expert_num": 8,
            "replica_config_attn_tensor_parallel_size": 4,
            "replica_config_moe_tensor_parallel_size": 2,
            "replica_config_moe_expert_parallel_size": 4,
        },
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any("ATTN_TP" in e["message"] for e in res["errors"])

    # 6. Chunked prefill disabled with non-zero threshold
    res = validate_config(
        {
            "sys_arch": "co-location",
            "vllm_v1_scheduler_config_enable_chunked_prefill": False,
            "vllm_v1_scheduler_config_long_prefill_token_threshold": 64,
        },
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any("long_prefill_token_threshold" in e["field"] for e in res["errors"])

    # 7. SpecDec + decode CUDA graph conflict
    res = validate_config(
        {
            "sys_arch": "co-location",
            "speculative_decoding_config_enabled": True,
            "decode_cuda_graph_mode": "full_decode_only",
            "allow_spec_decode_cuda_graph_diagnostic": False,
        },
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any("speculative" in e["message"].lower() for e in res["errors"])


def test_presets_loader_and_cli_round_trip():
    presets = load_presets(REPO_ROOT)
    assert len(presets) >= 20
    categories = {p["category"] for p in presets}
    assert {"co-location", "pdd", "pd-af-disagg"}.issubset(categories)

    moe_coloc = next(p for p in presets if p["id"] == "co-location/online/moe_model_basic_online")
    assert moe_coloc["params"]["sys_arch"] == "co-location"
    assert moe_coloc["params"]["replica_config_model_name"] == "Phi-tiny-MoE-instruct"

    validation = validate_config(moe_coloc["params"], REPO_ROOT)
    assert validation["valid"], validation["errors"]

    args = build_cli_args(moe_coloc["params"], get_studio_schema()["fields"])
    assert "--sys_arch" in args
    assert "co-location" in args
    assert "--random_forrest_execution_time_predictor_config_enable_dummy_mode" in args


def test_all_presets_including_wrappers_parse_non_empty_and_valid():
    presets = load_presets(REPO_ROOT)
    ids = [p["id"] for p in presets]
    # Top-level compatibility alias pdd/dense_model_basic duplicates pdd/offline/dense_model_basic
    assert "pdd/dense_model_basic" not in ids

    for p in presets:
        assert p["params"], f"Preset {p['id']} parsed to empty params"
        assert p["params"].get("sys_arch") in {
            "co-location",
            "pd-disaggregation",
            "pd-af-disaggregation",
        }, f"Preset {p['id']} missing valid sys_arch: {p['params']}"
        v = validate_config(p["params"], REPO_ROOT)
        assert v["valid"], f"Preset {p['id']} failed validation: {v['errors']}"

    dense_pdaf = next(p for p in presets if p["id"] == "pd-af-disagg/online/dense_model_basic_online")
    assert dense_pdaf["params"]["sys_arch"] == "pd-af-disaggregation"
    assert dense_pdaf["params"]["replica_config_model_name"] == "llama2_7b_dense_example"
    assert dense_pdaf["params"]["cluster_config_prefill_replica_config_total_expert_num"] == 1

    cg_pdaf = next(p for p in presets if p["id"] == "pd-af-disagg/online/moe_cuda_graph_online")
    assert cg_pdaf["params"]["sys_arch"] == "pd-af-disaggregation"
    assert cg_pdaf["params"].get("use_cuda_graph") is True

    # Regression: JSON default with nested braces in co-location moe_spec_dec must not truncate
    import json

    coloc_spec = next(p for p in presets if p["id"] == "co-location/online/moe_spec_dec_online")
    overhead = coloc_spec["params"]["speculative_decoding_config_proposer_overhead_ms_by_method"]
    parsed_overhead = json.loads(overhead) if isinstance(overhead, str) else overhead
    assert parsed_overhead["ngram"] == 0.0

    # Regression: unconditional CMD+=(...) blocks in PDD spec-dec & prefix-caching must be parsed
    pdd_spec = next(p for p in presets if p["id"] == "pdd/online/moe_spec_dec_online")
    assert pdd_spec["params"].get("speculative_decoding_config_enabled") is True
    assert pdd_spec["params"].get("speculative_decoding_config_method") == "ngram"

    pdd_prefix = next(p for p in presets if p["id"] == "pdd/online/moe_prefix_caching_online")
    assert pdd_prefix["params"].get("vllm_v1_scheduler_config_enable_prefix_caching") is True

    # Regression: PD-AF MoE EP uses cluster-prefixed chunked prefill flag
    pdaf_ep = next(p for p in presets if p["id"] == "pd-af-disagg/online/moe_model_ep_online")
    assert (
        pdaf_ep["params"].get(
            "cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill"
        )
        is True
    )


def test_guards_allow_attn_dp_moe_and_catch_pd_af_trace_and_nested_profiles():
    from frontier.config.release_guards import PD_AF_TRACE_REPLAY_DEFERRED_ERROR

    # Valid DPxPP MoE configuration (c6: ATTN_TP=2 * ATTN_DP=2 == MOE_TP=1 * MOE_EP=4)
    dp_ok = validate_config(
        {
            "sys_arch": "co-location",
            "replica_config_total_expert_num": 128,
            "replica_config_attn_tensor_parallel_size": 2,
            "replica_config_attn_dp": 2,
            "replica_config_moe_tensor_parallel_size": 1,
            "replica_config_moe_expert_parallel_size": 4,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert dp_ok["valid"], dp_ok["errors"]

    # PD-AF deferred trace replay fields must be intercepted
    trace_bad = validate_config(
        {
            "sys_arch": "pd-af-disaggregation",
            "enable_parallel_clusters": False,
            "vllm_v1_scheduler_config_enable_prefix_caching": False,
            "cluster_config_decode_attn_af_pipeline_num_micro_batch": 1,
            "cluster_config_decode_ffn_af_pipeline_num_micro_batch": 1,
            "replica_config_moe_routing_trace_path": "/tmp/routing.json",
        },
        REPO_ROOT,
    )
    assert not trace_bad["valid"]
    assert any(PD_AF_TRACE_REPLAY_DEFERRED_ERROR in e["message"] for e in trace_bad["errors"])

    # decode_attn aiconfigurator backend must also be intercepted
    da_aiconf = validate_config(
        {
            "sys_arch": "pd-af-disaggregation",
            "enable_parallel_clusters": False,
            "vllm_v1_scheduler_config_enable_prefix_caching": False,
            "cluster_config_decode_attn_af_pipeline_num_micro_batch": 1,
            "cluster_config_decode_ffn_af_pipeline_num_micro_batch": 1,
            "cluster_config_decode_attn_cc_backend_config_type": "aiconfigurator",
        },
        REPO_ROOT,
    )
    assert not da_aiconf["valid"]
    assert any(AICONFIGURATOR_BACKEND_RELEASE_ERROR in e["message"] for e in da_aiconf["errors"])

    # Versioned profiling lookup (data/profiling/vllm/v0.10.2/compute/h200/llama2_7b_dense_example/)
    prof_res = validate_config(
        {
            "sys_arch": "co-location",
            "vllm_version": "v0.10.2",
            "replica_config_device": "h200",
            "replica_config_model_name": "llama2_7b_dense_example",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": False,
        },
        REPO_ROOT,
    )
    assert any(
        f["kind"] == "compute"
        and f["exists"]
        and "data/profiling/vllm/v0.10.2/compute/h200/llama2_7b_dense_example/linear_op.csv"
        in f["path"].replace("\\", "/")
        for f in prof_res["profiling_files"]
    )
    # Unsupported fallback wording must never appear in profiling notes or warnings
    assert not any("fallback" in f["note"].lower() for f in prof_res["profiling_files"])
    assert not any("fallback" in w["message"].lower() for w in prof_res["warnings"])

    # Roofline predictor skips compute-table checks and emits no missing-compute warning
    roofline_res = validate_config(
        {
            "sys_arch": "co-location",
            "vllm_version": "v0.10.2",
            "execution_time_predictor_config_type": "roofline",
            "replica_config_device": "h200",
            "replica_config_model_name": "nonexistent_roofline_model",
        },
        REPO_ROOT,
    )
    assert roofline_res["valid"], roofline_res["errors"]
    assert not any(f["kind"] == "compute" for f in roofline_res["profiling_files"])
    assert any(f["kind"] == "roofline" and f["exists"] for f in roofline_res["profiling_files"])
    assert not any(w["code"] == "MISSING_COMPUTE_PROFILES" for w in roofline_res["warnings"])


def _pd_af_base() -> dict:
    return {
        "sys_arch": "pd-af-disaggregation",
        "enable_parallel_clusters": False,
        "cluster_config_prefill_cluster_num_replicas": 1,
        "cluster_config_decode_attn_cluster_num_replicas": 1,
        "cluster_config_decode_ffn_cluster_num_replicas": 1,
        "vllm_v1_scheduler_config_enable_prefix_caching": False,
        "cluster_config_decode_attn_af_pipeline_num_micro_batch": 1,
        "cluster_config_decode_ffn_af_pipeline_num_micro_batch": 1,
        "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
    }


def test_role_layout_locks_and_replica_ownership():
    af = _pd_af_base()
    expected = {
        "cluster_config_decode_attn_replica_config_num_pipeline_stages": 1,
        "cluster_config_decode_ffn_replica_config_num_pipeline_stages": 1,
        "replica_config_attn_dp": 1,
        "cluster_scheduler_config_type": "round_robin",
    }
    validation = validate_config(af, REPO_ROOT)
    for key, value in expected.items():
        assert validation["locks"][key]["value"] == value
    invalid = {**af, **dict.fromkeys(expected, 2),
               "cluster_config_decode_ffn_af_pipeline_num_micro_batch": 2,
               "cluster_config_decode_cluster_num_replicas": 1,
               "cluster_config_prefill_cluster_num_replicas": 0,
               "replica_scheduler_config_type": "vllm_v1"}
    errors = validate_config(invalid, REPO_ROOT)["errors"]
    assert {e["field"] for e in errors if e["code"] == "FIXED_TOPOLOGY"} == set(expected)
    assert {"AF_MICRO_BATCH_MISMATCH", "REPLICA_COUNT", "INACTIVE_ROLE",
            "DECODE_ATTN_MICRO_BATCH_SIZE"} <= {e["code"] for e in errors}
    pdd = {"sys_arch": "pd-disaggregation", "replica_config_attn_dp": 2}
    assert validate_config(pdd, REPO_ROOT)["locks"]["replica_config_attn_dp"]["value"] == 1
    pdd["replica_config_model_name"] = "Phi-tiny-MoE-instruct"
    result = validate_config(pdd, REPO_ROOT)
    assert result["model_is_moe"] and "replica_config_attn_dp" not in result["locks"]

    # Explicit total_expert_num > 1 marks custom models as MoE so PDD does not lock attn_dp.
    custom_moe = {
        "sys_arch": "pd-disaggregation",
        "replica_config_model_name": "custom-moe-model",
        "replica_config_total_expert_num": 8,
        "replica_config_attn_dp": 2,
    }
    custom_result = validate_config(custom_moe, REPO_ROOT)
    assert custom_result["model_is_moe"] and "replica_config_attn_dp" not in custom_result["locks"]

    # Explicit None on PD-AF microbatch/scheduler keys must still fall back cleanly.
    af_fallback_missing = {
        **af,
        "cluster_config_decode_attn_micro_batch_size": None,
        "cluster_config_decode_attn_replica_scheduler_config_type": None,
        "replica_scheduler_config_type": "vllm_v1",
    }
    fallback_errors = validate_config(af_fallback_missing, REPO_ROOT)["errors"]
    assert any(e["code"] == "DECODE_ATTN_MICRO_BATCH_SIZE" for e in fallback_errors)

    af_fallback_cap = {
        **af_fallback_missing,
        "cluster_config_decode_attn_replica_scheduler_config_batch_size_cap": 8,
    }
    cap_errors = validate_config(af_fallback_cap, REPO_ROOT)["errors"]
    assert not any(e["code"] == "DECODE_ATTN_MICRO_BATCH_SIZE" for e in cap_errors)


def test_cuda_graph_flag_split_guards_and_pd_af_lock():
    # PD-AF + use_cuda_graph is the supported path and locks decode mode to none.
    ok = validate_config(
        {**_pd_af_base(), "use_cuda_graph": True, "decode_cuda_graph_mode": "none"},
        REPO_ROOT,
    )
    assert ok["valid"], ok["errors"]
    lock = ok["locks"]["decode_cuda_graph_mode"]
    assert lock["value"] == "none"
    assert lock["reason"] == (
        "decode_cuda_graph_mode is only supported in co-location and "
        "pd-disaggregation; use use_cuda_graph for PD-AF."
    )

    # The lock is applied for every PD-AF config, including ones that fail other guards.
    locked = validate_config({"sys_arch": "pd-af-disaggregation"}, REPO_ROOT)
    assert locked["locks"]["decode_cuda_graph_mode"]["value"] == "none"

    conflict = validate_config(
        {
            **_pd_af_base(),
            "use_cuda_graph": True,
            "decode_cuda_graph_mode": "full_decode_only",
        },
        REPO_ROOT,
    )
    conflict_codes = {e["code"]: e for e in conflict["errors"]}
    assert "CUDA_GRAPH_MODE_CONFLICT" in conflict_codes
    assert conflict_codes["CUDA_GRAPH_MODE_CONFLICT"]["field"] == "decode_cuda_graph_mode"
    assert "use_cuda_graph=True" in conflict_codes["CUDA_GRAPH_MODE_CONFLICT"]["message"]
    assert "DECODE_CUDA_GRAPH_ARCH_UNSUPPORTED" in conflict_codes
    assert conflict_codes["DECODE_CUDA_GRAPH_ARCH_UNSUPPORTED"]["field"] == "decode_cuda_graph_mode"
    assert "CUDA_GRAPH_ARCH_UNSUPPORTED" not in conflict_codes

    coloc_graph = validate_config(
        {
            "sys_arch": "co-location",
            "use_cuda_graph": True,
            "decode_cuda_graph_mode": "none",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    arch_err = next(e for e in coloc_graph["errors"] if e["code"] == "CUDA_GRAPH_ARCH_UNSUPPORTED")
    assert arch_err["field"] == "use_cuda_graph"
    assert "pd-af-disaggregation" in arch_err["message"]
    assert "decode_cuda_graph_mode" not in coloc_graph["locks"]

    pdaf_decode_mode = validate_config(
        {**_pd_af_base(), "use_cuda_graph": False, "decode_cuda_graph_mode": "piecewise"},
        REPO_ROOT,
    )
    decode_err = next(
        e for e in pdaf_decode_mode["errors"] if e["code"] == "DECODE_CUDA_GRAPH_ARCH_UNSUPPORTED"
    )
    assert decode_err["field"] == "decode_cuda_graph_mode"
    assert "co-location" in decode_err["message"]
    assert "pd-disaggregation" in decode_err["message"]

    both_flags_on_coloc = validate_config(
        {
            "sys_arch": "co-location",
            "use_cuda_graph": True,
            "decode_cuda_graph_mode": "piecewise",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    both_codes = {e["code"] for e in both_flags_on_coloc["errors"]}
    assert "CUDA_GRAPH_MODE_CONFLICT" in both_codes
    assert "CUDA_GRAPH_ARCH_UNSUPPORTED" in both_codes
    assert "DECODE_CUDA_GRAPH_ARCH_UNSUPPORTED" not in both_codes

    coloc_decode = validate_config(
        {
            "sys_arch": "co-location",
            "use_cuda_graph": False,
            "decode_cuda_graph_mode": "full_decode_only",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert coloc_decode["valid"], coloc_decode["errors"]

    pdd_decode = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "use_cuda_graph": False,
            "decode_cuda_graph_mode": "piecewise",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert pdd_decode["valid"], pdd_decode["errors"]
    assert "decode_cuda_graph_mode" not in pdd_decode["locks"]


def test_profiling_falls_back_to_disaggregated_model_and_device():
    cases = [
        {
            "cluster_config_prefill_replica_config_device": "h200",
            "cluster_config_prefill_replica_config_model_name": "llama2_7b_dense_example",
            "expect": "llama2_7b_dense_example",
        },
        {
            "cluster_config_decode_replica_config_device": "h200",
            "cluster_config_decode_replica_config_model_name": "llama2_7b_dense_example",
            "expect": "llama2_7b_dense_example",
        },
        {
            "cluster_config_decode_attn_replica_config_device": "h200",
            "cluster_config_decode_attn_replica_config_model_name": "Qwen3-30B-A3B-tiny",
            "expect": "Qwen3-30B-A3B-tiny",
        },
        {
            "cluster_config_decode_ffn_replica_config_device": "h200",
            "cluster_config_decode_ffn_replica_config_model_name": "Qwen3-235B-A22B",
            "expect": "Qwen3-235B-A22B",
        },
        {
            "replica_config_model_name": "   ",
            "replica_config_device": "",
            "cluster_config_decode_ffn_replica_config_device": "h200",
            "cluster_config_decode_ffn_replica_config_model_name": "Qwen3-30B-A3B-tiny",
            "expect": "Qwen3-30B-A3B-tiny",
        },
    ]
    for case in cases:
        expect = case.pop("expect")
        res = validate_config(
            {
                "sys_arch": "co-location",
                "random_forrest_execution_time_predictor_config_enable_dummy_mode": False,
                **case,
            },
            REPO_ROOT,
        )
        found = [f for f in res["profiling_files"] if f["kind"] == "compute" and f["exists"]]
        assert found, f"expected profiling CSVs for {case}"
        assert any(expect in f["path"] and "/h200/" in f["path"].replace("\\", "/") for f in found)

    # An explicit monolithic model name must win over a disaggregated fallback.
    shadowed = validate_config(
        {
            "sys_arch": "co-location",
            "replica_config_device": "h200",
            "replica_config_model_name": "does-not-exist",
            "cluster_config_decode_replica_config_model_name": "llama2_7b_dense_example",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": False,
        },
        REPO_ROOT,
    )
    assert not any(
        f["kind"] == "compute" and f["exists"] for f in shadowed["profiling_files"]
    )


def test_pd_af_guard_requires_af_pipeline_micro_batches():
    res = validate_config(
        {
            "sys_arch": "pd-af-disaggregation",
            "enable_parallel_clusters": False,
            "vllm_v1_scheduler_config_enable_prefix_caching": False,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any("af_pipeline_num_micro_batch" in e["field"] for e in res["errors"])

    ok = validate_config(
        {
            "sys_arch": "pd-af-disaggregation",
            "enable_parallel_clusters": False,
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_attn_cluster_num_replicas": 1,
            "cluster_config_decode_ffn_cluster_num_replicas": 1,
            "vllm_v1_scheduler_config_enable_prefix_caching": False,
            "cluster_config_decode_attn_af_pipeline_num_micro_batch": 1,
            "cluster_config_decode_ffn_af_pipeline_num_micro_batch": 1,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert ok["valid"], ok["errors"]


def test_guards_reject_traversal_run_id_and_unknown_fields():
    bad_run_id = validate_config(
        {
            "sys_arch": "co-location",
            "metrics_config_run_id": "../../etc/evil",
        },
        REPO_ROOT,
    )
    assert not bad_run_id["valid"]
    assert any(
        e["code"] == "INVALID_RUN_ID" and e["field"] == "metrics_config_run_id"
        for e in bad_run_id["errors"]
    )

    bad_slash = validate_config(
        {
            "sys_arch": "co-location",
            "metrics_config_run_id": "nested/run",
        },
        REPO_ROOT,
    )
    assert not bad_slash["valid"]
    assert any(e["code"] == "INVALID_RUN_ID" for e in bad_slash["errors"])

    unknown = validate_config(
        {
            "sys_arch": "co-location",
            "bogus_unknown_flag": 123,
        },
        REPO_ROOT,
    )
    assert not unknown["valid"]
    assert any(
        e["code"] == "UNKNOWN_CONFIG_FIELD" and e["field"] == "bogus_unknown_flag"
        for e in unknown["errors"]
    )
    assert "--bogus_unknown_flag" not in unknown["cli_args"]



def test_disaggregated_profiling_checks_every_distinct_role():
    for arch, roles in (
        ("pd-disaggregation", ["prefill", "decode"]),
        ("pd-af-disaggregation", ["prefill", "decode_attn", "decode_ffn"]),
    ):
        params = {
            "sys_arch": arch,
            "vllm_version": "v0.10.2",
            "replica_config_device": "a100",
            "replica_config_model_name": "unused",
            "enable_parallel_clusters": False,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": False,
        }
        for role in roles:
            prefix = f"cluster_config_{role}_replica_config_"
            params[prefix + "device"] = "h800" if role == roles[-1] else "h200"
            params[prefix + "model_name"] = "llama2_7b_dense_example"
        checks = validate_config(params, REPO_ROOT)["profiling_files"]
        paths = [f["path"] for f in checks if f["kind"] == "compute"]
        assert len(paths) == len(set(paths))
        assert all("unused" not in path for path in paths)
        for device in ("h200", "h800"):
            assert any(f"/v0.10.2/compute/{device}/llama2_7b_dense_example/" in p for p in paths)


def test_guards_block_forbidden_server_overrides_and_external_paths():
    """P0-1: Disallow HTTP overrides of cache/checkpoint/build/log/repo paths & confine input paths."""
    forbidden_cases = [
        {"sequential_checkpoint_raw_snapshot_path": "/tmp/snap.pkl"},
        {"sequential_checkpoint_expected_session_ids_file": "/tmp/sessions.txt"},
        {"cluster_event_log_dir": "/tmp/evil_logs"},
        {"metrics_config_cache_dir": "/tmp/evil_cache"},
        {"vidur_cc_backend_config_cache_dir": "/tmp/evil_cache"},
        {"collective_sim_cc_backend_config_runner_out_dir": "/tmp/evil_out"},
        {"collective_sim_cc_backend_config_runner_build": True},
        {"cluster_config_prefill_cc_backend_config_repo_root": "/tmp/evil_repo"},
    ]
    for override in forbidden_cases:
        res = validate_config({"sys_arch": "co-location", **override}, REPO_ROOT)
        assert not res["valid"], f"Expected rejection for {override}"
        assert any(e["code"] == "FORBIDDEN_CONFIG_OVERRIDE" for e in res["errors"]), res["errors"]

    # External input file paths must be confined under repo_root
    for path_override in (
        {"trace_request_generator_config_trace_file": "/etc/passwd"},
        {"trace_request_generator_config_trace_file": "../../etc/passwd"},
        {"random_forrest_execution_time_predictor_config_linear_op_input_file": "/etc/passwd"},
        {"vidur_cc_backend_config_profiling_data_dir": "/tmp/outside"},
        {"metrics_config_output_dir": "/tmp/outside_outputs"},
    ):
        res = validate_config({"sys_arch": "co-location", **path_override}, REPO_ROOT)
        assert not res["valid"], f"Expected PATH_OUTSIDE_REPO for {path_override}"
        assert any(e["code"] == "PATH_OUTSIDE_REPO" for e in res["errors"]), res["errors"]


def test_guards_and_cli_block_flag_injection_and_type_confusion():
    """P0-2: Reject list-injection on scalar fields, bool-for-int, and flag-like string operands."""
    import pytest

    schema_fields = get_studio_schema()["fields"]

    # List value on scalar string field attempting to inject --metrics_config_output_dir
    injected = {
        "sys_arch": "co-location",
        "replica_config_model_name": ["x", "--metrics_config_output_dir", "/tmp/pwned"],
    }
    res = validate_config(injected, REPO_ROOT)
    assert not res["valid"]
    assert any(e["code"] == "INVALID_CONFIG_TYPE" for e in res["errors"])
    assert "/tmp/pwned" not in res["cli_args"]
    with pytest.raises(ValueError):
        build_cli_args(injected, schema_fields)

    # Bool passed for integer field
    bool_int = {"sys_arch": "co-location", "cluster_config_num_replicas": True}
    res = validate_config(bool_int, REPO_ROOT)
    assert not res["valid"]
    assert any(e["code"] == "INVALID_CONFIG_TYPE" for e in res["errors"])
    with pytest.raises(ValueError):
        build_cli_args(bool_int, schema_fields)

    # Flag-like string operand on scalar string field
    flag_str = {"sys_arch": "co-location", "replica_config_model_name": "--evil_flag"}
    res = validate_config(flag_str, REPO_ROOT)
    assert not res["valid"]
    assert any(e["code"] == "INVALID_CONFIG_VALUE" for e in res["errors"])
    with pytest.raises(ValueError):
        build_cli_args(flag_str, schema_fields)

    # Flag-like string item inside an array field
    flag_arr = {"sys_arch": "co-location", "cudagraph_capture_sizes": ["--metrics_config_output_dir", "/tmp/x"]}
    res = validate_config(flag_arr, REPO_ROOT)
    assert not res["valid"]
    with pytest.raises(ValueError):
        build_cli_args(flag_arr, schema_fields)


def test_validate_blocks_file_existence_oracle_and_long_path_oserror():
    """P1-1: Never probe host files outside repo_root and never 500 on ENAMETOOLONG."""
    oracle = validate_config(
        {
            "sys_arch": "co-location",
            "replica_config_model_name": "../../../../../../etc",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": False,
        },
        REPO_ROOT,
    )
    assert not oracle["valid"]
    assert any(e["code"] == "PATH_OUTSIDE_REPO" for e in oracle["errors"])
    assert not any("/etc" in f["path"] and f["exists"] for f in oracle["profiling_files"])

    # >255-char path component causes ENAMETOOLONG on Linux; must return structured error, not OSError.
    long_name = "x" * 400
    long_res = validate_config(
        {
            "sys_arch": "co-location",
            "replica_config_model_name": long_name,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": False,
        },
        REPO_ROOT,
    )
    assert isinstance(long_res["errors"], list)
    assert not long_res["valid"]


def test_guards_catch_all_frontier_runtime_crash_invariants():
    """P1-9: Catch all reproduced Frontier runtime crashes during preflight validation."""
    # (a) Omitted enable_parallel_clusters on PDD and PD-AF (Frontier defaults True!)
    pdd_omitted = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not pdd_omitted["valid"]
    assert any(e["code"] == "PD_DISAGGREGATION_PARALLEL_CLUSTER" for e in pdd_omitted["errors"])

    # (b) Missing active-role num_replicas on PDD
    pdd_missing_rep = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not pdd_missing_rep["valid"]
    assert {e["field"] for e in pdd_missing_rep["errors"] if e["code"] == "REPLICA_COUNT"} == {
        "cluster_config_prefill_cluster_num_replicas",
        "cluster_config_decode_cluster_num_replicas",
    }

    # (c) v0.28.0 / step-5-preview + spec_decode + omitted decode_cuda_graph_mode (resolves full_and_piecewise)
    for ver in ("v0.28.0", "step-5-preview"):
        spec_res = validate_config(
            {
                "sys_arch": "co-location",
                "vllm_version": ver,
                "speculative_decoding_config_enabled": True,
                "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
            },
            REPO_ROOT,
        )
        assert not spec_res["valid"]
        assert any(e["code"] == "SPEC_DECODE_CUDA_GRAPH_CONFLICT" for e in spec_res["errors"])

    # (d) LightLLM requires block_size == 1 and PP == 1
    lightllm_bad = validate_config(
        {
            "sys_arch": "co-location",
            "replica_scheduler_config_type": "lightllm",
            "replica_config_num_pipeline_stages": 2,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    codes = {e["code"] for e in lightllm_bad["errors"]}
    assert {"LIGHTLLM_BLOCK_SIZE", "LIGHTLLM_PIPELINE_PARALLEL"} <= codes

    # (e) sglang outside co-location, and vllm_v1/sglang prefix caching + synthetic
    sglang_pdd = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "replica_scheduler_config_type": "sglang",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert any(e["code"] == "SGLANG_ARCH_UNSUPPORTED" for e in sglang_pdd["errors"])

    pc_synth = validate_config(
        {
            "sys_arch": "co-location",
            "replica_scheduler_config_type": "vllm_v1",
            "vllm_v1_scheduler_config_enable_prefix_caching": True,
            "request_generator_config_type": "synthetic",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert any(e["code"] == "PREFIX_CACHING_REQUIRES_TRACE" for e in pc_synth["errors"])

    # (f) Non-empty cudagraph_capture_sizes when both use_cuda_graph=False and decode_cuda_graph_mode="none"
    orphan_cg = validate_config(
        {
            "sys_arch": "co-location",
            "use_cuda_graph": False,
            "decode_cuda_graph_mode": "none",
            "cudagraph_capture_sizes": [8, 16],
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert any(e["code"] == "CUDA_GRAPH_CAPTURE_SIZES_WITHOUT_GRAPH" for e in orphan_cg["errors"])

    # (g) Invalid object / enum choice types
    bad_obj = validate_config(
        {
            "sys_arch": "co-location",
            "speculative_decoding_config_proposer_overhead_ms_by_method": "not-json",
            "replica_config_device": "nonexistent_gpu",
        },
        REPO_ROOT,
    )
    bad_codes = {e["code"] for e in bad_obj["errors"]}
    assert {"INVALID_CONFIG_TYPE", "INVALID_CHOICE"} <= bad_codes


def test_schema_and_preflight_reflect_post_main_cc_backends_devices_and_graph_modes():
    """P1-10: Dynamically reflect CCBackendType/DeviceSKUType/decode_cuda_graph_mode & CC preflight."""
    schema = get_studio_schema()["fields"]

    for cc_field in (
        "cc_backend_config_type",
        "cluster_config_prefill_cc_backend_config_type",
        "cluster_config_decode_cc_backend_config_type",
    ):
        choices = set(schema[cc_field]["choices"])
        assert {"analytical", "astra_sim_analytical", "collective_sim", "measured", "simai", "vidur"} <= choices
        assert "aiconfigurator" not in choices

    for dev_field in (
        "replica_config_device",
        "cluster_config_prefill_replica_config_device",
        "cluster_config_decode_ffn_replica_config_device",
    ):
        choices = set(schema[dev_field]["choices"])
        assert {"h20", "mi355x", "h200", "h800", "a100"} <= choices

    assert "full_and_piecewise" in schema["decode_cuda_graph_mode"]["choices"]

    # CC backend preflight runs even in dummy & roofline compute modes!
    simai_wrong_hw = validate_config(
        {
            "sys_arch": "co-location",
            "execution_time_predictor_config_type": "roofline",
            "cc_backend_config_type": "simai",
            "replica_config_device": "h200",
            "replica_config_network_device": "a100_pairwise_nvlink",
        },
        REPO_ROOT,
    )
    assert not simai_wrong_hw["valid"]
    assert any(e["code"] == "SIMAI_HARDWARE_UNSUPPORTED" for e in simai_wrong_hw["errors"])

    simai_h800_dummy = validate_config(
        {
            "sys_arch": "co-location",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
            "cc_backend_config_type": "simai",
            "replica_config_device": "h800",
            "replica_config_network_device": "h800_dgx",
        },
        REPO_ROOT,
    )
    assert any("SimAI_simulator" in f["path"] for f in simai_h800_dummy["profiling_files"])

    measured_dummy = validate_config(
        {
            "sys_arch": "co-location",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
            "cc_backend_config_type": "measured",
            "replica_config_network_device": "nonexistent_fabric",
        },
        REPO_ROOT,
    )
    assert any(f["kind"] == "network" and not f["exists"] for f in measured_dummy["profiling_files"])
    assert any(w["code"] == "MISSING_NETWORK_PROFILES" for w in measured_dummy["warnings"])


def test_moe_domain_handles_explicit_none_role_fields():
    """P1-14 backend: Explicit None on role keys must fall back cleanly to replica_config_*."""
    res = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "replica_config_total_expert_num": 8,
            "replica_config_attn_tensor_parallel_size": 4,
            "replica_config_attn_dp": 1,
            "replica_config_moe_tensor_parallel_size": 2,
            "replica_config_moe_expert_parallel_size": 4,
            "cluster_config_prefill_replica_config_total_expert_num": None,
            "cluster_config_prefill_replica_config_attn_tensor_parallel_size": None,
            "cluster_config_prefill_replica_config_moe_tensor_parallel_size": None,
            "cluster_config_prefill_replica_config_moe_expert_parallel_size": None,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any(e["code"] == "MOE_SHARED_DOMAIN_INVARIANT" for e in res["errors"])


def test_g2_p1_1_nixl_read_profile_containment_vllm_version_and_preflight():
    """G2-P1-1: nixl_read_profile must be contained under repo_root, rejected on v0.10.2, and preflighted on v0.28.0."""
    from ui.studio.server.guards import is_input_path_field

    assert is_input_path_field("measured_kv_cache_transfer_config_nixl_read_profile")

    escaped = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "vllm_version": "v0.28.0",
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "kv_cache_transfer_config_type": "measured",
            "measured_kv_cache_transfer_config_nixl_read_profile": "/etc/passwd",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not escaped["valid"]
    assert any(e["code"] == "PATH_OUTSIDE_REPO" for e in escaped["errors"])

    v010_nixl = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "vllm_version": "v0.10.2",
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "kv_cache_transfer_config_type": "measured",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not v010_nixl["valid"]
    assert any(e["code"] == "KV_CONNECTOR_UNSUPPORTED" for e in v010_nixl["errors"])

    v028_nixl = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "vllm_version": "v0.28.0",
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "kv_cache_transfer_config_type": "measured",
            "measured_kv_cache_transfer_config_nixl_read_profile": "data/profiling/vllm/{VLLM_VERSION}/network/nonexistent_nixl.json",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert v028_nixl["valid"], v028_nixl["errors"]
    assert any("nonexistent_nixl.json" in f["path"] and not f["exists"] for f in v028_nixl["profiling_files"])
    assert any(w["code"] == "MISSING_NETWORK_PROFILES" for w in v028_nixl["warnings"])


def test_g2_p1_2_cyclic_symlink_and_output_filename_length_nul_guards(tmp_path):
    """G2-P1-2: Cyclic symlinks raise ValueError (not RuntimeError), and output filenames/run_id reject NUL and >255 bytes."""
    import pytest
    from ui.studio.server.path_safety import resolve_contained_path

    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    with pytest.raises(ValueError):
        resolve_contained_path(loop_a, tmp_path)

    res_loop = validate_config(
        {
            "sys_arch": "co-location",
            "trace_request_generator_config_trace_file": "loop_a",
        },
        tmp_path,
    )
    assert not res_loop["valid"]
    assert any(e["code"] == "PATH_OUTSIDE_REPO" for e in res_loop["errors"])

    for bad_name in ("ok\x00evil.json", "a" * 260 + ".json"):
        res_out = validate_config(
            {
                "sys_arch": "co-location",
                "metrics_config_trace_output_file": bad_name,
                "performance_profiling_output_file": bad_name,
            },
            REPO_ROOT,
        )
        assert not res_out["valid"]
        out_fields = {e["field"] for e in res_out["errors"] if e["code"] == "INVALID_OUTPUT_FILENAME"}
        assert {"metrics_config_trace_output_file", "performance_profiling_output_file"} <= out_fields

    for bad_run_id in ("run\x00id", "r" * 260):
        res_run = validate_config(
            {"sys_arch": "co-location", "metrics_config_run_id": bad_run_id},
            REPO_ROOT,
        )
        assert not res_run["valid"]
        assert any(e["code"] == "INVALID_RUN_ID" for e in res_run["errors"])


def test_g2_p1_4_schema_callable_defaults_poly_choices_typed_arrays_and_list_bool_cli_roundtrip(
    monkeypatch,
):
    """G2-P1-4: Evaluate callable defaults, reflect poly choices, enforce typed arrays/objects, and parse List[bool] CLI."""
    import sys
    import pytest
    from frontier.config import SimulationConfig
    from frontier.config.flat_dataclass import create_flat_dataclass

    schema = get_studio_schema()["fields"]
    for name, meta in schema.items():
        default = meta["default"]
        if isinstance(default, str):
            assert not default.startswith("<function "), f"Unevaluated lambda default on {name}: {default}"
            assert not default.startswith("<class "), f"Unevaluated class default on {name}: {default}"

    assert schema["linear_regression_execution_time_predictor_config_polynomial_include_bias"]["default"] == [
        True,
        False,
    ]
    assert schema["speculative_decoding_config_proposer_overhead_ms_by_method"]["default"] == {}
    assert set(schema["execution_time_predictor_config_type"]["choices"]) == {
        "linear_regression",
        "random_forrest",
        "roofline",
    }
    assert set(schema["kv_cache_transfer_config_type"]["choices"]) == {"analytical", "measured"}

    # Reject string/int items in List[bool] and bad value types in Dict[str, float]
    bad_bool_arr = validate_config(
        {
            "sys_arch": "co-location",
            "linear_regression_execution_time_predictor_config_polynomial_include_bias": ["False"],
            "speculative_decoding_config_proposer_overhead_ms_by_method": {"mtp": "not-a-float"},
        },
        REPO_ROOT,
    )
    assert not bad_bool_arr["valid"]
    bad_fields = {e["field"] for e in bad_bool_arr["errors"] if e["code"] == "INVALID_CONFIG_TYPE"}
    assert {
        "linear_regression_execution_time_predictor_config_polynomial_include_bias",
        "speculative_decoding_config_proposer_overhead_ms_by_method",
    } <= bad_fields

    with pytest.raises(ValueError):
        build_cli_args(
            {"linear_regression_execution_time_predictor_config_polynomial_include_bias": ["False"]},
            schema,
        )

    # Round-trip [False] through build_cli_args -> flat_dataclass.create_from_cli_args()
    cli_args = build_cli_args(
        {"linear_regression_execution_time_predictor_config_polynomial_include_bias": [False]},
        schema,
    )
    assert cli_args == [
        "--linear_regression_execution_time_predictor_config_polynomial_include_bias",
        "false",
    ]
    flat_cls = create_flat_dataclass(SimulationConfig)
    monkeypatch.setattr(sys, "argv", ["frontier.main", *cli_args])
    parsed = flat_cls.create_from_cli_args()
    assert parsed.linear_regression_execution_time_predictor_config_polynomial_include_bias == [False]


def test_g2_p1_8_pdaf_thinking_mode_and_checkpoint_observer_guards():
    """G2-P1-8: Reject enable_thinking_mode under PD-AF and reject enable_sequential_checkpoint_observer in Studio."""
    pdaf_thinking = validate_config(
        {
            "sys_arch": "pd-af-disaggregation",
            "enable_parallel_clusters": False,
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_attn_cluster_num_replicas": 1,
            "cluster_config_decode_ffn_cluster_num_replicas": 1,
            "cluster_config_decode_attn_af_pipeline_num_micro_batch": 1,
            "cluster_config_decode_ffn_af_pipeline_num_micro_batch": 1,
            "cluster_config_decode_attn_micro_batch_size": 4,
            "cluster_scheduler_config_type": "round_robin",
            "enable_thinking_mode": True,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not pdaf_thinking["valid"]
    assert any(e["code"] == "PD_AF_THINKING_MODE_UNSUPPORTED" for e in pdaf_thinking["errors"])
    assert pdaf_thinking["locks"]["enable_thinking_mode"]["value"] is False

    observer_res = validate_config(
        {
            "sys_arch": "co-location",
            "enable_sequential_checkpoint_observer": True,
        },
        REPO_ROOT,
    )
    assert not observer_res["valid"]
    assert any(
        e["code"] == "FORBIDDEN_CONFIG_OVERRIDE"
        and e["field"] == "enable_sequential_checkpoint_observer"
        for e in observer_res["errors"]
    )


def test_g2_p1_9_role_cc_profiling_data_dir_inheritance_and_collective_sim_measured_preflight():
    """G2-P1-9: Role CC backends inherit base profiling_data_dir; collective_sim measured price_source preflights summary_csv_path."""
    inherited = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "cc_backend_config_type": "analytical",
            "analytical_cc_backend_config_profiling_data_dir": "data/custom_inherited_net",
            "cluster_config_decode_cc_backend_config_type": "measured",
            "replica_config_network_device": "h800_dgx",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert any(
        "data/custom_inherited_net/h800_dgx/summary.csv" in f["path"]
        for f in inherited["profiling_files"]
    )
    assert any(w["code"] == "MISSING_NETWORK_PROFILES" for w in inherited["warnings"])

    csim_measured = validate_config(
        {
            "sys_arch": "co-location",
            "cc_backend_config_type": "collective_sim",
            "collective_sim_cc_backend_config_single_server_price_source": "measured",
            "collective_sim_cc_backend_config_summary_csv_path": "data/profiling/vllm/{VLLM_VERSION}/network/nonexistent_csim/summary.csv",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert any(
        "nonexistent_csim/summary.csv" in f["path"] and not f["exists"]
        for f in csim_measured["profiling_files"]
    )
    assert any(w["code"] == "MISSING_NETWORK_PROFILES" for w in csim_measured["warnings"])


def test_r2_p1_7_nixl_unsupported_placeholder_returns_validation_error_not_500():
    """R2-P1-7: Unsupported template placeholder like {CLUSTER_TYPE} in nixl_read_profile returns INVALID_PATH."""
    res = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "vllm_version": "v0.28.0",
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "kv_cache_transfer_config_type": "measured",
            "measured_kv_cache_transfer_config_nixl_read_profile": "data/profiling/{CLUSTER_TYPE}/nixl_read_cost.json",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not res["valid"]
    assert any(
        e["code"] == "INVALID_PATH"
        and e["field"] == "measured_kv_cache_transfer_config_nixl_read_profile"
        for e in res["errors"]
    )


def test_r2_p1_8_measured_kv_connector_rejected_even_when_analytical_and_matches_cli(monkeypatch):
    """R2-P1-8: Reject measured_kv_cache_transfer_config_kv_connector!='nixl' unconditionally, matching flat_dataclass."""
    import sys
    import pytest
    from frontier.config import SimulationConfig
    from frontier.config.flat_dataclass import create_flat_dataclass

    schema = get_studio_schema()["fields"]
    assert schema["measured_kv_cache_transfer_config_kv_connector"]["choices"] == ["nixl"]

    bad = validate_config(
        {
            "sys_arch": "co-location",
            "kv_cache_transfer_config_type": "analytical",
            "measured_kv_cache_transfer_config_kv_connector": "none",
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert not bad["valid"]
    bad_codes = {
        e["code"]
        for e in bad["errors"]
        if e["field"] == "measured_kv_cache_transfer_config_kv_connector"
    }
    assert "KV_CONNECTOR_UNSUPPORTED" in bad_codes or "INVALID_CHOICE" in bad_codes

    # Verify Frontier CLI reconstruction indeed crashes if 'none' slips through
    flat_cls = create_flat_dataclass(SimulationConfig)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "frontier.main",
            "--kv_cache_transfer_config_type",
            "analytical",
            "--measured_kv_cache_transfer_config_kv_connector",
            "none",
        ],
    )
    with pytest.raises(ValueError, match="nixl"):
        flat_cls.create_from_cli_args().reconstruct_original_dataclass()


def test_r2_p1_12_tristate_model_is_moe_does_not_lock_dense_pdd_on_unresolved_partial_name():
    """R2-P1-12: Unresolved/partial model name returns model_is_moe=None and preserves PDD attn_dp."""
    partial = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "replica_config_model_name": "Qwen3-30B-A3B-typing-partial",
            "replica_config_attn_dp": 2,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert partial["model_is_moe"] is None
    assert "replica_config_attn_dp" not in partial["locks"]

    dense = validate_config(
        {
            "sys_arch": "pd-disaggregation",
            "enable_parallel_clusters": False,
            "cluster_config_prefill_cluster_num_replicas": 1,
            "cluster_config_decode_cluster_num_replicas": 1,
            "replica_config_model_name": "meta-llama/Llama-2-7b-hf",
            "replica_config_attn_dp": 2,
            "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
        },
        REPO_ROOT,
    )
    assert dense["model_is_moe"] is False
    assert dense["locks"]["replica_config_attn_dp"]["value"] == 1
    assert any(e["code"] == "FIXED_TOPOLOGY" for e in dense["errors"])


def test_r3_p1_5_explicit_blank_model_name_returns_unknown_moe_and_does_not_lock_dense_pdd():
    """R3-P1-5 / R4-P2-1: Clearing Model Name to '' must emit MODEL_NAME_REQUIRED with model_is_moe=None even with experts > 1."""
    for extra in ({}, {"replica_config_total_expert_num": 64}):
        blank = validate_config(
            {
                "sys_arch": "pd-disaggregation",
                "enable_parallel_clusters": False,
                "cluster_config_prefill_cluster_num_replicas": 1,
                "cluster_config_decode_cluster_num_replicas": 1,
                "replica_config_model_name": "",
                "replica_config_attn_dp": 2,
                "random_forrest_execution_time_predictor_config_enable_dummy_mode": True,
                **extra,
            },
            REPO_ROOT,
        )
        assert not blank["valid"]
        assert blank["model_is_moe"] is None
        assert "replica_config_attn_dp" not in blank["locks"]
        assert any(
            e["code"] == "MODEL_NAME_REQUIRED" and e["field"] == "replica_config_model_name"
            for e in blank["errors"]
        )
        assert not any(e["code"] == "FIXED_TOPOLOGY" for e in blank["errors"])
