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
            "use_cuda_graph": "true",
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
