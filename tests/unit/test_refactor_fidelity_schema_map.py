"""The step-2 schema map and data-move checks accept the move and nothing else.

``config.json`` comparisons across the step-2 data move go through
``MAIN_7FDAFCFB``: a baseline config is migrated into the new schema and then
compared leaf by leaf as before.  These tests check that the declared path
renames and the added ``vllm_version`` are accepted, and that any other key,
value or path still shows up as a difference.  The inventory and predictor
cache checks of ``compare_data_move.py`` are covered the same way.

Later ``main`` comparisons use the baseline written at the step-2 commit and
go through ``STEP2_F7CBE66B``, which holds the keys of the merged branches.

The reference comparisons of the two merged branches go through
``GLM_00D7E15A`` and ``STEP_EFAA67F0``.  Those maps also declare the two keys
the version table replaced with a variant, the PDD-only ``client_ttft``
column, the op-trace record key the Step merge adds, and the all-to-all
backend that the GLM configs now state in every replica config they write,
so the tests below cover an accepted variant value, a variant that does not
take effect, the column inside and outside its architecture, the record key
beside the run timestamp that every op trace opens with, and the backend
key in co-location and PDD configs.  ``STEP_EFAA67F0`` also retypes the KV
cache transfer config of a Step reference that read a measured NIXL table,
so the tests below check that retype and each way it can go wrong.

``START_F0AEDACB`` and ``STEP_148F771B`` hold the schema changes of the Step
port: async scheduling in place of the batch-queue capacity, the removed limit
of forwards in flight, the finish check and the collective scaling factors
that the version table now holds.  The tests below check each declared
migration, and that another value, another role, an extra key and a field
without an entry each fail.

The step-7 move of the branch data into their version directories is checked
by ``branch_data_move.py``: unchanged files through its path map, converted
files through their receipts, and the branch templates through the same rule.
"""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path

import pytest

from tests.unit.refactor_fidelity_fixtures import engine_step_defaults

from frontier.config.config import SimulationConfig
from frontier.config.flat_dataclass import create_flat_dataclass
from tests.e2e.refactor_fidelity.branch_data_move import (
    branch_move_findings,
    path_map,
    receipts,
    template_findings,
)
from tests.e2e.refactor_fidelity.compare import compare_artifact_directories
from tests.e2e.refactor_fidelity.compare_data_move import (
    cache_findings,
    data_move_findings,
    file_entry_findings,
)
from frontier.config.vllm_versions import VLLM_VERSIONS
from tests.e2e.refactor_fidelity.config_schema_maps import (
    CONFIG_SCHEMA_MAPS,
    GLM_00D7E15A,
    MAIN_7FDAFCFB,
    START_F0AEDACB,
    STEP2_F7CBE66B,
    NIXL_READ_RETYPE,
    STEP_148F771B,
    STEP_EFAA67F0,
    VLLM_V1_SCHEDULER_TYPES,
    ConfigSchemaMap,
    SchemaMapMismatch,
)


SMOKE_LINEAR_OP = "compute/rtx_pro_6000/qwen2_dense_test/linear_op.csv"


def _config(paths: str, **overrides) -> dict:
    """Return a config holding every template, with old or new paths."""

    templates = {
        entry.field: (entry.old if paths == "old" else entry.new) for entry in MAIN_7FDAFCFB.templates
    }
    config = {
        "cluster_config": {
            "cc_backend_config": {"profiling_data_dir": templates.pop("profiling_data_dir")},
            "execution_time_predictor_config": {**templates, "skip_cpu_overhead_modeling": paths == "old"},
            "replica_scheduler_config": {"name": "vllm_v1"},
        },
        "seed": 42,
    }
    if paths == "new":
        config["cluster_config"]["replica_scheduler_config"]["async_scheduling"] = False
        from frontier.config import RandomForrestExecutionTimePredictorConfig
        config["cluster_config"]["execution_time_predictor_config"].update(
            engine_step_defaults(), kernel_gap_input_file=RandomForrestExecutionTimePredictorConfig().kernel_gap_input_file)
        config["vllm_version"] = "v0.10.2"
    config.update(overrides)
    return config


def _compare(
    tmp_path: Path,
    baseline: dict,
    candidate: dict,
    schema_map: ConfigSchemaMap = MAIN_7FDAFCFB,
    baseline_files: dict[str, str] | None = None,
    candidate_files: dict[str, str] | None = None,
) -> list[dict]:
    for side, config, files in (
        ("baseline", baseline, baseline_files or {}),
        ("candidate", candidate, candidate_files or {}),
    ):
        (tmp_path / side).mkdir(parents=True)
        (tmp_path / side / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for name, text in files.items():
            (tmp_path / side / name).write_text(text, encoding="utf-8")
    differences = compare_artifact_directories(
        tmp_path / "baseline", tmp_path / "candidate", (), (), config_schema_map=schema_map,
    )
    return [difference.as_record() for difference in differences]


def _with_predictor_paths(config: dict, **paths: str) -> dict:
    config["cluster_config"]["execution_time_predictor_config"].update(paths)
    return config


def test_templates_and_the_added_version_are_accepted(tmp_path: Path) -> None:
    assert _compare(tmp_path, _config("old"), _config("new")) == []


def test_retired_attention_settings_only_migrate_at_their_reference_defaults() -> None:
    config = _with_predictor_paths(_config("old"), attention_prefill_batching_overhead_fraction=0.1,
                                   attention_decode_batching_overhead_fraction=0.1,
                                   attn_decode_in_mixed_calibration_scale=None)
    assert MAIN_7FDAFCFB.migrate(config) == _config("new")
    _with_predictor_paths(config, attn_decode_in_mixed_calibration_scale=1.5)
    with pytest.raises(SchemaMapMismatch, match="attn_decode_in_mixed_calibration_scale"):
        MAIN_7FDAFCFB.migrate(config)


def test_the_explicit_smoke_files_are_accepted(tmp_path: Path) -> None:
    baseline = _config("old")
    candidate = _config("new")
    for entry in MAIN_7FDAFCFB.files:
        baseline.setdefault("smoke_inputs", []).append({entry.field: entry.old})
        candidate.setdefault("smoke_inputs", []).append({entry.field: entry.new})

    assert _compare(tmp_path, baseline, candidate) == []


def test_an_unmapped_key_is_a_difference(tmp_path: Path) -> None:
    differences = _compare(tmp_path, _config("old"), _config("new", extra_option=1))

    assert [difference["detail"] for difference in differences] == ["/extra_option: missing in baseline"]


def test_a_different_version_is_a_difference(tmp_path: Path) -> None:
    differences = _compare(tmp_path, _config("old"), _config("new", vllm_version="v0.28.0"))

    assert [difference["detail"] for difference in differences] == ["/vllm_version: 'v0.10.2' != 'v0.28.0'"]


def test_an_expanded_template_is_a_difference(tmp_path: Path) -> None:
    candidate = _with_predictor_paths(
        _config("new"),
        linear_op_input_file="./data/profiling/vllm/v0.10.2/compute/{DEVICE}/{MODEL}/linear_op.csv",
    )

    differences = _compare(tmp_path, _config("old"), candidate)

    assert len(differences) == 1
    assert differences[0]["detail"].startswith("/cluster_config/execution_time_predictor_config/linear_op_input_file:")


def test_a_file_moved_to_another_path_is_a_difference(tmp_path: Path) -> None:
    baseline = _with_predictor_paths(_config("old"), linear_op_input_file=f"data/profiling/{SMOKE_LINEAR_OP}")
    candidate = _with_predictor_paths(
        _config("new"), linear_op_input_file=f"data/profiling/vllm/v0.28.0/{SMOKE_LINEAR_OP}",
    )

    assert len(_compare(tmp_path, baseline, candidate)) == 1


def test_a_file_without_a_map_entry_is_a_difference(tmp_path: Path) -> None:
    unmapped = "compute/h800/llama2_7b/linear_op.csv"
    baseline = _with_predictor_paths(_config("old"), linear_op_input_file=f"data/profiling/{unmapped}")
    candidate = _with_predictor_paths(
        _config("new"), linear_op_input_file=f"data/profiling/vllm/v0.10.2/{unmapped}",
    )

    assert len(_compare(tmp_path, baseline, candidate)) == 1


def test_a_reference_that_already_has_the_added_key_is_a_schema_map_finding(tmp_path: Path) -> None:
    differences = _compare(tmp_path, _config("old", vllm_version="v0.10.2"), _config("new"))

    assert [difference["kind"] for difference in differences] == ["schema_map"]


def test_flat_field_findings_report_extra_and_missing_fields() -> None:
    mapped = (
        MAIN_7FDAFCFB.source_flat_fields() - {entry.flat_field for entry in MAIN_7FDAFCFB.removed}
    ) | {entry.flat_field for entry in (*MAIN_7FDAFCFB.added, *MAIN_7FDAFCFB.unwritten)}
    dropped = sorted(MAIN_7FDAFCFB.source_flat_fields())[0]
    current = (mapped - {dropped}) | {"unmapped_field"}

    assert MAIN_7FDAFCFB.flat_field_findings(current) == [
        "unmapped_field: flat field without a map entry",
        f"{dropped}: mapped flat field is not in the current schema",
    ]
    assert MAIN_7FDAFCFB.flat_field_findings(mapped) == []


def _step2_config(**overrides) -> dict:
    config = {
        "cluster_config": {
            "replica_config": {"model_name": "meta-llama/Llama-2-7b-hf"},
            "execution_time_predictor_config": {"name": "random_forrest", "skip_cpu_overhead_modeling": True},
            "replica_scheduler_config": {"name": "vllm_v1"},
        },
        "kv_cache_transfer_config": {"name": "analytical", "network_latency_ms": 0.1},
        "vllm_version": "v0.10.2",
    }
    config.update(overrides)
    return config


def _merged_config(**overrides) -> dict:
    config = _step2_config(request_ingress_delay_ms=0.0, **overrides)
    config["cluster_config"]["execution_time_predictor_config"].update(engine_step_defaults(), skip_cpu_overhead_modeling=False)
    config["cluster_config"]["replica_scheduler_config"]["async_scheduling"] = False
    config["kv_cache_transfer_config"].update(request_handoff_delay_ms=0.0)
    return config


def test_the_keys_of_the_glm_merge_are_accepted(tmp_path: Path) -> None:
    assert _compare(tmp_path, _step2_config(), _merged_config(), STEP2_F7CBE66B) == []


def test_an_unwritten_field_that_appears_is_a_difference(tmp_path: Path) -> None:
    candidate = _merged_config()
    candidate["cluster_config"]["replica_config"]["kv_cache_dtype"] = "fp8"

    differences = _compare(tmp_path, _step2_config(), candidate, STEP2_F7CBE66B)

    assert [difference["detail"] for difference in differences] == [
        "/cluster_config/replica_config/kv_cache_dtype: missing in baseline"
    ]


def test_an_added_key_that_carries_another_value_is_a_difference(tmp_path: Path) -> None:
    candidate = _merged_config()
    candidate["kv_cache_transfer_config"]["request_handoff_delay_ms"] = 2.0

    assert len(_compare(tmp_path, _step2_config(), candidate, STEP2_F7CBE66B)) == 1


def test_the_step2_map_covers_the_current_flat_fields() -> None:
    current = {field.name for field in fields(create_flat_dataclass(SimulationConfig))}

    assert STEP2_F7CBE66B.flat_field_findings(current) == []


REQUEST_METRICS = "request_metrics.csv"
BRANCH_REQUEST_METRICS = "request_id,ttft\n0,1.5\n"
MERGED_REQUEST_METRICS = "request_id,ttft,client_ttft\n0,1.5,2.5\n"


def _with_replica_configs(config: dict) -> dict:
    """Add the replica configs that a run of the config's architecture writes."""

    roles = ["replica_config"]
    if config["sys_arch"] == "pd-disaggregation":
        roles += ["prefill_replica_config", "decode_replica_config"]
    config["cluster_config"].update({role: {"attn_dp": 4} for role in roles})
    return config


def _branch_head_config(
    connector: str = "nixl",
    read_completion: str = "engine_step",
    sys_arch: str = "pd-disaggregation",
) -> dict:
    """A branch-head config, which still writes the two variant-replaced keys."""

    config = _with_replica_configs(_config("old", sys_arch=sys_arch))
    config["cluster_config"]["cluster_scheduler_config"] = {
        "name": "vllm_load_balancing",
        "policy_version": "v0.28.0",
    }
    config["kv_cache_transfer_config"] = {
        "name": "analytical",
        "kv_connector": connector,
        "nixl_read_completion": read_completion,
    }
    return config


def _merged_branch_config(
    vllm_version: str, connector: str = "nixl", sys_arch: str = "pd-disaggregation",
) -> dict:
    """The merged config of the same run, where the version table holds both."""

    config = _with_replica_configs(_config("new", vllm_version=vllm_version, sys_arch=sys_arch))
    config["cluster_config"]["cluster_scheduler_config"] = {"name": "vllm_load_balancing"}
    config["kv_cache_transfer_config"] = {"name": "analytical", "kv_connector": connector}
    return config


def _glm_merged_config(**overrides) -> dict:
    config = _merged_branch_config("v0.28.0", **overrides)
    for key, replica in config["cluster_config"].items():
        if key.endswith("replica_config"):
            replica["moe_all2all_backend"] = "allgather_reducescatter"
    return config


def _step_merged_config(**overrides) -> dict:
    config = _merged_branch_config("step-5-preview", **overrides)
    config["request_ingress_delay_ms"] = 0.0
    config["kv_cache_transfer_config"]["request_handoff_delay_ms"] = 0.0
    return config


def test_the_variant_replaced_keys_of_the_branch_heads_are_accepted(tmp_path: Path) -> None:
    glm = _compare(tmp_path / "glm", _branch_head_config(), _glm_merged_config(), GLM_00D7E15A)
    step = _compare(tmp_path / "step", _branch_head_config(), _step_merged_config(), STEP_EFAA67F0)

    assert (glm, step) == ([], [])


def test_a_variant_that_does_not_take_effect_keeps_its_inactive_value(tmp_path: Path) -> None:
    baseline = _branch_head_config(connector="none", read_completion="transfer_end")

    assert _compare(tmp_path, baseline, _glm_merged_config(connector="none"), GLM_00D7E15A) == []


def test_a_variant_replaced_key_with_another_value_is_a_schema_map_finding(tmp_path: Path) -> None:
    baseline = _branch_head_config(read_completion="transfer_end")

    differences = _compare(tmp_path, baseline, _glm_merged_config(), GLM_00D7E15A)

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "'transfer_end'" in differences[0]["detail"]
    assert "'engine_step'" in differences[0]["detail"]


def _placement_label_differences(tmp_path: Path, reference_value: str) -> list[dict]:
    baseline = _branch_head_config()
    baseline["cluster_config"]["cluster_scheduler_config"]["policy_version"] = reference_value
    return _compare(tmp_path, baseline, _glm_merged_config(), GLM_00D7E15A)


def test_a_legacy_placement_label_of_another_behavior_is_a_schema_map_finding(tmp_path: Path) -> None:
    differences = _placement_label_differences(tmp_path, "v0.10.2")

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "holds 'v0.10.2'" in differences[0]["detail"]
    assert "permits only 'v0.28.0'" in differences[0]["detail"]


def test_a_placement_value_that_is_no_legacy_label_is_a_schema_map_finding(tmp_path: Path) -> None:
    differences = _placement_label_differences(tmp_path, "inflight_floor")

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "holds 'inflight_floor'" in differences[0]["detail"]
    assert "permits only 'v0.28.0'" in differences[0]["detail"]


def test_each_legacy_placement_label_stands_for_one_behavior() -> None:
    entry, = (entry for entry in GLM_00D7E15A.removed if entry.variant == "dp_placement")

    assert entry.reference_values("weighted_waiting") == ("v0.10.2",)
    assert entry.reference_values("inflight_floor") == ("v0.28.0",)


def test_a_glm_replica_config_without_the_backend_is_a_difference(tmp_path: Path) -> None:
    candidate = _glm_merged_config()
    del candidate["cluster_config"]["decode_replica_config"]["moe_all2all_backend"]

    differences = _compare(tmp_path, _branch_head_config(), candidate, GLM_00D7E15A)

    assert [difference["detail"] for difference in differences] == [
        "/cluster_config/decode_replica_config/moe_all2all_backend: missing in candidate"
    ]


def test_a_glm_co_location_role_config_with_the_backend_is_a_difference(tmp_path: Path) -> None:
    baseline = _branch_head_config(connector="none", read_completion="transfer_end", sys_arch="co-location")
    candidate = _glm_merged_config(connector="none", sys_arch="co-location")
    for role in ("prefill_replica_config", "decode_replica_config"):
        baseline["cluster_config"][role] = {"attn_dp": 4}
        candidate["cluster_config"][role] = {"attn_dp": 4, "moe_all2all_backend": "allgather_reducescatter"}

    differences = _compare(tmp_path, baseline, candidate, GLM_00D7E15A)

    assert [difference["detail"] for difference in differences] == [
        f"/cluster_config/{role}/moe_all2all_backend: missing in baseline"
        for role in ("decode_replica_config", "prefill_replica_config")
    ]


def test_a_glm_reference_that_already_states_the_backend_is_a_schema_map_finding(
    tmp_path: Path,
) -> None:
    baseline = _branch_head_config()
    baseline["cluster_config"]["replica_config"]["moe_all2all_backend"] = "allgather_reducescatter"

    differences = _compare(tmp_path, baseline, _glm_merged_config(), GLM_00D7E15A)

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "replica_config/moe_all2all_backend: the added key is already in the reference" in (
        differences[0]["detail"]
    )


def test_the_added_column_of_a_pdd_run_is_accepted(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _branch_head_config(), _glm_merged_config(), GLM_00D7E15A,
        {REQUEST_METRICS: BRANCH_REQUEST_METRICS},
        {REQUEST_METRICS: MERGED_REQUEST_METRICS},
    )

    assert differences == []


def test_the_added_column_outside_its_architecture_is_a_difference(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path,
        _branch_head_config(connector="none", read_completion="transfer_end", sys_arch="co-location"),
        _glm_merged_config(connector="none", sys_arch="co-location"),
        GLM_00D7E15A,
        {REQUEST_METRICS: BRANCH_REQUEST_METRICS},
        {REQUEST_METRICS: MERGED_REQUEST_METRICS},
    )

    assert differences
    assert {(difference["artifact"], difference["kind"]) for difference in differences} == {
        (REQUEST_METRICS, "content")
    }


def test_a_pdd_run_without_the_added_column_is_a_schema_map_finding(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _branch_head_config(), _glm_merged_config(), GLM_00D7E15A,
        {REQUEST_METRICS: BRANCH_REQUEST_METRICS},
        {REQUEST_METRICS: BRANCH_REQUEST_METRICS},
    )

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert differences[0]["detail"].endswith("the candidate has no client_ttft column")


def test_a_reference_that_already_has_the_added_column_is_a_schema_map_finding(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _branch_head_config(), _glm_merged_config(), GLM_00D7E15A,
        {REQUEST_METRICS: MERGED_REQUEST_METRICS},
        {REQUEST_METRICS: MERGED_REQUEST_METRICS},
    )

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert differences[0]["detail"].endswith("the reference already has a client_ttft column")


OP_TRACES = "op_traces.jsonl"
STAGE_LEDGER = "frontier_stage_batch_ledger.jsonl"
OPERATOR_NAMES = {"attention_operator_names": ["step5_indexer_prepare"]}


def _op_traces(timestamp: float, *records: dict) -> str:
    """An op trace: a header holding the wall clock, then one record per line."""

    header = {"meta": {"timestamp": timestamp, "version": "1.0"}}
    return "".join(json.dumps(record) + "\n" for record in (header, *records))


def _layer_record(duration_ms: float = 0.01, **meta) -> dict:
    return {
        "type": "COMPUTE",
        "name": "attn_prefill",
        "duration_ms": duration_ms,
        "meta": {"layer_idx": 0, "attention_family_id": "step5_attention", **meta},
    }


def test_the_run_timestamp_and_the_added_record_key_are_accepted(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _branch_head_config(), _glm_merged_config(), GLM_00D7E15A,
        {OP_TRACES: _op_traces(1.0, _layer_record())},
        {OP_TRACES: _op_traces(2.0, _layer_record(**OPERATOR_NAMES))},
    )

    assert differences == []


def test_a_changed_record_beside_the_added_key_is_a_difference(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _branch_head_config(), _glm_merged_config(), GLM_00D7E15A,
        {OP_TRACES: _op_traces(1.0, _layer_record())},
        {OP_TRACES: _op_traces(2.0, _layer_record(duration_ms=0.02, **OPERATOR_NAMES))},
    )

    assert [difference["detail"] for difference in differences] == [
        "record 1: /duration_ms: 0.01 != 0.02"
    ]


def test_a_reference_that_already_has_the_added_record_key_is_a_schema_map_finding(
    tmp_path: Path,
) -> None:
    differences = _compare(
        tmp_path, _branch_head_config(), _glm_merged_config(), GLM_00D7E15A,
        {OP_TRACES: _op_traces(1.0, _layer_record(**OPERATOR_NAMES))},
        {OP_TRACES: _op_traces(2.0, _layer_record(duration_ms=0.02, **OPERATOR_NAMES))},
    )

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert differences[0]["detail"].endswith("the added key meta/attention_operator_names")


def test_the_run_timestamp_of_another_artifact_is_a_difference(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _branch_head_config(), _glm_merged_config(), GLM_00D7E15A,
        {STAGE_LEDGER: _op_traces(1.0)},
        {STAGE_LEDGER: _op_traces(2.0)},
    )

    assert [difference["detail"] for difference in differences] == [
        "record 0: /meta/timestamp: 1.0 != 2.0"
    ]


NIXL_TABLE = "evidence/d31_h200_32_nixl_read_cost_20261027.json"
#: The analytical-only sizing keys of a Step reference, at their defaults.
ANALYTICAL_SIZING = {
    "kv_cache_dtype_size_bytes": 2,
    "override_num_layers": None,
    "override_num_heads": None,
    "override_head_dim": None,
}


def _step_nixl_reference(dummy_mode: bool = False, name: str = "analytical", **transfer) -> dict:
    """A Step reference that read the measured NIXL table through its predictor."""

    config = _branch_head_config()
    config["cluster_config"]["execution_time_predictor_config"].update(
        enable_dummy_mode=dummy_mode, nixl_read_profile=NIXL_TABLE,
    )
    config["kv_cache_transfer_config"].update(
        name=name, network_bandwidth_gbps=100.0, **{**ANALYTICAL_SIZING, **transfer},
    )
    return config


def _step_measured_candidate(**transfer) -> dict:
    """The merged config of the same run, which selects the measured type."""

    config = _step_merged_config()
    config["cluster_config"]["execution_time_predictor_config"]["enable_dummy_mode"] = False
    config["kv_cache_transfer_config"].update(
        name="measured", nixl_read_profile=NIXL_TABLE, **{"network_bandwidth_gbps": 100.0, **transfer},
    )
    return config


def _step_analytical_candidate() -> dict:
    config = _step_merged_config()
    config["cluster_config"]["execution_time_predictor_config"]["enable_dummy_mode"] = False
    config["kv_cache_transfer_config"].update(network_bandwidth_gbps=100.0, **ANALYTICAL_SIZING)
    return config


def _with_retype(**changes) -> ConfigSchemaMap:
    return replace(STEP_EFAA67F0, retypes=(replace(NIXL_READ_RETYPE, **changes),))


def test_a_step_reference_that_read_the_nixl_table_is_retyped(tmp_path: Path) -> None:
    assert _compare(tmp_path, _step_nixl_reference(), _step_measured_candidate(), STEP_EFAA67F0) == []


def test_a_reference_that_did_not_read_the_table_keeps_its_type(tmp_path: Path) -> None:
    dummy = _step_nixl_reference(dummy_mode=True)
    dummy["cluster_config"]["execution_time_predictor_config"]["nixl_read_profile"] = None
    candidate = _step_analytical_candidate()
    candidate["cluster_config"]["execution_time_predictor_config"]["enable_dummy_mode"] = True

    assert _compare(tmp_path, dummy, candidate, STEP_EFAA67F0) == []


def test_a_retyped_reference_against_an_analytical_candidate_is_a_difference(tmp_path: Path) -> None:
    differences = _compare(tmp_path, _step_nixl_reference(), _step_analytical_candidate(), STEP_EFAA67F0)

    assert [difference["detail"] for difference in differences] == [
        "/kv_cache_transfer_config/nixl_read_profile: missing in candidate",
        *(f"/kv_cache_transfer_config/{key}: missing in baseline" for key in sorted(ANALYTICAL_SIZING)),
    ]


def test_a_measured_candidate_without_a_table_read_is_a_difference(tmp_path: Path) -> None:
    reference = _step_nixl_reference()
    reference["cluster_config"]["execution_time_predictor_config"]["nixl_read_profile"] = None

    differences = _compare(tmp_path, reference, _step_measured_candidate(), STEP_EFAA67F0)

    assert [difference["detail"] for difference in differences] == [
        *(f"/kv_cache_transfer_config/{key}: missing in candidate" for key in sorted(ANALYTICAL_SIZING)),
        "/kv_cache_transfer_config/nixl_read_profile: missing in baseline",
    ]


def test_a_table_set_where_it_was_not_read_is_a_schema_map_finding(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _step_nixl_reference(dummy_mode=True), _step_analytical_candidate(), STEP_EFAA67F0,
    )

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "nixl_read_profile" in differences[0]["detail"]


def test_a_retype_from_another_old_type_is_a_schema_map_finding(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _step_nixl_reference(name="vidur"), _step_measured_candidate(), STEP_EFAA67F0,
    )

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "'vidur'" in differences[0]["detail"]


def test_a_retype_to_another_new_type_is_a_difference(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _step_nixl_reference(), _step_measured_candidate(), _with_retype(new_name="vidur"),
    )

    assert [difference["detail"] for difference in differences] == [
        "/kv_cache_transfer_config/name: 'vidur' != 'measured'"
    ]


def test_an_extra_dropped_key_is_a_difference(tmp_path: Path) -> None:
    schema_map = _with_retype(dropped=(*NIXL_READ_RETYPE.dropped, ("network_bandwidth_gbps", 100.0)))

    differences = _compare(tmp_path, _step_nixl_reference(), _step_measured_candidate(), schema_map)

    assert [difference["detail"] for difference in differences] == [
        "/kv_cache_transfer_config/network_bandwidth_gbps: missing in baseline"
    ]


def test_a_changed_kept_value_is_a_difference(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _step_nixl_reference(), _step_measured_candidate(network_bandwidth_gbps=50.0), STEP_EFAA67F0,
    )

    assert [difference["detail"] for difference in differences] == [
        "/kv_cache_transfer_config/network_bandwidth_gbps: 100.0 != 50.0"
    ]


def test_a_non_default_analytical_only_value_is_a_schema_map_finding(tmp_path: Path) -> None:
    differences = _compare(
        tmp_path, _step_nixl_reference(kv_cache_dtype_size_bytes=1), _step_measured_candidate(), STEP_EFAA67F0,
    )

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "kv_cache_dtype_size_bytes" in differences[0]["detail"]


def test_the_branch_head_maps_cover_the_current_flat_fields() -> None:
    current = {field.name for field in fields(create_flat_dataclass(SimulationConfig))}

    assert GLM_00D7E15A.flat_field_findings(current) == []
    assert STEP_EFAA67F0.flat_field_findings(current) == []


def test_the_maps_of_the_step_port_cover_the_current_flat_fields() -> None:
    current = {field.name for field in fields(create_flat_dataclass(SimulationConfig))}

    assert START_F0AEDACB.flat_field_findings(current) == []
    assert STEP_148F771B.flat_field_findings(current) == []
    assert START_F0AEDACB.flat_field_findings(current | {"unregistered_parameter"}) == [
        "unregistered_parameter: flat field without a map entry"
    ]
    assert {START_F0AEDACB.source_revision, STEP_148F771B.source_revision} <= set(CONFIG_SCHEMA_MAPS)


def _start_head_config(base_capacity: int | None = None, **role_capacities: int) -> dict:
    """A PDD config of the head the Step port starts from, with its batch-queue capacities."""

    config = _step_merged_config()
    scheduler = config["cluster_config"]["replica_scheduler_config"]
    del scheduler["async_scheduling"]
    if base_capacity is not None:
        scheduler["max_concurrent_batches"] = base_capacity
    for role, capacity in role_capacities.items():
        config["cluster_config"][f"{role}_replica_scheduler_config_max_concurrent_batches"] = capacity
    return config


def _ported_config(base: bool = False, **role_async_scheduling: bool) -> dict:
    """The config of the same run after the Step port."""

    config = _step_merged_config()
    config["cluster_config"]["replica_scheduler_config"]["async_scheduling"] = base
    for role, value in role_async_scheduling.items():
        config["cluster_config"][f"{role}_replica_scheduler_config_async_scheduling"] = value
    return config


def _port_differences(tmp_path: Path, baseline: dict, candidate: dict) -> list[dict]:
    return _compare(tmp_path, baseline, candidate, START_F0AEDACB)


def test_an_unset_batch_queue_capacity_becomes_disabled_async_scheduling(tmp_path: Path) -> None:
    assert _port_differences(tmp_path, _start_head_config(), _ported_config()) == []


def test_a_batch_queue_capacity_of_two_becomes_async_scheduling(tmp_path: Path) -> None:
    base = _port_differences(tmp_path / "base", _start_head_config(2), _ported_config(True))
    roles = _port_differences(
        tmp_path / "roles", _start_head_config(prefill=2, decode=2), _ported_config(prefill=True, decode=True),
    )

    assert (base, roles) == ([], [])


@pytest.mark.parametrize("scheduler_type", VLLM_V1_SCHEDULER_TYPES)
def test_every_vllm_v1_scheduler_type_migrates_its_capacity(tmp_path: Path, scheduler_type: str) -> None:
    baseline, candidate = _start_head_config(2), _ported_config(True)
    for config in (baseline, candidate):
        config["cluster_config"]["replica_scheduler_config"]["name"] = scheduler_type

    assert _port_differences(tmp_path, baseline, candidate) == []


def test_a_scheduler_type_without_the_setting_gets_no_key(tmp_path: Path) -> None:
    baseline, candidate = _start_head_config(), _ported_config()
    baseline["cluster_config"]["replica_scheduler_config"]["name"] = "sarathi"
    candidate["cluster_config"]["replica_scheduler_config"]["name"] = "sarathi"

    differences = _port_differences(tmp_path, baseline, candidate)

    assert [difference["detail"] for difference in differences] == [
        "/cluster_config/replica_scheduler_config/async_scheduling: missing in baseline"
    ]


def test_another_batch_queue_capacity_is_a_schema_map_finding(tmp_path: Path) -> None:
    for name, baseline in (("base", _start_head_config(3)), ("role", _start_head_config(decode=3))):
        differences = _port_differences(tmp_path / name, baseline, _ported_config())

        assert [difference["kind"] for difference in differences] == ["schema_map"]
        assert "the reference holds 3, and the merged schema replaces only None, 2" in differences[0]["detail"]


def test_async_scheduling_of_another_value_is_a_difference(tmp_path: Path) -> None:
    differences = _port_differences(tmp_path, _start_head_config(2), _ported_config(False))

    assert [difference["detail"] for difference in differences] == [
        "/cluster_config/replica_scheduler_config/async_scheduling: True != False"
    ]


def test_async_scheduling_on_another_role_is_a_difference(tmp_path: Path) -> None:
    differences = _port_differences(tmp_path, _start_head_config(decode=2), _ported_config(prefill=True))

    assert [difference["detail"] for difference in differences] == [
        "/cluster_config/decode_replica_scheduler_config_async_scheduling: missing in candidate",
        "/cluster_config/prefill_replica_scheduler_config_async_scheduling: missing in baseline",
    ]


def test_async_scheduling_without_a_reference_capacity_is_a_difference(tmp_path: Path) -> None:
    differences = _port_differences(tmp_path, _start_head_config(decode=2), _ported_config(prefill=True, decode=True))

    assert [difference["detail"] for difference in differences] == [
        "/cluster_config/prefill_replica_scheduler_config_async_scheduling: missing in baseline"
    ]


def test_a_reference_that_already_has_the_replacing_key_is_a_schema_map_finding(tmp_path: Path) -> None:
    baseline = _start_head_config()
    baseline["cluster_config"]["replica_scheduler_config"]["async_scheduling"] = False

    differences = _port_differences(tmp_path, baseline, _ported_config())

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "async_scheduling: the replacing key is already in the reference" in differences[0]["detail"]


def test_a_set_limit_of_forwards_in_flight_is_a_schema_map_finding(tmp_path: Path) -> None:
    baseline = _start_head_config()
    baseline["cluster_config"]["replica_scheduler_config"]["max_forwards_in_flight"] = 19

    differences = _port_differences(tmp_path, baseline, _ported_config())

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "max_forwards_in_flight: the reference holds 19" in differences[0]["detail"]


@pytest.mark.parametrize(("path", "value"), [
    (("cc_backend_config", "collective_scaling_factors"), {"decode_dp_allgather": 1.05}),
    (("replica_config", "moe_skip_padding"), True),
])
def test_a_set_field_of_the_step_port_is_a_difference(tmp_path: Path, path: tuple[str, str], value) -> None:
    candidate = _ported_config()
    candidate["cluster_config"][path[0]][path[1]] = value

    differences = _port_differences(tmp_path, _start_head_config(), candidate)

    assert [difference["detail"] for difference in differences] == [
        f"/cluster_config/{'/'.join(path)}: missing in baseline"
    ]


STEP_FACTORS = {"decode_dp_allgather": 1.05}


def _anchor_config(**scheduler) -> dict:
    """A PDD config of the Step head that ticket 18 ports."""

    config = _branch_head_config()
    cluster = config["cluster_config"]
    cluster["replica_scheduler_config"].update(
        {"async_scheduling": False, "dp_sync_interval": 16, "dp_sync_on_first_step": True, **scheduler}
    )
    cluster["cc_backend_config"]["collective_scaling_factors"] = dict(STEP_FACTORS)
    cluster["execution_time_predictor_config"].update(
        kv_block_zeroing_host_profile=None, kv_block_zeroing_host_time_model="measured", nixl_read_profile=None,
    )
    return config


def _anchor_differences(tmp_path: Path, baseline: dict, candidate: dict | None = None) -> list[dict]:
    return _compare(tmp_path, baseline, _step_merged_config() if candidate is None else candidate, STEP_148F771B)


def test_the_settings_the_version_table_took_from_the_anchor_are_accepted(tmp_path: Path) -> None:
    baseline = _anchor_config()
    baseline["cluster_config"].update({
        "decode_replica_scheduler_config_dp_sync_interval": 16,
        "prefill_replica_scheduler_config_dp_sync_on_first_step": True,
    })

    assert _anchor_differences(tmp_path, baseline) == []


def test_the_anchor_factor_table_is_the_default_of_its_version() -> None:
    entries = [entry for entry in STEP_148F771B.removed if entry.path.endswith("/collective_scaling_factors")]

    assert {entry.flat_field.removesuffix("_cc_backend_config_collective_scaling_factors") for entry in entries} == {
        "analytical", "astra_sim_analytical", "collective_sim", "measured", "vidur",
    }
    assert all(entry.inactive_value == STEP_FACTORS for entry in entries)
    assert dict(VLLM_VERSIONS["step-5-preview"].collective_scaling_factors) == STEP_FACTORS
    assert all(not VLLM_VERSIONS[version].collective_scaling_factors for version in ("v0.10.2", "v0.28.0"))


@pytest.mark.parametrize(("key", "value"), [("dp_sync_interval", 32), ("dp_sync_on_first_step", False)])
def test_a_finish_check_of_another_version_is_a_schema_map_finding(tmp_path: Path, key: str, value) -> None:
    base = _anchor_differences(tmp_path / "base", _anchor_config(**{key: value}))
    role = _anchor_config()
    role["cluster_config"][f"decode_replica_scheduler_config_{key}"] = value
    role = _anchor_differences(tmp_path / "role", role)

    for differences in (base, role):
        assert [difference["kind"] for difference in differences] == ["schema_map"]
        assert f"{key}: the reference holds {value!r}" in differences[0]["detail"]


def test_another_factor_table_is_a_schema_map_finding(tmp_path: Path) -> None:
    for name, table in (("value", {"decode_dp_allgather": 1.1}), ("empty", {})):
        baseline = _anchor_config()
        baseline["cluster_config"]["cc_backend_config"]["collective_scaling_factors"] = table

        differences = _anchor_differences(tmp_path / name, baseline)

        assert [difference["kind"] for difference in differences] == ["schema_map"]
        assert "collective_scaling_factors: the reference holds" in differences[0]["detail"]


def test_a_factor_table_the_candidate_writes_is_a_difference(tmp_path: Path) -> None:
    candidate = _step_merged_config()
    candidate["cluster_config"]["cc_backend_config"]["collective_scaling_factors"] = dict(STEP_FACTORS)

    differences = _anchor_differences(tmp_path, _anchor_config(), candidate)

    assert [difference["detail"] for difference in differences] == [
        "/cluster_config/cc_backend_config/collective_scaling_factors: missing in baseline"
    ]


def test_another_reset_host_time_model_is_a_schema_map_finding(tmp_path: Path) -> None:
    baseline = _anchor_config()
    baseline["cluster_config"]["execution_time_predictor_config"]["kv_block_zeroing_host_time_model"] = "analytical"

    differences = _anchor_differences(tmp_path, baseline)

    assert [difference["kind"] for difference in differences] == ["schema_map"]
    assert "kv_block_zeroing_host_time_model: the reference holds 'analytical'" in differences[0]["detail"]


def test_async_scheduling_of_the_anchor_is_compared_as_written(tmp_path: Path) -> None:
    differences = _anchor_differences(tmp_path, _anchor_config(async_scheduling=True))

    assert [difference["detail"] for difference in differences] == [
        "/cluster_config/replica_scheduler_config/async_scheduling: True != False"
    ]


BASELINE_INVENTORY = {
    f"data/profiling/{SMOKE_LINEAR_OP}": "1" * 64,
    "data/profiling/cpu_overhead/h200_dgx/model/cpu_overheads.csv": "2" * 64,
    **{
        f"data/profiling/{directory}/file.csv": "3" * 64
        for directory in (
            "compute/a100", "compute/a40", "compute/a800/meta-llama", "compute/h100",
            "network/a100_dgx", "network/a100_pairwise_nvlink", "network/a40_pairwise_nvlink",
            "network/a800_dgx", "network/a800_pairwise_nvlink", "network/h100_dgx",
            "network/h100_pairwise_nvlink",
        )
    },
}
MOVED_INVENTORY = {
    f"data/profiling/vllm/v0.10.2/{SMOKE_LINEAR_OP}": "1" * 64,
    "data/profiling/vllm/v0.10.2/cpu_overhead/h200_dgx/model/cpu_overheads.csv": "2" * 64,
}


def test_a_move_with_the_d7_removals_has_no_finding() -> None:
    assert data_move_findings(BASELINE_INVENTORY, MOVED_INVENTORY) == ([], {"moved": 2, "removed_by_d7": 11})


def test_a_changed_or_dropped_file_is_a_finding() -> None:
    changed = {**MOVED_INVENTORY, f"data/profiling/vllm/v0.10.2/{SMOKE_LINEAR_OP}": "4" * 64}
    dropped = {path: digest for path, digest in MOVED_INVENTORY.items() if "cpu_overhead" not in path}

    changed_findings, _ = data_move_findings(BASELINE_INVENTORY, changed)
    dropped_findings, _ = data_move_findings(BASELINE_INVENTORY, dropped)

    assert changed_findings == [f"{SMOKE_LINEAR_OP}: sha256 {'1' * 16} became {'4' * 16}"]
    assert dropped_findings == [
        "cpu_overhead/h200_dgx/model/cpu_overheads.csv: missing from data/profiling/vllm/v0.10.2/ and not removed by D7"
    ]


def test_a_kept_d7_file_or_a_stray_file_is_a_finding() -> None:
    kept = {**MOVED_INVENTORY, "data/profiling/vllm/v0.10.2/compute/a100/file.csv": "3" * 64}
    stray = {**MOVED_INVENTORY, "data/profiling/compute/h800/file.csv": "5" * 64}

    assert data_move_findings(BASELINE_INVENTORY, kept)[0] == [
        "compute/a100/file.csv: removed by D7 but still present under data/profiling/vllm/v0.10.2/"
    ]
    assert data_move_findings(BASELINE_INVENTORY, stray)[0] == [
        "data/profiling/compute/h800/file.csv: outside data/profiling/vllm/v0.10.2/"
    ]


def test_file_entries_must_be_moved_files() -> None:
    baseline = {entry.old: "1" * 64 for entry in MAIN_7FDAFCFB.files}
    candidate = {entry.new: "1" * 64 for entry in MAIN_7FDAFCFB.files}

    assert file_entry_findings(MAIN_7FDAFCFB, baseline, candidate) == []
    assert len(file_entry_findings(MAIN_7FDAFCFB, {}, candidate)) == len(MAIN_7FDAFCFB.files)


def _write_cache(output_root: Path, label: str, files: dict[str, bytes]) -> dict:
    cache_dir = output_root / label / "predictor_cache"
    cache_dir.mkdir(parents=True)
    for name, content in files.items():
        (cache_dir / name).write_bytes(content)
    return {
        "cache_clean_before_run": True,
        "case_filter": None,
        "cases_executed_in_last_run": ["case"],
        "cache_files": sorted(files),
    }


def _cache_files(model_hash: str, prediction_hash: str, model_tail: bytes = b"tail") -> dict[str, bytes]:
    return {
        f"attn_decode_{model_hash}.pkl": b"estimator " + model_hash.encode() + b" " + model_tail,
        f"{model_hash}_model_lock.file": b"",
        f"attn_decode_{model_hash}_training_predictions.csv": b"x,y\n1,2\n",
        f"attn_decode_{prediction_hash}_predictions.pkl": b"predictions",
        f"{prediction_hash}_prediction_lock.file": b"",
    }


def _cache_findings(tmp_path: Path, baseline: dict[str, bytes], candidate: dict[str, bytes]) -> list[str]:
    manifests = (
        _write_cache(tmp_path, "baseline", baseline),
        _write_cache(tmp_path, "candidate", candidate),
    )
    return cache_findings(tmp_path, ("baseline", "candidate"), manifests, {"case"})


def test_rehashed_cache_files_with_equal_contents_pair(tmp_path: Path) -> None:
    assert _cache_findings(tmp_path, _cache_files("aaaaaaaa", "bbbbbbbb"), _cache_files("cccccccc", "dddddddd")) == []


def test_a_changed_model_is_a_cache_finding(tmp_path: Path) -> None:
    findings = _cache_findings(
        tmp_path, _cache_files("aaaaaaaa", "bbbbbbbb"), _cache_files("cccccccc", "dddddddd", b"other"),
    )

    assert findings == ["attn_decode.pkl: 1 baseline and 1 candidate files, 1 without an equal partner"]


def test_a_lock_for_another_hash_is_a_cache_finding(tmp_path: Path) -> None:
    candidate = _cache_files("cccccccc", "dddddddd")
    candidate["eeeeeeee_model_lock.file"] = candidate.pop("cccccccc_model_lock.file")

    findings = _cache_findings(tmp_path, _cache_files("aaaaaaaa", "bbbbbbbb"), candidate)

    assert findings == ["candidate: _model_lock.file hashes differ from the .pkl hashes"]


def _check_unused_step_input(tmp_path, predictor, reference_value, decision):
    entry, = (entry for entry in STEP_EFAA67F0.removed
              if entry.source.startswith(decision) and entry.flat_field.startswith(predictor + "_"))
    baseline = _branch_head_config()
    baseline["cluster_config"]["execution_time_predictor_config"].update({
        "name": predictor, entry.path.rsplit("/", 1)[-1]: reference_value,
    })
    candidate = _step_merged_config()
    candidate["cluster_config"]["execution_time_predictor_config"]["name"] = predictor
    differences = _compare(tmp_path, baseline, candidate, STEP_EFAA67F0)
    if reference_value is None:
        assert differences == []
    else:
        assert [difference["kind"] for difference in differences] == ["schema_map"]
        assert entry.path in differences[0]["detail"]
        assert "unadmitted-profile.json" in differences[0]["detail"]


@pytest.mark.parametrize("predictor", ["random_forrest", "linear_regression"])
@pytest.mark.parametrize("reference_value", [None, "unadmitted-profile.json"])
def test_step_only_removed_input_accepts_only_the_unused_null_value(tmp_path, predictor, reference_value):
    _check_unused_step_input(tmp_path, predictor, reference_value, "D46")


@pytest.mark.parametrize("predictor", ["random_forrest", "linear_regression"])
@pytest.mark.parametrize("reference_value", [None, "unadmitted-profile.json"])
def test_step_reset_input_accepts_only_the_unused_null_value(tmp_path, predictor, reference_value):
    _check_unused_step_input(tmp_path, predictor, reference_value, "D47")


MAIN_FILE = "data/profiling/vllm/v0.10.2/network/h100_dgx/all_reduce.csv"


def _branch_move() -> tuple[dict, dict, dict, dict]:
    """Return the inventories of a clean step-7 move, its receipts and the branch file digests.

    Each converted output has one source inside the moved data and one source
    from the branch task records.
    """

    baseline = {old: f"{index:064x}" for index, old in enumerate(path_map())}
    candidate = {new: baseline[old] for old, new in path_map().items()}
    baseline[MAIN_FILE] = candidate[MAIN_FILE] = "a" * 64
    documents, branch = {}, {}
    for index, (output, receipt) in enumerate(receipts().items()):
        moved_source = f"data/profiling/network/h200_dgx/job_{index}/summary.csv"
        branch_source = f"task_memory/step/evidence_{index}.json"
        baseline[moved_source] = f"{index:b>64}"
        branch[("efaa67f0", branch_source)] = f"{index:e>64}"
        candidate[output] = f"{index:c>64}"
        candidate[receipt] = f"{index:f>64}"
        documents[receipt] = {"sha256": candidate[output], "sources": [
            {"path": moved_source, "sha256": baseline[moved_source]},
            {"path": branch_source, "revision": "efaa67f0", "sha256": branch[("efaa67f0", branch_source)]},
        ]}
    return baseline, candidate, documents, branch


def _branch_findings(baseline: dict, candidate: dict, documents: dict, branch: dict) -> list[str]:
    return branch_move_findings(
        baseline, candidate, documents.__getitem__, lambda revision, path: branch.get((revision, path)),
    )


def test_a_branch_move_with_matching_receipts_has_no_finding() -> None:
    assert _branch_findings(*_branch_move()) == []


def test_a_changed_byte_of_a_moved_branch_file_is_a_finding() -> None:
    baseline, candidate, documents, branch = _branch_move()
    old, new = next(iter(path_map().items()))
    candidate[new] = "9" * 64

    assert _branch_findings(baseline, candidate, documents, branch) == [
        f"{old}: sha256 {baseline[old][:16]} is not the sha256 of {new}"
    ]


def test_a_missing_receipt_is_a_finding_and_leaves_its_sources_unconsumed() -> None:
    baseline, candidate, documents, branch = _branch_move()
    output, receipt = next(iter(receipts().items()))
    del candidate[receipt]
    moved_source = documents[receipt]["sources"][0]["path"]

    assert _branch_findings(baseline, candidate, documents, branch) == [
        f"{output}: the file or its receipt {receipt} is missing",
        f"{moved_source}: changed or removed outside the path map",
    ]


def test_a_receipt_that_names_another_output_or_source_is_a_finding() -> None:
    baseline, candidate, documents, branch = _branch_move()
    output, receipt = next(iter(receipts().items()))
    documents[receipt]["sha256"] = "9" * 64
    branch_source = documents[receipt]["sources"][1]
    branch[("efaa67f0", branch_source["path"])] = "8" * 64

    assert _branch_findings(baseline, candidate, documents, branch) == [
        f"{output}: sha256 {candidate[output][:16]} is not the receipt's output",
        f"{output}: source {branch_source['path']} has sha256 {'8' * 64}, not the receipt's",
    ]


def test_a_converted_source_left_in_place_is_a_finding() -> None:
    baseline, candidate, documents, branch = _branch_move()
    moved_source = next(iter(documents.values()))["sources"][0]["path"]
    candidate[moved_source] = baseline[moved_source]

    assert _branch_findings(baseline, candidate, documents, branch) == [
        f"{moved_source}: moved or converted but still present",
        f"{moved_source}: outside the version directories",
    ]


def test_a_file_outside_the_version_directories_is_a_finding() -> None:
    baseline, candidate, documents, branch = _branch_move()
    unmoved = "data/profiling/network/h800_dgx/p0/summary.csv"
    baseline[unmoved] = candidate[unmoved] = "7" * 64

    assert _branch_findings(baseline, candidate, documents, branch) == [
        f"{unmoved}: outside the version directories"
    ]


def test_branch_templates_move_by_the_step7_rule() -> None:
    assert template_findings() == []

    entry = replace(GLM_00D7E15A.templates[0], new="data/profiling/other/linear_op.csv")
    findings = template_findings((replace(GLM_00D7E15A, templates=(entry,)),))

    assert len(findings) == 1
    assert findings[0].startswith(f"{GLM_00D7E15A.source_revision[:8]} {entry.field}: ")
    assert "is not the step-7 move to" in findings[0]


@pytest.mark.parametrize("schema_map", [MAIN_7FDAFCFB, STEP2_F7CBE66B, GLM_00D7E15A, STEP_EFAA67F0, STEP_148F771B])
@pytest.mark.parametrize("predictor_name", ["random_forrest", "linear_regression"])
def test_changed_cpu_default_preserves_only_an_explicit_skip(schema_map, predictor_name):
    entry, = schema_map.changed_defaults
    reference = {"cluster_config": {"execution_time_predictor_config": {
        "name": predictor_name, "skip_cpu_overhead_modeling": True,
    }}}
    isolated = replace(schema_map, added=(), removed=(), replaced=(), retypes=(), templates=(), files=())
    flag = f"--{predictor_name}_execution_time_predictor_config_skip_cpu_overhead_modeling"
    for args, expected in (((), False), ((flag,), True)):
        migrated = isolated.migrate(reference, command_args=args)
        assert migrated["cluster_config"]["execution_time_predictor_config"]["skip_cpu_overhead_modeling"] is expected
        assert reference["cluster_config"]["execution_time_predictor_config"]["skip_cpu_overhead_modeling"] is True
    assert f"{predictor_name}_execution_time_predictor_config_skip_cpu_overhead_modeling" in entry.flat_fields
    other_flag = "--linear_regression_execution_time_predictor_config_skip_cpu_overhead_modeling" if predictor_name == "random_forrest" else "--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling"
    assert isolated.migrate(reference, command_args=(other_flag,))["cluster_config"]["execution_time_predictor_config"]["skip_cpu_overhead_modeling"] is False
    settings = reference["cluster_config"]["execution_time_predictor_config"]
    settings["skip_cpu_overhead_modeling"] = False
    measured = isolated.migrate(reference, command_args=(flag.replace("--", "--no-", 1),))
    assert measured["cluster_config"]["execution_time_predictor_config"]["skip_cpu_overhead_modeling"] is False
    del settings["skip_cpu_overhead_modeling"]
    with pytest.raises(SchemaMapMismatch, match="no such key"):
        isolated.migrate(reference)


def test_cpu_overhead_modeling_defaults_to_measured_when_present():
    from frontier.config.execution_time_predictor_config import (
        RandomForrestExecutionTimePredictorConfig, LinearRegressionExecutionTimePredictorConfig,
    )
    for config in (RandomForrestExecutionTimePredictorConfig(), LinearRegressionExecutionTimePredictorConfig()):
        assert config.skip_cpu_overhead_modeling is False
