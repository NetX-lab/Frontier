"""CPU coverage for the v0.28.0 kernel-identity comparison core."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

import kernel_identity as identity


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = ROOT / "fixtures" / "vllm_versions" / "v0.28.0" / "kernel_identity"
COMPARISON_TOOL = ROOT / "comparison" / "calibration" / "kernel_identity.py"


EXPECTED_FIXTURE_STATUS = {
    "matching": identity.PASS,
    "path_difference": identity.FAIL,
    "auxiliary_drift": identity.FAIL,
    "standalone_flashinfer": identity.FAIL,
    "graph_layers": identity.PASS,
    "missing_owner": identity.UNVERIFIED,
    "mixed_steps": identity.PASS,
    "fused_scope": identity.PASS,
}


def _documents(case: str) -> tuple[identity.ObservationDocument, identity.ObservationDocument]:
    directory = FIXTURE_ROOT / case
    return (
        identity.load_observation_document(directory / "serving.json"),
        identity.load_observation_document(directory / "profiler.json"),
    )


def _result(case: str) -> dict[str, Any]:
    serving, profiler = _documents(case)
    return identity.compare_observations(serving, profiler)


def _single_context_document(
    document: identity.ObservationDocument,
    observations: tuple[identity.Observation, ...],
) -> identity.ObservationDocument:
    return identity.ObservationDocument(
        collector=document.collector,
        vllm_version=document.vllm_version,
        observations=observations,
        metadata=document.metadata,
    )


@pytest.mark.parametrize("case, expected", EXPECTED_FIXTURE_STATUS.items())
def test_checked_in_fixture_statuses(case: str, expected: str) -> None:
    result = _result(case)
    assert result["status"] == expected
    assert result["schema"] == identity.RESULT_SCHEMA
    assert result["summary"]["groups"][expected] >= 1


def test_matching_fixture_covers_families_execution_forms_and_indexed_evidence() -> None:
    result = _result("matching")

    assert {group["family"] for group in result["groups"]} == {
        "linear_op",
        "attention",
        "moe",
    }
    assert {group["execution_form"] for group in result["groups"]} == {
        "FULL_GRAPH_DECODE",
        "PIECEWISE_GRAPH_MIXED",
        "PIECEWISE_GRAPH_PREFILL",
        "EAGER",
    }
    assert all(group["status"] == identity.PASS for group in result["groups"])

    entry = next(
        entry
        for entry in result["entries"]
        if entry["index"]["family"] == "linear_op"
        and entry["index"]["execution_form"] == "FULL_GRAPH_DECODE"
    )
    assert entry["index"] == {
        "model": "llama3.1-8b",
        "layout": {"tp": 1, "ep": 1},
        "rank": 0,
        "execution_form": "FULL_GRAPH_DECODE",
        "step_kind": "decode",
        "shape": {"bucket": "full_decode_b1", "tokens": 1},
        "family": "linear_op",
        "operator": "linear_projection",
        "priced_scope": "linear_projection",
        "layer": 0,
    }
    serving_evidence = entry["evidence"]["serving"][0]
    assert serving_evidence["trace"]["trace_file"]["sha256"]
    assert serving_evidence["trace"]["event_ids"]
    assert serving_evidence["trace"]["capture_record"]["sha256"]
    assert serving_evidence["ownership"]["clone_node_id"] == 1000


def test_path_difference_reports_kernel_names_counts_operators_and_options() -> None:
    result = _result("path_difference")
    entry = result["entries"][0]

    assert result["status"] == identity.FAIL
    assert {difference["kernel"] for difference in entry["path_difference"]} == {
        "native_linear",
        "compiled_linear",
    }
    assert all(difference["kind"] == "compute" for difference in entry["path_difference"])
    differences_by_kernel = {
        difference["kernel"]: difference for difference in entry["path_difference"]
    }
    assert differences_by_kernel["native_linear"]["serving_launch_count"] == 1
    assert differences_by_kernel["native_linear"]["profiler_launch_count"] == 0
    assert differences_by_kernel["compiled_linear"]["serving_launch_count"] == 0
    assert differences_by_kernel["compiled_linear"]["profiler_launch_count"] == 1
    assert entry["differing_operators"] == ["linear_projection"]
    assert entry["failure_options"] == list(identity.FAILURE_OPTIONS)


def test_launch_count_difference_is_checked_per_owned_layer() -> None:
    serving, profiler = _documents("matching")
    original = profiler.observations[0]
    changed = replace(original, launch_count=2)
    profiler = _single_context_document(profiler, (changed,))
    serving = _single_context_document(serving, (serving.observations[0],))

    result = identity.compare_observations(serving, profiler)
    assert result["status"] == identity.FAIL
    entry = result["entries"][0]
    assert entry["index"]["layer"] == 0
    assert entry["path_difference"] == [
        {
            "side": "profiler",
            "kernel": "linear_fma",
            "kind": "compute",
            "serving_launch_count": 1,
            "profiler_launch_count": 2,
            "delta": 1,
            "owner": {
                "operator": "linear_projection",
                "priced_scope": "linear_projection",
                "layer": 0,
            },
        }
    ]


def test_auxiliary_drift_is_separate_from_compute_path_difference() -> None:
    result = _result("auxiliary_drift")
    entry = result["entries"][0]

    assert result["status"] == identity.FAIL
    assert entry["path_difference"] == []
    assert len(entry["auxiliary_drift"]) == 1
    assert entry["auxiliary_drift"][0]["kernel"] == "triton_poi_fused_rotary"
    assert entry["auxiliary_drift"][0]["kind"] == "elementwise"
    assert entry["differing_kernels"] == entry["auxiliary_drift"]


def test_standalone_flashinfer_attention_is_inadmissible_against_native_serving() -> None:
    result = _result("standalone_flashinfer")
    entry = result["entries"][0]

    assert result["status"] == identity.FAIL
    assert any("standalone FlashInfer" in reason for reason in entry["inadmissible_observations"])
    assert any(
        difference.get("kind") == "inadmissible_observation"
        for difference in entry["path_difference"]
    )
    assert entry["differing_operators"] == ["attention"]
    assert entry["failure_options"] == list(identity.FAILURE_OPTIONS)


def test_one_full_graph_launch_can_cover_several_layers_when_clone_evidence_is_retained() -> None:
    result = _result("graph_layers")
    entries = result["entries"]

    assert result["status"] == identity.PASS
    assert [entry["index"]["layer"] for entry in entries] == [0, 1, 2]
    assert all(entry["index"]["execution_form"] == "FULL_GRAPH_DECODE" for entry in entries)
    assert [
        entry["evidence"]["serving"][0]["ownership"]["clone_node_id"]
        for entry in entries
    ] == [1010, 1011, 1012]
    assert all(
        entry["evidence"]["serving"][0]["trace"]["capture_record"]["sha256"]
        for entry in entries
    )


def test_missing_clone_evidence_makes_an_exact_kernel_match_unverified() -> None:
    result = _result("missing_owner")
    entry = result["entries"][0]

    assert result["status"] == identity.UNVERIFIED
    assert entry["status"] == identity.UNVERIFIED
    assert entry["path_difference"] == []
    assert entry["auxiliary_drift"] == []
    assert entry["index"]["operator"] is None
    assert entry["index"]["priced_scope"] is None
    assert entry["index"]["layer"] is None
    assert entry["ownership"]["serving"]["complete"] is False
    assert any("clone node id" in reason for reason in entry["ownership"]["serving"]["reasons"])


def test_missing_owner_fields_are_unverified_even_when_kernel_names_match(tmp_path: Path) -> None:
    serving_payload = json.loads((FIXTURE_ROOT / "matching" / "serving.json").read_text())
    profiler_payload = json.loads((FIXTURE_ROOT / "matching" / "profiler.json").read_text())
    for payload in (serving_payload, profiler_payload):
        row = payload["observations"][0]
        row.pop("operator")
        row.pop("priced_scope")
        row.pop("layer")
        row["ownership"] = {"status": "proven", "source": "capture_record", "capture_record_id": "missing-owner"}
        row["ownership"].pop("clone_node_id", None)

    serving_path = tmp_path / "serving.json"
    profiler_path = tmp_path / "profiler.json"
    serving_path.write_text(json.dumps(serving_payload))
    profiler_path.write_text(json.dumps(profiler_payload))
    serving_document = identity.load_observation_document(serving_path)
    profiler_document = identity.load_observation_document(profiler_path)
    result = identity.compare_observations(
        _single_context_document(serving_document, (serving_document.observations[0],)),
        _single_context_document(profiler_document, (profiler_document.observations[0],)),
    )

    assert result["status"] == identity.UNVERIFIED
    assert serving_document.observations[0].ownership_status == "missing"
    assert profiler_document.observations[0].ownership_status == "missing"


def test_ambiguous_ownership_is_never_a_pass() -> None:
    serving, profiler = _documents("matching")
    serving_row = replace(
        serving.observations[0],
        ownership_status="ambiguous",
        ownership_reason="ownership is explicitly ambiguous",
    )
    profiler_row = replace(
        profiler.observations[0],
        ownership_status="ambiguous",
        ownership_reason="ownership is explicitly ambiguous",
    )
    result = identity.compare_observations(
        _single_context_document(serving, (serving_row,)),
        _single_context_document(profiler, (profiler_row,)),
    )

    assert result["status"] == identity.UNVERIFIED
    assert result["entries"][0]["ownership"]["serving"]["status_counts"]["ambiguous"] == 1
    assert result["entries"][0]["ownership"]["profiler"]["status_counts"]["ambiguous"] == 1


def test_mixed_run_keeps_graph_form_per_step_kind() -> None:
    result = _result("mixed_steps")

    assert result["status"] == identity.PASS
    forms_by_step = {
        group["index"]["step_kind"]: group["index"]["execution_form"]
        for group in result["groups"]
    }
    assert forms_by_step == {
        "mixed": "PIECEWISE_GRAPH_MIXED",
        "prefill": "EAGER",
    }


def test_fused_scope_preserves_both_priced_operators_as_one_owner() -> None:
    result = _result("fused_scope")
    entry = result["entries"][0]

    assert result["status"] == identity.PASS
    assert entry["index"]["operator"] == ["all_reduce", "rmsnorm"]
    assert entry["index"]["priced_scope"] == ["tp_all_reduce", "rmsnorm"]
    assert entry["index"]["layer"] == 0


def test_fused_scope_ownership_drift_is_reported_separately() -> None:
    serving, profiler = _documents("fused_scope")
    changed = replace(
        profiler.observations[0],
        operator=("rmsnorm",),
        priced_scope=("rmsnorm",),
    )
    result = identity.compare_observations(
        serving,
        _single_context_document(profiler, (changed,)),
    )

    assert result["status"] == identity.FAIL
    assert any(entry["scope_difference"] for entry in result["entries"])
    scope = next(
        scope
        for entry in result["entries"]
        for scope in entry["scope_difference"]
        if "serving_owners" in scope
    )
    assert scope["serving_owners"][0]["operator"] == ["all_reduce", "rmsnorm"]
    assert scope["profiler_owners"][0]["operator"] == "rmsnorm"
    assert set(result["entries"][0]["differing_operators"]) == {"all_reduce", "rmsnorm"}


def test_missing_evidence_keeps_an_exact_owned_kernel_match_unverified(tmp_path: Path) -> None:
    serving_payload = json.loads((FIXTURE_ROOT / "matching" / "serving.json").read_text())
    profiler_payload = json.loads((FIXTURE_ROOT / "matching" / "profiler.json").read_text())
    for payload in (serving_payload, profiler_payload):
        row = payload["observations"][0]
        row["evidence"]["trace_file"].pop("sha256")

    serving_path = tmp_path / "serving.json"
    profiler_path = tmp_path / "profiler.json"
    serving_path.write_text(json.dumps(serving_payload))
    profiler_path.write_text(json.dumps(profiler_payload))
    serving = identity.load_observation_document(serving_path)
    profiler = identity.load_observation_document(profiler_path)
    result = identity.compare_observations(serving, profiler)

    assert result["status"] == identity.UNVERIFIED
    entry = next(
        entry
        for entry in result["entries"]
        if entry["index"]["execution_form"] == "FULL_GRAPH_DECODE"
    )
    assert entry["path_difference"] == []
    assert any("trace file hash" in reason for reason in entry["ownership"]["serving"]["reasons"])


def test_shape_dimensions_are_part_of_the_comparison_index() -> None:
    serving, profiler = _documents("matching")
    serving_rows = tuple(
        replace(
            serving.observations[0],
            shape={"bucket": "same_bucket", "tokens": tokens},
            shape_bucket="same_bucket",
        )
        for tokens in (1, 2)
    )
    profiler_rows = tuple(
        replace(
            profiler.observations[0],
            shape={"bucket": "same_bucket", "tokens": tokens},
            shape_bucket="same_bucket",
        )
        for tokens in (1, 2)
    )
    result = identity.compare_observations(
        _single_context_document(serving, serving_rows),
        _single_context_document(profiler, profiler_rows),
    )

    assert result["status"] == identity.PASS
    assert [entry["index"]["shape"]["tokens"] for entry in result["entries"]] == [1, 2]


@pytest.mark.parametrize(
    ("case", "expected_returncode"),
    [("matching", 0), ("path_difference", 1), ("missing_owner", 2)],
)
def test_cli_prints_result_writes_json_and_uses_status_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case: str,
    expected_returncode: int,
) -> None:
    output = tmp_path / "result.json"
    command = [
        sys.executable,
        str(COMPARISON_TOOL),
        "--serving-observations",
        str(FIXTURE_ROOT / case / "serving.json"),
        "--profiler-observations",
        str(FIXTURE_ROOT / case / "profiler.json"),
        "--output",
        str(output),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT.parent,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == expected_returncode
    assert "kernel_identity:" in completed.stdout
    assert output.exists()
    written = json.loads(output.read_text())
    assert written["schema"] == identity.RESULT_SCHEMA
    assert written["status"] == EXPECTED_FIXTURE_STATUS[case]
    if case == "matching":
        assert "linear_op/FULL_GRAPH_DECODE/decode" in completed.stdout
        assert "moe/EAGER/decode" in completed.stdout
    if case == "path_difference":
        assert "path difference" in completed.stdout
        assert "failure options" in completed.stdout
    if case == "missing_owner":
        assert "ownership evidence" in completed.stdout
    assert capsys.readouterr().out == ""
